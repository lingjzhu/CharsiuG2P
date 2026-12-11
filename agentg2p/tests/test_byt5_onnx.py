# -*- coding: utf-8 -*-
"""agentg2p.byt5_onnx and the onnx runtime: the beam search, the ONNX graphs, runtime selection.

tests/fixtures/onnx has a tiny T5, trained for a short time on a toy task (the
letters of a word in lowercase, with spaces), in ONNX format: float32 and int8
weights. expected.json gives the output of transformers ``generate`` for each
item, and the output of the int8 graphs. The fixture comes from
src/agentg2p_build/onnx_fixture.py in the AgentG2P research repository. Each
item gave the same output with noise on the logits (approximately 100 times
the float32 differences), so a different CPU must give the same output.
"""

import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("AGENTG2P_OFFLINE", "1")  # tests never download
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from agentg2p import G2P, byt5, byt5_onnx, g2p as g2p_mod  # noqa: E402
from agentg2p.assets import Catalog  # noqa: E402
from agentg2p.cli import main as cli_main  # noqa: E402
from test_g2p import make_bundle  # noqa: E402

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "onnx"
EXPECTED = json.loads((FIXTURE / "expected.json").read_text(encoding="utf-8"))
V, K = 12, 3  # vocabulary and beams of the synthetic tests


def until_eos(ids):
    ids = [int(i) for i in ids]
    return ids[:ids.index(byt5.EOS_ID) + 1] if byt5.EOS_ID in ids else ids


def markov(seed: int, rows: int):
    """A decoder whose logits depend on the input row and the last token only."""
    tables = np.random.default_rng(seed).normal(0, 2, size=(rows, V, V)).astype(np.float32)

    def next_logits(active, seqs):
        last = seqs[:, -1].reshape(len(active), -1)
        return tables[active[:, None], last].reshape(-1, V)
    return next_logits


class BeamSearchTest(unittest.TestCase):
    """The beam search with synthetic decoders (numpy only)."""

    def test_inputs_are_independent(self):
        # A batch gives the result of each input alone, also when inputs stop at different steps.
        for seed in range(5):
            together = byt5_onnx.beam_search(markov(seed, 4), 4, K, 20)
            for row in range(4):
                tables = markov(seed, 4)
                alone = byt5_onnx.beam_search(lambda a, s: tables(np.full(len(a), row), s), 1, K, 20)
                self.assertEqual(until_eos(together[row]), until_eos(alone[0]), (seed, row))

    def test_reorder_keeps_a_cache_in_step_with_the_beams(self):
        # A decoder with a cache keeps the past tokens of each beam, as the keys and values
        # of the past positions. With ``reorder``, the cache must always be the sequence of
        # each beam without its last token, also after inputs stop.
        stateless = markov(1, 3)
        state = {"rows": None}

        def step(rows, seqs):
            if state["rows"] is None:
                state["past"] = np.zeros((len(rows) * K, 0), dtype=np.int64)
            elif not np.array_equal(rows, state["rows"]):
                pos = np.searchsorted(state["rows"], rows)
                state["past"] = state["past"][(pos[:, None] * K + np.arange(K)).ravel()]
            state["rows"] = rows
            np.testing.assert_array_equal(state["past"], seqs[:, :-1])
            state["new"] = seqs[:, -1:]
            state["steps"] = state.get("steps", 0) + 1
            return stateless(rows, seqs)

        def reorder(rows, origin):
            self.assertEqual(origin.shape, (len(rows), K))
            self.assertTrue(((origin >= 0) & (origin < K)).all())
            order = (np.arange(len(rows))[:, None] * K + origin).ravel()
            state["past"] = np.concatenate([state["past"], state["new"]], axis=1)[order]

        a = byt5_onnx.beam_search(stateless, 3, K, 15)
        b = byt5_onnx.beam_search(step, 3, K, 15, reorder=reorder)
        self.assertEqual(a.tolist(), b.tolist())
        self.assertGreater(state["steps"], 2)

    def test_maximum_length(self):
        def never_eos(rows, seqs):
            logits = np.zeros((len(seqs), V), dtype=np.float32)
            logits[:, byt5.EOS_ID] = -100.0
            logits[:, 5] = 1.0
            return logits
        out = byt5_onnx.beam_search(never_eos, 2, K, 7)
        self.assertEqual(out.shape, (2, 8))
        self.assertEqual(out[:, 0].tolist(), [0, 0])            # the decoder start token
        self.assertTrue((out[:, 1:] == 5).all())                # no EOS: the maximum length

    def test_certain_decoder(self):
        # The logits give one sequence with a probability near 1: the search must find it.
        want = [7, 4, 9, 2, byt5.EOS_ID]

        def certain(rows, seqs):
            t = seqs.shape[1] - 1
            logits = np.full((len(seqs), V), -50.0, dtype=np.float32)
            logits[:, want[min(t, len(want) - 1)]] = 50.0
            return logits
        out = byt5_onnx.beam_search(certain, 1, 5, 20)
        self.assertEqual(until_eos(out[0, 1:]), want)


@unittest.skipUnless(byt5_onnx.available(), "onnxruntime is not installed")
class OnnxFixtureTest(unittest.TestCase):
    """The ONNX graphs of the fixture, with onnxruntime."""

    def run_items(self, folder: str):
        """Return the token ids of each item, in the batches of the fixture (sorted by length)."""
        model = byt5_onnx.OnnxByT5Model(FIXTURE / folder, batch_size=EXPECTED["batch_size"])
        items = EXPECTED["items"]
        encoded = [byt5.encode_input(it["lang"], it["source_tag"], it["word"]) for it in items]
        order = sorted(range(len(items)), key=lambda k: len(encoded[k]))
        out = [None] * len(items)
        for start in range(0, len(order), model.batch_size):
            chunk = order[start:start + model.batch_size]
            ids = np.zeros((len(chunk), max(len(encoded[k]) for k in chunk)), dtype=np.int64)
            for row, k in enumerate(chunk):
                ids[row, :len(encoded[k])] = encoded[k]
            for row, seq in zip(chunk, model.generate(ids)):
                out[row] = until_eos(seq[1:])
        return out

    def test_float32_graphs_give_the_transformers_output(self):
        got = self.run_items("fp32")
        for item, ids in zip(EXPECTED["items"], got):
            self.assertEqual(ids, item["transformers"], item["word"])

    def test_int8_graphs(self):
        got = self.run_items("int8")
        for item, ids in zip(EXPECTED["items"], got):
            self.assertEqual(ids, item["int8"], item["word"])

    def test_int8_graphs_calculate_in_float32(self):
        # The int8 weights become float32 when onnxruntime loads the graph (constant folding).
        # A graph optimization must not change the calculation: an older format with
        # DequantizeLinear became MatMulNBits in onnxruntime 1.32, with logits up to 0.07 away.
        import onnxruntime as ort
        rng = np.random.default_rng(0)
        ids = rng.integers(3, 259, size=(3, 11)).astype(np.int64)
        ids[2, 6:] = 0
        mask = (ids != 0).astype(np.int64)
        outs = {}
        for level in (ort.GraphOptimizationLevel.ORT_ENABLE_ALL, ort.GraphOptimizationLevel.ORT_DISABLE_ALL):
            options = ort.SessionOptions()
            options.graph_optimization_level = level
            enc = ort.InferenceSession(str(FIXTURE / "int8" / "encoder.onnx"), options,
                                       providers=["CPUExecutionProvider"])
            dec = ort.InferenceSession(str(FIXTURE / "int8" / "decoder.onnx"), options,
                                       providers=["CPUExecutionProvider"])
            ck, cv = enc.run(None, {"input_ids": ids, "attention_mask": mask})
            past = np.zeros((ck.shape[0], 6, ck.shape[2], 0, ck.shape[4]), dtype=np.float32)
            logits = dec.run(None, {"input_ids": np.full((6, 1), 50, dtype=np.int64), "past_k": past,
                                    "past_v": past, "cross_k": ck, "cross_v": cv,
                                    "encoder_attention_mask": mask})[0]
            outs[level] = (ck, logits)
        a, b = outs.values()
        self.assertLess(float(np.abs(a[0] - b[0]).max()), 1e-4)
        self.assertLess(float(np.abs(a[1] - b[1]).max()), 1e-4)

    def test_predict(self):
        model = byt5_onnx.OnnxByT5Model(FIXTURE / "int8", batch_size=EXPECTED["batch_size"])
        items = EXPECTED["items"]
        got = model.predict([(it["lang"], it["source_tag"], it["word"]) for it in items])
        for item, phones in zip(items, got):
            want = byt5.decode_output(item["int8"]).split()
            self.assertEqual(phones, want or None, item["word"])
        self.assertEqual(got[[it["word"] for it in items].index("Hund")], ["h", "u", "n", "d"])

    def test_g2p_with_the_onnx_runtime(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_bundle(root)
            shutil.copytree(FIXTURE / "int8", root / "byt5-onnx" / "toy")
            manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
            manifest["models"]["byt5-pooled"]["onnx"] = {"path": "byt5-onnx/toy"}
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with mock.patch.object(byt5, "available", return_value=False):
                g = G2P("deu", data_dir=root)                       # auto: onnx, without torch
                self.assertEqual(g.runtime, "onnx")
                self.assertEqual(g.backends, ["byt5-pooled", "fst"])
                toks = [t for t in g("Hund dun") if t.is_word]
            self.assertEqual([(t.phones, t.source) for t in toks],
                             [(["h", "ʊ", "n", "t"], "lexicon"), (["d", "u", "n"], "byt5")])
            self.assertIn("runtime='onnx'", repr(g))


class RuntimeTest(unittest.TestCase):
    """The selection of the runtime (with mocks, so that the result does not depend on the installed packages)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        make_bundle(self.root)
        g2p_mod._byt5_cache.clear()

    def tearDown(self):
        self.tmp.cleanup()

    @staticmethod
    def installed(torch: bool, onnx: bool):
        stack = contextlib.ExitStack()
        stack.enter_context(mock.patch.object(byt5, "available", return_value=torch))
        stack.enter_context(mock.patch.object(byt5_onnx, "available", return_value=onnx))
        return stack

    def test_resolve(self):
        for torch, onnx, want in [(True, True, "torch"), (True, False, "torch"), (False, True, "onnx"),
                                  (False, False, None)]:
            with self.installed(torch, onnx):
                self.assertEqual(g2p_mod.resolve_runtime("auto"), want, (torch, onnx))
                self.assertEqual(G2P("abc", data_dir=self.root).runtime, want)
        with self.installed(True, True):
            self.assertEqual(g2p_mod.resolve_runtime("onnx"), "onnx")
            self.assertEqual(g2p_mod.resolve_runtime("torch"), "torch")
        with self.installed(False, False):
            for runtime, extra in (("onnx", "agentg2p[onnx]"), ("torch", "agentg2p[neural]")):
                with self.assertRaises(ImportError) as ctx:
                    G2P("abc", data_dir=self.root, runtime=runtime)
                self.assertIn(extra, str(ctx.exception))
        with self.assertRaises(ValueError):
            g2p_mod.resolve_runtime("tensorflow")

    def test_selected_byt5_needs_a_runtime(self):
        with self.installed(False, False):
            with self.assertRaises(ImportError) as ctx:
                G2P("abc", data_dir=self.root, backend="byt5")
            self.assertIn("agentg2p[onnx]", str(ctx.exception))
        with self.installed(False, True):
            self.assertEqual(G2P("abc", data_dir=self.root, backend="byt5").backends, ["byt5-pooled"])

    def test_cli(self):
        with self.installed(False, False):
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                code = cli_main(["-l", "abc", "--data-dir", str(self.root), "-r", "onnx", "ab"])
            self.assertEqual(code, 2)
            self.assertIn("agentg2p[onnx]", err.getvalue())
        out = io.StringIO()
        with self.installed(False, True), contextlib.redirect_stdout(out):
            self.assertEqual(cli_main(["-l", "abc", "--data-dir", str(self.root), "-r", "onnx", "ab"]), 0)
        self.assertEqual(out.getvalue(), "xz\n")  # the FST: the runtime matters only for ByT5

    def test_files_of_each_runtime(self):
        catalog = Catalog(self.root)
        self.assertFalse(catalog.model_installed("byt5-pooled", "onnx"))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.assertFalse(catalog.ensure_model("byt5-pooled", "onnx"))  # no onnx entry in this manifest
        self.assertIn("no files for the onnx runtime", str(caught[-1].message))
        catalog.models["byt5-pooled"]["onnx"] = {"path": "byt5-onnx/toy"}
        folder = self.root / "byt5-onnx" / "toy"
        folder.mkdir(parents=True)
        (folder / "encoder.onnx").write_bytes(b"x")
        self.assertFalse(catalog.model_installed("byt5-pooled", "onnx"))  # decoder.onnx is missing
        (folder / "decoder.onnx").write_bytes(b"x")
        self.assertTrue(catalog.model_installed("byt5-pooled", "onnx"))
        self.assertEqual(catalog.model_dir("byt5-pooled", "onnx"), folder)
        self.assertFalse(catalog.model_installed("byt5-pooled", "torch"))

    def test_no_runtime_warns_and_uses_the_fst(self):
        with self.installed(False, False):
            g = G2P(dictionary="toy/abcd", data_dir=self.root)
            self.assertIsNone(g.runtime)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                self.assertEqual(g.batch(["ab", "d"]), [["x", "z"], None])
        self.assertTrue(any("no ByT5 runtime" in str(w.message) for w in caught))

    @unittest.skipUnless((ROOT / "tools" / "make_release.py").exists(), "no tools/ (research copy)")
    def test_release_tool_knows_the_model_files(self):
        sys.path.insert(0, str(ROOT / "tools"))
        try:
            import make_release
        finally:
            sys.path.remove(str(ROOT / "tools"))
        self.assertEqual(make_release.ONNX_FILES, byt5_onnx.MODEL_FILES)


if __name__ == "__main__":
    unittest.main()
