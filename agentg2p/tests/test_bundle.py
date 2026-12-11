# -*- coding: utf-8 -*-
"""Integration checks on a full data folder (set AGENTG2P_TEST_BUNDLE; skipped otherwise)."""

import json
import os
import sys
import unittest
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("AGENTG2P_OFFLINE", "1")  # tests never download
sys.path.insert(0, str(ROOT / "src"))

import agentg2p  # noqa: E402
from agentg2p import byt5, byt5_onnx  # noqa: E402

BUNDLE = Path(os.environ.get("AGENTG2P_TEST_BUNDLE", ROOT / "no-bundle"))


@unittest.skipUnless((BUNDLE / "manifest.json").exists(), "set AGENTG2P_TEST_BUNDLE to a full data folder")
class BundleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads((BUNDLE / "manifest.json").read_text(encoding="utf-8"))

    def test_manifest_integrity(self):
        models = self.manifest["models"]
        self.assertEqual(set(models), {"byt5-pooled", "byt5-mfa", "byt5-wiktionary", "byt5-charsiu"})
        for m in models.values():
            self.assertTrue((BUNDLE / m["path"] / "model.safetensors").is_file())
            for f in byt5_onnx.MODEL_FILES:
                self.assertTrue((BUNDLE / m["onnx"]["path"] / f).is_file())
        ids = set()
        for d in self.manifest["dictionaries"]:
            self.assertNotIn(d["id"], ids)
            self.assertEqual(d["id"], f"{d['source']}/{d['name']}")
            ids.add(d["id"])
            self.assertTrue((BUNDLE / d["lexicon"]).is_file(), d["id"])
            if d["fst"]:
                self.assertTrue((BUNDLE / d["fst"]).is_file(), d["id"])
            self.assertTrue(d["backend"] == "fst" or d["backend"] in models, d["id"])
            self.assertTrue(d["backend_onnx"] == "fst" or d["backend_onnx"] in models, d["id"])
            if d["backend"] == "fst":
                self.assertIsNotNone(d["fst"], d["id"])
            self.assertIn(d["backend"], d["scores"], d["id"])
            self.assertGreater(d["words"], 0)
        self.assertEqual(len(ids), 717)

    def test_fst_files_load_without_pickle(self):
        # Only the .npy headers: each array must be numeric (no object arrays, which load with pickle).
        import zipfile
        import numpy.lib.format as npy
        n = 0
        for d in self.manifest["dictionaries"]:
            if not d["fst"]:
                continue
            with zipfile.ZipFile(BUNDLE / d["fst"]) as z:
                names = set(z.namelist())
                self.assertIn("isyms_json.npy", names, d["id"])
                for name in names:
                    with z.open(name) as f:
                        version = npy.read_magic(f)
                        header = npy.read_array_header_1_0 if version == (1, 0) else npy.read_array_header_2_0
                        self.assertFalse(header(f)[2].hasobject, f"{d['id']}: {name}")
            n += 1
        self.assertEqual(n, sum(1 for d in self.manifest["dictionaries"] if d["fst"]))

    def test_onnx_backend_has_the_fewest_phone_errors(self):
        # The same rule as the backend, with the scores of the int8 ONNX models.
        for d in self.manifest["dictionaries"]:
            s = d["scores"]
            for k in s:
                if k.startswith("byt5"):
                    self.assertEqual(s[k]["onnx"]["n_phones"], s[k]["n_phones"], (d["id"], k))
            view = {k: (v["onnx"] if k.startswith("byt5") else v) for k, v in s.items()}
            order = [k for k in ("fst", f"byt5-{d['source']}", "byt5-pooled")
                     if k in view and (k != "fst" or d["fst"])]
            if not order:
                continue
            best = min(order, key=lambda k: (view[k]["phone_errors"], order.index(k)))
            self.assertEqual(d["backend_onnx"], best, d["id"])

    def test_backend_has_the_fewest_phone_errors(self):
        # Ties go to the FST, then to the per-source ByT5 model; FST scores from a
        # rounded report count the fewest errors that the report allows.
        for d in self.manifest["dictionaries"]:
            s = d["scores"]
            order = [k for k in ("fst", f"byt5-{d['source']}", "byt5-pooled")
                     if k in s and (k != "fst" or d["fst"])]
            if not order:
                continue
            self.assertEqual(len({s[k]["n_phones"] for k in order}), 1, d["id"])
            best = min(order, key=lambda k: (s[k]["phone_errors"], order.index(k)))
            self.assertEqual(d["backend"], best, d["id"])
        by_id = {d["id"]: d for d in self.manifest["dictionaries"]}
        for i in ("wiktionary/apw_latn_narrow", "wiktionary/slv_latn_narrow", "charsiu/uig"):  # exact ties
            self.assertEqual(by_id[i]["backend"], "fst", i)
        fra = by_id["wiktionary/fra_latn_broad"]
        self.assertEqual((fra["scores"]["fst"]["phone_errors"], fra["scores"]["fst"]["phone_errors_max"]), (981, 986))
        self.assertEqual(fra["backend"], "fst")
        self.assertTrue(any("known only to 0.01%" in n for n in fra["notes"]))

    def test_language_resolution(self):
        expect = {"de": "deu", "German": "deu", "en-US": "eng-us", "en-GB": "eng-uk", "pt-BR": "por-br",
                  "zh": "cmn", "ja": "jpn", "ko": "kor", "ru": "rus", "fr": "fra", "es": "spa", "hi": "hin"}
        for code, tag in expect.items():
            g = agentg2p.load(code, data_dir=BUNDLE)
            self.assertTrue(g.info.lang == tag or g.info.lang.startswith(tag + "-"), (code, g.info.id))
            self.assertNotIn(g.info.source_tag, {"mfa-arpa", "mfa-jamo"})

    def test_codes_have_priority_over_charsiu_names(self):
        cat = agentg2p.assets.Catalog(BUNDLE)
        for code in ["rus", "jpn", "ice", "cze", "eng-uk"] + cat.languages():
            self.assertEqual(cat.resolve(code).id, cat.candidates(code)[0].id, code)
        self.assertEqual(cat.resolve("rus").id, cat.resolve("ru").id)
        self.assertEqual(cat.resolve("rus").id, cat.resolve("Russian").id)
        self.assertEqual(cat.resolve("rus", source="mfa").source, "mfa")
        self.assertEqual(cat.resolve("charsiu/rus").id, "charsiu/rus")
        self.assertEqual(cat.resolve("deu_latn_broad").id, "wiktionary/deu_latn_broad")

    def test_codes_without_variety_include_varieties(self):
        cat = agentg2p.assets.Catalog(BUNDLE)
        for tag in cat.languages():
            want = {d.id for d in cat.dictionaries if d.lang == tag or d.lang.startswith(tag + "-")}
            self.assertEqual({d.id for d in cat.candidates(tag)}, want, tag)
        self.assertEqual(len(agentg2p.dictionaries("eng", data_dir=BUNDLE)), 15)
        self.assertEqual(cat.resolve("en").id, "charsiu/eng-us")              # not mfa/english_mfa (22% PER)
        self.assertEqual(cat.resolve("en", source="mfa").id, "mfa/english_us_mfa")
        self.assertEqual(cat.resolve("vi").id, "charsiu/vie-n")               # not mfa/vietnamese_cv (2,789 words)
        self.assertEqual(cat.resolve("hy").id, "wiktionary/hye_armn_e_narrow")  # not mfa/armenian_cv
        self.assertEqual(cat.resolve("fr").id, "charsiu/fra")                 # not the larger charsiu/fra-qu
        self.assertEqual(cat.resolve("pt").id, "mfa/portuguese_mfa")
        self.assertEqual(cat.resolve("zh").id, "mfa/mandarin_mfa")

    def test_default_counts_words_of_running_text(self):
        cat = agentg2p.assets.Catalog(BUNDLE)
        for d in cat.dictionaries:
            self.assertIsNotNone(d.text_words, d.id)
            self.assertLessEqual(d.text_words, d.words, d.id)
        thai_cv = cat.by_id["mfa/thai_cv"]
        self.assertGreater(thai_cv.words, cat.by_id["mfa/thai_mfa"].words)   # mostly sentences
        self.assertLess(thai_cv.text_words, thai_cv.words / 2)
        self.assertTrue(any("not words of running text" in n for n in thai_cv.notes))
        self.assertEqual(cat.resolve("th").id, "mfa/thai_mfa")
        self.assertEqual(cat.resolve("pl").id, "mfa/polish_mfa")

    def test_lookup_and_models(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            g = agentg2p.G2P(dictionary="wiktionary/deu_latn_broad", data_dir=BUNDLE)
            word = next(w for w in g.lexicon.words() if w.isalpha() and len(w) > 4)
            tok = g(word)[0]
            self.assertEqual((tok.source, tok.phones), ("lexicon", g.lexicon.get(word)[0]))
            fst = agentg2p.G2P(dictionary="wiktionary/deu_latn_broad", backend="fst", data_dir=BUNDLE)
            tok = [t for t in fst("Schmetterlingsflügelchen") if t.is_word][0]
            self.assertEqual(tok.source, "fst")
            self.assertTrue(tok.phones)
            runtimes = [r for r, ok in (("torch", byt5.available()), ("onnx", byt5_onnx.available())) if ok]
            for runtime in runtimes:
                nn = agentg2p.G2P(dictionary="wiktionary/deu_latn_broad", backend="byt5", runtime=runtime,
                                  data_dir=BUNDLE)
                tok = [t for t in nn("Schmetterlingsflügelchen") if t.is_word][0]
                self.assertEqual(tok.source, "byt5", runtime)
                self.assertTrue(tok.phones, runtime)

    def test_fallback_keeps_the_convention(self):
        # German MFA uses the FST. Its ByT5 fallback gave Russian phones for Cyrillic:
        # "Привет" -> p rʲ ɪ vʲ e t̪ (rʲ, vʲ and t̪ are not German MFA phones).
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for backend in ("auto", "fst"):
                g = agentg2p.G2P(dictionary="mfa/german_mfa", backend=backend, data_dir=BUNDLE)
                self.assertEqual(g.batch(["Привет", "Schmetterlingsflügelchen"])[0], None, backend)
                self.assertEqual(g.transcribe("Привет Haus"), "? haws", backend)
            self.assertEqual(agentg2p.G2P("de", backend="fst", data_dir=BUNDLE).backends, ["fst"])
            if byt5.available():
                # 啻 is in the Old Chinese dictionary, but its FST does not know it: ByT5 transcribes it.
                och = agentg2p.G2P(dictionary="wiktionary/och_hani_zhengzhang_broad", use_lexicon=False,
                                   data_dir=BUNDLE)
                res, src = [None, None], [None, None]
                och._predict_into(["啻", "啻Ж"], res, src)
                self.assertEqual(src, ["byt5", None])
                self.assertTrue(res[0])

    def test_every_language_transcribes(self):
        texts = {"en": "hello world", "de": "Guten Morgen", "ja": "東京に行きたい", "zh": "我们去北京",
                 "ar": "مرحبا بالعالم", "th": "สวัสดีครับ", "vi": "Tôi là người Việt Nam", "ko": "안녕하세요"}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for lang, text in texts.items():
                toks = [t for t in agentg2p.load(lang, data_dir=BUNDLE)(text) if t.is_word]
                self.assertTrue(toks, lang)
                self.assertTrue(all(t.phones for t in toks), (lang, [(t.text, t.phones) for t in toks]))


if __name__ == "__main__":
    unittest.main()
