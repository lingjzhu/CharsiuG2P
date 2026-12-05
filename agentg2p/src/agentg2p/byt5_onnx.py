# -*- coding: utf-8 -*-
"""ByT5 G2P models in ONNX format. They use onnxruntime and numpy (the ``onnx`` extra).

These are the ByT5 models of ``byt5.py``, exported to ONNX. They do not use
torch or transformers. Each model has two files. ``encoder.onnx`` gives the
keys and values of the cross-attention. ``decoder.onnx`` does one decoder
step: it gives the logits of the next byte, and the keys and values of the
new position for the self-attention cache. In the released models, each
weight matrix is int8 with a scale for each output channel (8-bit integer
weights). onnxruntime changes the weights back to float32 when it loads the
model, and calculates in float32. Thus the output of a word does not depend on
the other words in a batch, and no integer instructions of the CPU are used.

The input and the output are the same as in ``byt5.py``. The beam search is a
copy of the beam search of transformers 5.14 (``GenerationMixin._beam_search``)
with the settings that ``byt5.py`` uses: 5 beams, length penalty 1.0, no early
stop (``early_stopping=False``), and a stop at EOS or at the maximum length.
With the float32 export of a model, the output is the same as the output of
``byt5.py``. The int8 weights give a small number of different outputs (refer
to the README).
"""

from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple, Union

import numpy as np

from .byt5 import EOS_ID, PAD_ID, decode_output, encode_input, max_new_tokens

DECODER_START_ID = 0
MODEL_FILES = ("encoder.onnx", "decoder.onnx")
_NEG = np.float32(-1.0e9)  # the value that transformers adds to block a beam


def available() -> bool:
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        return False
    return True


def _log_softmax(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32, copy=False)
    shifted = x - x.max(axis=-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


def _top_k(x: np.ndarray, k: int) -> np.ndarray:
    """Return the indices of the k largest values in each row, largest first (a tie: the lower index first)."""
    return np.argsort(-x, axis=1, kind="stable")[:, :k]


def _take(a: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Return a[b, idx[b, j]] for each row b (``torch.take_along_dim`` on dimension 1)."""
    while idx.ndim < a.ndim:
        idx = idx[..., None]
    return np.take_along_axis(a, idx, axis=1)


def beam_search(next_logits: Callable[[np.ndarray, np.ndarray], np.ndarray], batch_size: int,
                num_beams: int, max_new: int, length_penalty: float = 1.0,
                reorder: Optional[Callable[[np.ndarray, np.ndarray], None]] = None) -> np.ndarray:
    """Return the best sequence for each input: shape (batch_size, 1 + max_new), decoder start first.

    ``next_logits(rows, seqs)`` must return the float32 logits of the next token,
    shape (len(rows) * num_beams, vocabulary), for the sequences ``seqs``, shape
    (len(rows) * num_beams, length). ``rows`` gives the inputs (0 to batch_size - 1)
    of the sequences, with num_beams sequences for each input. ``rows`` gets
    smaller during the search, and it is always in increasing order.

    After each step, ``reorder(rows, origin)`` (if given) gets the beam
    (0 to num_beams - 1) of the previous step that each new beam continues,
    shape (len(rows), num_beams). A decoder with a cache must reorder its cache
    in the same way.

    The steps are the steps of transformers ``_beam_search`` with
    ``early_stopping=False``, in float32. One change makes it faster, but does
    not change the output: when an input cannot get a better result, it gets no
    more decoder steps.
    """
    B, K = batch_size, num_beams
    prompt = 1
    max_length = prompt + max_new
    keep = 2 * K  # max(2, 1 + number of EOS tokens) * num_beams, with one EOS token
    top_mask = np.arange(keep) < K

    running = np.full((B, K, max_length), EOS_ID, dtype=np.int64)  # transformers fills with EOS (pad 0 is falsy)
    running[:, :, 0] = DECODER_START_ID
    running_scores = np.zeros((B, K), dtype=np.float32)
    running_scores[:, 1:] = _NEG
    seqs = running.copy()
    scores = np.full((B, K), _NEG, dtype=np.float32)
    finished = np.zeros((B, K), dtype=bool)
    unsatisfied = np.ones(B, dtype=bool)  # True: the input can still get a better result
    cur_len = prompt

    while True:
        rows = np.flatnonzero(unsatisfied)
        if rows.size == 0:
            break
        logits = next_logits(rows, running[rows, :, :cur_len].reshape(rows.size * K, cur_len))
        vocab = logits.shape[-1]
        log_probs = _log_softmax(logits).reshape(rows.size, K, vocab) + running_scores[rows, :, None]
        log_probs = log_probs.reshape(rows.size, K * vocab)

        # c. The top 2K continuations of all beams.
        top = _top_k(log_probs, keep)
        top_log_probs = _take(log_probs, top)
        top_seqs = _take(running[rows], top // vocab)
        tokens = top % vocab
        top_seqs[:, :, cur_len] = tokens

        # d. Stop criteria: EOS, or the maximum length.
        hits = (tokens == EOS_ID) | (cur_len + 1 >= max_length)

        # e. The best K continuations that did not stop.
        run_log_probs = top_log_probs + hits.astype(np.float32) * _NEG
        nxt = _top_k(run_log_probs, K)
        running[rows] = _take(top_seqs, nxt)
        running_scores[rows] = _take(run_log_probs, nxt)
        if reorder is not None:
            reorder(rows, _take(top // vocab, nxt))

        # f. Add the finished sequences, with the length penalty, to the K best finished sequences.
        just_finished = hits & top_mask[None, :]
        fin = top_log_probs / np.float32((cur_len + 1 - prompt) ** length_penalty)
        fin = fin + (~just_finished).astype(np.float32) * _NEG
        merged_seqs = np.concatenate((seqs[rows], top_seqs), axis=1)
        merged_scores = np.concatenate((scores[rows], fin), axis=1)
        merged_finished = np.concatenate((finished[rows], just_finished), axis=1)
        best = _top_k(merged_scores, K)
        seqs[rows] = _take(merged_seqs, best)
        scores[rows] = _take(merged_scores, best)
        finished[rows] = _take(merged_finished, best)

        # g. Can a running beam still give a better result than the worst finished sequence?
        cur_len += 1
        best_possible = running_scores[rows, :1] / np.float32((cur_len - prompt) ** length_penalty)
        worst = np.where(finished[rows], scores[rows].min(axis=1, keepdims=True), _NEG)
        unsatisfied[rows] = (best_possible > worst).any(axis=1)
        # All continuations stopped: this occurs only at the maximum length, for all inputs.
        if hits.all():
            break
    return seqs[:, 0]


class OnnxByT5Model:
    """A ByT5 model in ONNX format, with the same ``predict`` as ``byt5.ByT5Model``."""

    def __init__(self, model_dir: Union[str, Path], beams: int = 5, batch_size: int = 64,
                 threads: Optional[int] = None):
        if not available():
            raise ImportError("ByT5 in ONNX format needs onnxruntime: pip install 'agentg2p[onnx]'")
        import onnxruntime as ort
        model_dir = Path(model_dir)
        options = ort.SessionOptions()
        if threads:
            options.intra_op_num_threads = threads
        options.log_severity_level = 3  # errors only
        self.encoder = ort.InferenceSession(str(model_dir / "encoder.onnx"), options,
                                            providers=["CPUExecutionProvider"])
        self.decoder = ort.InferenceSession(str(model_dir / "decoder.onnx"), options,
                                            providers=["CPUExecutionProvider"])
        self.beams = beams
        self.batch_size = batch_size

    def generate(self, ids: np.ndarray) -> np.ndarray:
        """Return the best sequence for each row of ``ids`` (int64, padded with PAD_ID)."""
        K = self.beams
        mask = (ids != PAD_ID).astype(np.int64)
        cross_k, cross_v = self.encoder.run(None, {"input_ids": ids, "attention_mask": mask})
        layers, _, heads, _, d_kv = cross_k.shape
        # The cache of the rows in state["rows"], num_beams entries for each row.
        state = {"rows": None}

        def select(rows: np.ndarray) -> None:
            """Keep only the cache entries of ``rows``, and the cross-attention inputs of ``rows``."""
            if state["rows"] is not None:
                pos = np.searchsorted(state["rows"], rows)
                keep = (pos[:, None] * K + np.arange(K)).ravel()
                state["k"], state["v"] = state["k"][:, keep], state["v"][:, keep]
            else:
                state["k"] = np.zeros((layers, rows.size * K, heads, 0, d_kv), dtype=np.float32)
                state["v"] = state["k"]
            state["rows"] = rows
            state["cross_k"], state["cross_v"], state["mask"] = cross_k[:, rows], cross_v[:, rows], mask[rows]

        def next_logits(rows: np.ndarray, seqs: np.ndarray) -> np.ndarray:
            if state["rows"] is None or not np.array_equal(rows, state["rows"]):
                select(rows)
            logits, state["new_k"], state["new_v"] = self.decoder.run(None, {
                "input_ids": seqs[:, -1:], "past_k": state["k"], "past_v": state["v"],
                "cross_k": state["cross_k"], "cross_v": state["cross_v"],
                "encoder_attention_mask": state["mask"]})
            return logits

        def reorder(rows: np.ndarray, origin: np.ndarray) -> None:
            order = (np.arange(rows.size)[:, None] * K + origin).ravel()
            state["k"] = np.concatenate([state["k"], state["new_k"]], axis=3)[:, order]
            state["v"] = np.concatenate([state["v"], state["new_v"]], axis=3)[:, order]

        return beam_search(next_logits, len(ids), K, max_new_tokens(ids.shape[1]), reorder=reorder)

    def predict(self, items: Sequence[Tuple[str, str, str]]) -> List[Optional[List[str]]]:
        """Return the phones for each (lang, source_tag, word). For an empty output, return None."""
        encoded = [encode_input(lang, tag, word) for lang, tag, word in items]
        order = sorted(range(len(items)), key=lambda k: len(encoded[k]))
        out: List[Optional[List[str]]] = [None] * len(items)
        for start in range(0, len(order), self.batch_size):
            chunk = order[start:start + self.batch_size]
            width = max(len(encoded[k]) for k in chunk)
            ids = np.full((len(chunk), width), PAD_ID, dtype=np.int64)
            for row, k in enumerate(chunk):
                ids[row, :len(encoded[k])] = encoded[k]
            for row, seq in zip(chunk, self.generate(ids)):
                phones = decode_output(seq[1:].tolist()).split()
                out[row] = phones or None
        return out
