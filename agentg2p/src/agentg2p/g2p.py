# -*- coding: utf-8 -*-
"""The G2P pipeline: dictionary lookup first, then a trained model.

For each word, the pipeline first uses the dictionary. The lookup accepts
differences in case and in apostrophes. If the dictionary does not contain a
word, the backend of the dictionary transcribes it. For each dictionary, the
build selected the model with the lower test PER in the benchmarks (the
FST if the PER is the same):
- the Phonetisaurus FST trained on that dictionary, or
- a ByT5 model (pooled or per-source). Its input starts with the language and
  source tags of the dictionary.
If the selected backend is not available or gives no output, the pipeline
uses the other backend. The output must keep the convention of the
dictionary, so ByT5 transcribes such a word only if the dictionary has all its
letters. If you select a backend, only that backend transcribes.

ByT5 has two runtimes: torch and transformers (the ``neural`` extra), or
onnxruntime with int8 weights (the ``onnx`` extra, refer to ``byt5_onnx.py``).
"""

import threading
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Union

from . import byt5 as byt5_mod
from . import byt5_onnx
from .assets import Catalog, DataNotFound, DictionaryInfo, get_catalog
from .fst import FSTModel, OldFormatError
from .lexicon import Lexicon, nfc
from .text import Segmenter, Token

_lock = threading.Lock()


@lru_cache(maxsize=32)
def _load_fst(path: str) -> FSTModel:
    try:
        return FSTModel.load(path)
    except OldFormatError as e:
        raise DataNotFound(str(e)) from e


@lru_cache(maxsize=64)
def _load_lexicon(path: str) -> Lexicon:
    return Lexicon.load(path)


RUNTIMES = ("auto", "torch", "onnx")
NO_RUNTIME = "pip install 'agentg2p[onnx]' (onnxruntime) or pip install 'agentg2p[neural]' (torch)"


def resolve_runtime(runtime: str = "auto") -> Optional[str]:
    """Return the ByT5 runtime that ``runtime`` selects: "torch", "onnx", or None.

    "auto" selects torch if torch and transformers are installed, then onnx if
    onnxruntime is installed. If neither is installed, it gives None (no ByT5).
    "torch" and "onnx" raise ImportError if their packages are not installed.
    """
    if runtime == "auto":
        if byt5_mod.available():
            return "torch"
        return "onnx" if byt5_onnx.available() else None
    if runtime == "torch":
        if not byt5_mod.available():
            raise ImportError("runtime 'torch' needs torch and transformers: pip install 'agentg2p[neural]'")
        return runtime
    if runtime == "onnx":
        if not byt5_onnx.available():
            raise ImportError("runtime 'onnx' needs onnxruntime: pip install 'agentg2p[onnx]'")
        return runtime
    raise ValueError(f"unknown runtime {runtime!r}: use one of {', '.join(RUNTIMES)}")


_byt5_cache: Dict[tuple, object] = {}


def _load_byt5(path: str, runtime: str, device: Optional[str]):
    key = (path, runtime, device)
    with _lock:
        if key not in _byt5_cache:
            if runtime == "onnx":
                _byt5_cache[key] = byt5_onnx.OnnxByT5Model(path)
            else:
                _byt5_cache[key] = byt5_mod.ByT5Model(path, device=device)
        return _byt5_cache[key]


class G2P:
    """Grapheme-to-phoneme conversion with one dictionary (one language and one convention).

    >>> g2p = G2P("deu")                    # or "de", "German", dictionary="mfa/german_mfa"
    >>> g2p.transcribe("Guten Morgen")      # IPA string, with a space between words
    >>> g2p("Guten Morgen")                 # list of Token(text, phones, source, ...)
    >>> g2p.word("Morgen")                  # phones of one word

    lang: a language code or English name. G2P uses the default dictionary of the language.
        A language code has priority over a dictionary name: "rus" gives Russian, not "charsiu/rus".
    dictionary: a dictionary ID, for example "mfa/german_mfa". It has priority over ``lang``.
    source: use only the dictionaries from this source or source tag ("mfa", "wikipron-broad").
        If the dictionary has a different source, G2P raises KeyError.
    backend: "auto" (the backend that the build selected for this dictionary and the
        runtime, and the other backend for the words that it cannot transcribe), "fst",
        "byt5" (the ByT5 model that the build selected, or the pooled model), or a model
        name, for example "byt5-pooled". If you give a backend, only that backend transcribes.
    use_lexicon: if False, do not use the dictionary (model only).
    data_dir: the data folder (default: $AGENTG2P_DATA, or ~/.cache/agentg2p).
    runtime: the software that runs ByT5. "auto" (torch if it is installed, then
        onnxruntime), "torch" (torch and transformers, the ``neural`` extra) or "onnx"
        (onnxruntime with int8 weights, the ``onnx`` extra). Refer to ``resolve_runtime``.
    device: the torch device for ByT5 (default: CUDA if it is available, or CPU).
        The onnx runtime uses only the CPU.
    """

    def __init__(self, lang: Optional[str] = None, *, dictionary: Optional[str] = None,
                 source: Optional[str] = None, backend: str = "auto", use_lexicon: bool = True,
                 data_dir: Optional[Union[str, Path]] = None, runtime: str = "auto",
                 device: Optional[str] = None):
        self.catalog: Catalog = get_catalog(data_dir)
        self.info: DictionaryInfo = self.catalog.resolve(lang, dictionary, source)
        self.catalog.ensure_dictionary(self.info)  # downloads lexicon + FST on first use
        self.lexicon: Optional[Lexicon] = (
            _load_lexicon(str(self.catalog.path(self.info.lexicon))) if use_lexicon else None)
        self.segmenter = Segmenter(self.lexicon)
        self.runtime: Optional[str] = resolve_runtime(runtime)
        self.device = device
        self._alphabet = frozenset(self.info.alphabet)
        self._fst_keeps: Optional[Callable[[str], bool]] = None
        self.backends = self._backend_order(backend)
        self._warned = set()

    def __repr__(self) -> str:
        return (f"G2P({self.info.id!r}, lang={self.info.lang!r}, backends={self.backends}, "
                f"runtime={self.runtime!r})")

    # ---- backends -------------------------------------------------------------

    def _byt5_choice(self) -> str:
        first = self.info.backend_for(self.runtime)
        if first.startswith("byt5"):
            return first
        scored = [k for k in self.info.scores if k.startswith("byt5") and k in self.catalog.models]
        if scored:
            return min(scored, key=lambda k: self.info.score(k, self.runtime).get("per", 9e9))
        return "byt5-pooled"

    def _backend_order(self, backend: str) -> List[str]:
        if backend == "auto":
            first = self.info.backend_for(self.runtime)
            return [first, self._byt5_choice() if first == "fst" else "fst"]
        if backend == "byt5":
            name = self._byt5_choice()
        elif backend == "fst" or backend in self.catalog.models:
            name = backend
        else:
            raise ValueError(f"unknown backend {backend!r}: use auto, fst, byt5 or one of "
                             f"{sorted(self.catalog.models)}")
        if name != "fst" and self.runtime is None:
            raise ImportError(f"backend {backend!r} needs a ByT5 runtime: {NO_RUNTIME}")
        return [name]  # the backend that the caller selected, with no fallback

    def _usable(self, name: str) -> bool:
        if name == "fst":
            return bool(self.info.fst) and self.catalog.path(self.info.fst).is_file()
        if name not in self.catalog.models:
            return False
        if self.runtime is None:
            if "runtime" not in self._warned:
                self._warned.add("runtime")
                warnings.warn("no ByT5 runtime is installed, so the FST transcribes the words that are "
                              f"not in the dictionary. For ByT5: {NO_RUNTIME}")
            return False
        return self.catalog.ensure_model(name, self.runtime)  # downloads the model on first use

    def _fst(self) -> FSTModel:
        return _load_fst(str(self.catalog.path(self.info.fst)))

    def _known(self, backend: Optional[str] = None) -> Optional[Callable[[str], bool]]:
        """Return a test for the characters that ``backend`` knows, or None if there is no test.

        The FST knows the characters in its symbol table and removes the
        other characters. These can be fewer than the characters of the
        dictionary, because the FST knows only the entries that aligned in
        training. For ByT5 (and for ``backend=None``), the known characters
        are the characters of the dictionary.
        """
        if backend == "fst" and self.info.fst:
            if self._fst_keeps is None and self.catalog.path(self.info.fst).is_file():
                self._fst_keeps = self._fst().keeps
            if self._fst_keeps is not None:
                return self._fst_keeps
        return self._alphabet.__contains__ if self._alphabet else None

    def _model_form(self, word: str, backend: Optional[str] = None) -> str:
        """Return the word in the form that the model saw in training.

        For each character, this method uses the first of these forms that the
        model knows (see ``_known``): the character, its lowercase form, its
        uppercase form. If the model knows none of these forms, the character
        does not change. Thus "Morgen" becomes "morgen" for a lowercase
        dictionary. It stays "Morgen" for a dictionary that writes nouns with
        a capital letter. Abkhaz Ӏ also stays the same in a dictionary that
        uses it. For the FST of wiktionary/ita_latn_broad, "Xilofonix" becomes
        "xilofonix": the dictionary has "X", but the FST does not know it.
        """
        word = nfc(word)
        known = self._known(backend)
        if known is None:
            return word
        out = []
        for ch in word:
            if ch == " " or known(ch):
                out.append(ch)
                continue
            low, up = ch.lower(), ch.upper()
            if all(known(c) for c in low):
                out.append(low)
            elif all(known(c) for c in up):
                out.append(up)
            else:
                out.append(ch)
        return nfc("".join(out))

    def _unknown(self, word: str, backend: Optional[str] = None) -> List[str]:
        """Return the characters of ``word`` that ``backend`` does not know, each one time.

        The FST removes these characters. ByT5 uses them, but it did not see
        them in the dictionary.
        """
        known = self._known(backend)
        if known is None:
            return []
        form = self._model_form(word, backend)
        return list(dict.fromkeys(c for c in form if not c.isspace() and not known(c)))

    def _run_backend(self, name: str, forms: List[str]) -> List[Optional[List[str]]]:
        if name == "fst":
            fst = self._fst()
            return [fst.decode(f) for f in forms]
        model = _load_byt5(str(self.catalog.model_dir(name, self.runtime)), self.runtime, self.device)
        return model.predict([(self.info.lang, self.info.source_tag, f) for f in forms])

    def predict(self, words: Iterable[str]) -> List[Optional[List[str]]]:
        """Return the model output only (no dictionary).

        With backend="auto": if the first backend gives no output for a word, the
        second backend transcribes it. ByT5 does this only if the dictionary has
        all the letters of the word (see ``_predict_into``).
        """
        words = list(words)
        results: List[Optional[List[str]]] = [None] * len(words)
        sources: List[Optional[str]] = [None] * len(words)
        self._predict_into(words, results, sources)
        return results

    def _predict_into(self, words, results, sources, forms=None) -> None:
        """Fill ``results`` and ``sources``, and ``forms`` (the text that the model got) if given."""
        todo = [k for k in range(len(words)) if words[k]]
        for i, name in enumerate(self.backends):
            label = "fst" if name == "fst" else "byt5"
            if i > 0 and label == "byt5":
                # The FST gave no output, usually because it knows no letter of the word.
                # For a word in a different script, ByT5 gives the phones of a different
                # convention (German "Привет" -> p rʲ ɪ vʲ e t̪), so it gets only the words
                # whose letters are all in the dictionary. (The FST outputs only phones of the
                # dictionary, so a fallback to the FST needs no such check.)
                todo = [k for k in todo if not self._unknown(words[k], "byt5")]
            # Checked lazily: a fallback model is only downloaded if some word needs it.
            if not todo:
                break
            if not self._usable(name):
                continue
            form = {k: self._model_form(words[k], label) for k in todo}  # the FST knows fewer characters
            uniq = list(dict.fromkeys(form.values()))
            out = dict(zip(uniq, self._run_backend(name, uniq)))
            for k in todo:
                if out.get(form[k]):
                    results[k], sources[k] = out[form[k]], label
                    if forms is not None:
                        forms[k] = form[k]
            todo = [k for k in todo if results[k] is None]

    # ---- public API -------------------------------------------------------------

    def tokens(self, text: str) -> List[Token]:
        """Divide ``text`` into tokens, transcribe each word token, and return the tokens."""
        tokens = self.segmenter.units(nfc(text))
        pending = []
        for tok in tokens:
            if not tok.is_word:
                continue
            variants = self.lexicon.get(tok.form) if (self.lexicon is not None and tok.form) else None
            if variants:
                tok.variants, tok.phones, tok.source = variants, variants[0], "lexicon"
            else:
                tok.form = None
                pending.append(tok)
        if pending:
            results: List[Optional[List[str]]] = [None] * len(pending)
            sources: List[Optional[str]] = [None] * len(pending)
            forms: List[Optional[str]] = [None] * len(pending)
            self._predict_into([t.text for t in pending], results, sources, forms)
            for tok, phones, src, form in zip(pending, results, sources, forms):
                tok.phones, tok.source = phones, src
                tok.form = form if form is not None else self._model_form(tok.text)
                tok.variants = [phones] if phones else []
        return tokens

    __call__ = tokens

    def transcribe(self, text: str, phone_sep: str = "", word_sep: str = " ",
                   keep_punctuation: bool = False, unknown: str = "?") -> str:
        """Return the pronunciation of ``text`` as one string.

        ``phone_sep`` goes between the phones of a word. The default is no
        text, which gives natural IPA. Use " " to show the phone boundaries.
        ``word_sep`` goes between the words. A word without a pronunciation
        becomes ``unknown``. If ``keep_punctuation`` is True, the punctuation
        and digits of the text stay in the output.
        """
        parts: List[str] = []
        for tok in self.tokens(text):
            if tok.is_word:
                parts.append(phone_sep.join(tok.phones) if tok.phones else unknown)
            elif keep_punctuation and tok.text.strip():
                parts.append(tok.text.strip())
        return word_sep.join(parts)

    def word(self, word: str) -> Optional[List[str]]:
        """Return the phones of one word (dictionary first, then the model)."""
        return self.batch([word])[0]

    def variants(self, word: str) -> List[List[str]]:
        """Return all dictionary variants of ``word``, or the one result of the model."""
        if self.lexicon is not None:
            found = self.lexicon.lookup(word)
            if found:
                return found
        phones = self.predict([word])[0]
        return [phones] if phones else []

    def batch(self, words: Iterable[str]) -> List[Optional[List[str]]]:
        """Return the phones of many single words. The models transcribe the words in batches."""
        words = list(words)
        results: List[Optional[List[str]]] = [None] * len(words)
        missing = []
        for k, w in enumerate(words):
            found = self.lexicon.lookup(w) if self.lexicon is not None else None
            if found:
                results[k] = found[0]
            else:
                missing.append(k)
        if missing:
            sub: List[Optional[List[str]]] = [None] * len(missing)
            srcs: List[Optional[str]] = [None] * len(missing)
            self._predict_into([words[k] for k in missing], sub, srcs)
            for k, phones in zip(missing, sub):
                results[k] = phones
        return results
