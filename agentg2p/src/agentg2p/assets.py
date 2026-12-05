# -*- coding: utf-8 -*-
"""Find the data folder, and select a dictionary for a language.

The data folder contains manifest.json, lexicons/, fst/, byt5/ and byt5-onnx/. agentg2p
uses the first of these folders that contains manifest.json: the ``data_dir``
argument, $AGENTG2P_DATA, ~/.cache/agentg2p. If you give ``data_dir``,
agentg2p uses only that folder. If no folder contains manifest.json, agentg2p
downloads it from the GitHub release (refer to remote.py). agentg2p downloads
the dictionaries and models when it first uses them.
"""

import json
import os
import warnings
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Union

from . import remote
from .byt5_onnx import MODEL_FILES as ONNX_FILES
from .langcodes import MACRO_MEMBERS, name_of, normalize_code

ENV_VAR = "AGENTG2P_DATA"
# Source tags whose phones are not IPA, so they are never a language's default.
NON_IPA_SOURCES = {"mfa-arpa", "mfa-jamo", "mfa-pinyin", "mfa-prosodylab"}
# The default for a code without a variety ("en") comes from this variety. For these
# languages, the dictionaries without a variety are small or mix varieties
# (mfa/english_mfa: 22% test PER). For other languages, no variety comes first.
MAIN_VARIETY = {"eng": "eng-us", "vie": "vie-n", "hye": "hye-e"}
_VARIETY_ALIASES = {"gb": "uk", "419": "la", "tw": "tw", "hk": "hk"}


class DataNotFound(FileNotFoundError):
    """agentg2p cannot find the data, or cannot download it."""


def candidate_dirs(explicit: Optional[Union[str, Path]] = None) -> List[Path]:
    dirs = []
    if explicit:
        dirs.append(Path(explicit))
    if os.environ.get(ENV_VAR):
        dirs.append(Path(os.environ[ENV_VAR]))
    dirs.append(Path.home() / ".cache" / "agentg2p")
    return dirs


def find_data_dir(explicit: Optional[Union[str, Path]] = None) -> Path:
    """Return the data folder. If no folder contains manifest.json, download it."""
    tried = candidate_dirs(explicit)
    for d in tried:
        if (d / "manifest.json").is_file():
            remote.update_data(d)
            return d
        if explicit:
            break
    target = Path(explicit) if explicit else remote.default_data_dir()
    if not remote.offline():
        try:
            return remote.fetch_manifest(target).parent
        except remote.DownloadError as e:
            raise DataNotFound(f"agentg2p data not found and the download failed: {e}") from e
    raise DataNotFound(
        "agentg2p data not found (looked for manifest.json in: " + ", ".join(str(d) for d in tried)
        + "). Unset AGENTG2P_OFFLINE to download it, or point $AGENTG2P_DATA at a data folder.")


@dataclass
class DictionaryInfo:
    """One dictionary in the manifest: its ID, language, size, files, backend and scores."""

    id: str
    source: str
    name: str
    lang: str
    source_tag: str
    words: int
    lexicon: str
    backend: str
    # The backend for the onnx runtime: the same rule, with the scores of the int8 ONNX
    # models (scores[<model>]["onnx"]). None in manifests before data-2026.12.04.2.
    backend_onnx: Optional[str] = None
    # The characters of the dictionary's words. The FST can know fewer (G2P._known).
    alphabet: str = ""
    # Entries that are words of running text (text.is_text_entry). None in older manifests.
    text_words: Optional[int] = None
    fst: Optional[str] = None
    asset: Optional[str] = None
    scores: Dict[str, dict] = field(default_factory=dict)
    fst_train_args: List[str] = field(default_factory=list)
    fst_coverage: Optional[float] = None
    notes: List[str] = field(default_factory=list)

    @property
    def language(self) -> str:
        return name_of(self.lang)

    def backend_for(self, runtime: Optional[str]) -> str:
        """Return the backend that the build selected for a ByT5 runtime ("torch", "onnx" or None)."""
        return self.backend_onnx if runtime == "onnx" and self.backend_onnx else self.backend

    def score(self, backend: str, runtime: Optional[str] = None) -> dict:
        """Return the test scores of a backend. For a ByT5 model and the onnx runtime: the int8 scores, if known."""
        s = self.scores.get(backend, {})
        return s.get("onnx", s) if runtime == "onnx" and backend != "fst" else s

    def summary(self) -> str:
        best = self.scores.get(self.backend, {})
        per = f"{best['per']:.2%}" if "per" in best else "n/a"
        return (f"{self.id} [{self.lang}, {self.source_tag}] {self.words} words, "
                f"backend {self.backend} (test PER {per})")


class Catalog:
    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)
        raw = (self.data_dir / "manifest.json").read_bytes()
        self.manifest = json.loads(raw.decode("utf-8"))
        # True if this is the manifest of the code's data release (remote.MANIFEST_SHA256).
        # agentg2p downloads archives only with this manifest (or with AGENTG2P_DATA_URL).
        self.pinned = remote.pinned(raw)
        known = set(DictionaryInfo.__dataclass_fields__)
        self.dictionaries: List[DictionaryInfo] = [
            DictionaryInfo(**{k: v for k, v in d.items() if k in known})
            for d in self.manifest["dictionaries"]]
        self.by_id = {d.id: d for d in self.dictionaries}
        self.by_name = {d.name: d for d in self.dictionaries}
        self.models: Dict[str, dict] = self.manifest.get("models", {})

    def path(self, rel: str) -> Path:
        return self.data_dir / rel

    # ---- installed data -------------------------------------------------------

    def installed(self, d: DictionaryInfo) -> bool:
        return self.path(d.lexicon).is_file() and (not d.fst or self.path(d.fst).is_file())

    def model_dir(self, name: str, runtime: str = "torch") -> Path:
        """Return the folder of a ByT5 model for a runtime ("torch" or "onnx")."""
        m = self.models[name]
        return self.path(m["onnx"]["path"] if runtime == "onnx" else m["path"])

    def _model_entry(self, name: str, runtime: str) -> Optional[dict]:
        """Return the manifest entry of the files of a model for a runtime, or None if the release has none."""
        m = self.models[name]
        return m.get("onnx") if runtime == "onnx" else m

    def model_installed(self, name: str, runtime: str = "torch") -> bool:
        if self._model_entry(name, runtime) is None:
            return False
        files = ONNX_FILES if runtime == "onnx" else ("model.safetensors",)
        folder = self.model_dir(name, runtime)
        return all((folder / f).is_file() for f in files)

    def ensure_dictionary(self, d: DictionaryInfo) -> None:
        """Download the lexicon and FST of the dictionary, if they are not in the data folder."""
        if self.installed(d):
            return
        if not d.asset:
            raise DataNotFound(f"{d.id}: files missing from {self.data_dir} and no download is listed")
        try:
            remote.fetch_asset(d.asset, self.data_dir, self.manifest, pinned_manifest=self.pinned)
        except remote.DownloadError as e:
            raise DataNotFound(f"{d.id}: {e}") from e

    def ensure_model(self, name: str, runtime: str = "torch") -> bool:
        """Download a ByT5 model for a runtime if it is not in the data folder. Return True if it is available."""
        if self.model_installed(name, runtime):
            return True
        entry = self._model_entry(name, runtime)
        if entry is None:
            warnings.warn(f"ByT5 model {name}: this data release has no files for the {runtime} runtime")
            return False
        asset = entry.get("asset")
        if not asset or remote.offline():
            return False
        try:
            remote.fetch_asset(asset, self.data_dir, self.manifest, pinned_manifest=self.pinned)
        except remote.DownloadError as e:
            warnings.warn(f"could not download ByT5 model {name}: {e}")
            return False
        return self.model_installed(name, runtime)

    def languages(self) -> List[str]:
        return sorted({d.lang for d in self.dictionaries})

    def _by_tag(self, tag: str) -> List[DictionaryInfo]:
        return [d for d in self.dictionaries if d.lang == tag or d.lang.startswith(tag + "-")]

    def _match(self, lang: str, fallback: bool = True) -> List[DictionaryInfo]:
        tag = normalize_code(lang)
        base, _, variety = tag.partition("-")
        if variety:
            tag = f"{base}-{_VARIETY_ALIASES.get(variety, variety)}"
        found = self._by_tag(tag)
        if not found and base in MACRO_MEMBERS:
            for member in MACRO_MEMBERS[base]:
                found = self._by_tag(f"{member}-{variety}" if variety else member)
                if found:
                    break
        if not found and variety and fallback:
            found = self._match(base)
        return found

    def candidates(self, lang: str) -> List[DictionaryInfo]:
        """Return the dictionaries for a language name or code, with the best default first.

        A code without a variety ("eng") also gives the dictionaries of all
        its varieties ("eng-us", "eng-uk").
        """
        return sorted(self._match(lang), key=self._rank)

    @staticmethod
    def _rank(d: DictionaryInfo):
        base, _, variety = d.lang.partition("-")
        group = 0 if d.lang == MAIN_VARIETY.get(base) else 2 if variety else 1
        # Size counts only words of running text. Some Common Voice dictionaries
        # contain many tokens with punctuation, or full sentences (mfa/thai_cv).
        size = d.text_words if d.text_words is not None else d.words
        return (d.name.endswith("_filtered"), d.source_tag in NON_IPA_SOURCES,
                "inventory" in " ".join(d.notes), group, -size, d.id)

    def resolve(self, lang: Optional[str] = None, dictionary: Optional[str] = None,
                source: Optional[str] = None) -> DictionaryInfo:
        """Return the dictionary for ``dictionary``, or the default dictionary for ``lang``.

        A language code has priority over a dictionary name. Many Charsiu
        dictionaries have a language code as name ("rus", "ice"). Thus "rus"
        gives the default Russian dictionary, the same as "ru" and "Russian".
        ``lang`` gives a dictionary by its ID, or by a name that is not a
        language. ``source`` is a filter also for a dictionary that you name.
        """
        if dictionary:
            d = self.by_id.get(dictionary) or self.by_name.get(dictionary)
            if d is None:
                raise KeyError(f"unknown dictionary {dictionary!r}; see agentg2p.dictionaries()")
        elif not lang:
            raise ValueError("give a language (e.g. 'deu', 'de' or 'German') or a dictionary id")
        else:
            d = self.by_id.get(lang)
            if d is None and lang in self.by_name and not self._match(lang, fallback=False):
                d = self.by_name[lang]
        if d is not None:
            if source and source not in (d.source, d.source_tag):
                raise KeyError(f"dictionary {d.id!r} is not from source {source!r}")
            return d
        found = self.candidates(lang)
        if source:
            found = [d for d in found if source in (d.source, d.source_tag)]
        if not found:
            raise KeyError(f"no dictionary for language {lang!r}"
                           + (f" with source {source!r}" if source else "")
                           + "; see agentg2p.languages()")
        return found[0]


@lru_cache(maxsize=8)
def _catalog(path: str) -> Catalog:
    return Catalog(Path(path))


def get_catalog(data_dir: Optional[Union[str, Path]] = None) -> Catalog:
    return _catalog(str(find_data_dir(data_dir).resolve()))
