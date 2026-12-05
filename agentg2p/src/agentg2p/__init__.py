# -*- coding: utf-8 -*-
"""agentg2p: grapheme-to-phoneme (G2P) conversion with 717 pronunciation dictionaries.

agentg2p finds each word in the dictionary first. For a word that is not in
the dictionary, it uses a trained model. Each dictionary uses the model with
the better score on its held-out test set. This model is a Phonetisaurus FST
(decoded with Python and numpy only) or a ByT5 model (onnxruntime, or torch
and transformers, are necessary). agentg2p downloads data from the GitHub
release when it first uses the data. To download data before you use it, use
``agentg2p.download("de")``.

    import agentg2p
    agentg2p.transcribe("Guten Morgen", "de")       # 'ɡuːtʰn̩ mɔʁŋ'
    g2p = agentg2p.G2P("German")
    g2p("Guten Morgen")                              # tokens with phones and source
    agentg2p.languages()                             # language tags that have a dictionary
    agentg2p.dictionaries("eng")                     # all English dictionaries
"""

from functools import lru_cache
from pathlib import Path
from typing import List, Optional, Union

from .assets import DataNotFound, DictionaryInfo, find_data_dir, get_catalog
from .remote import download
from .fst import FSTModel
from .g2p import G2P
from .lexicon import Lexicon
from .text import Token

__version__ = "0.1.2"
__all__ = ["G2P", "Token", "DictionaryInfo", "FSTModel", "Lexicon", "DataNotFound", "load",
           "transcribe", "languages", "dictionaries", "find_data_dir", "download"]


@lru_cache(maxsize=16)
def _cached(lang, dictionary, source, backend, data_dir, runtime) -> G2P:
    return G2P(lang, dictionary=dictionary, source=source, backend=backend, data_dir=data_dir, runtime=runtime)


def load(lang: Optional[str] = None, *, dictionary: Optional[str] = None, source: Optional[str] = None,
         backend: str = "auto", data_dir: Optional[Union[str, Path]] = None, runtime: str = "auto") -> G2P:
    """Return a cached G2P for a language (code or English name) or a dictionary ID."""
    return _cached(lang, dictionary, source, backend, str(data_dir) if data_dir else None, runtime)


def transcribe(text: str, lang: Optional[str] = None, **kwargs) -> str:
    """Return the pronunciation of ``text`` as one string.

    The keyword arguments go to ``load`` and ``G2P.transcribe``.
    """
    load_keys = {"dictionary", "source", "backend", "data_dir", "runtime"}
    g2p = load(lang, **{k: v for k, v in kwargs.items() if k in load_keys})
    return g2p.transcribe(text, **{k: v for k, v in kwargs.items() if k not in load_keys})


def languages(data_dir: Optional[Union[str, Path]] = None) -> List[str]:
    """Return the language tags (ISO 639-3, sometimes with a variety) that have a dictionary."""
    return get_catalog(data_dir).languages()


def dictionaries(lang: Optional[str] = None,
                 data_dir: Optional[Union[str, Path]] = None) -> List[DictionaryInfo]:
    """Return all dictionaries, or the dictionaries for one language (the default first)."""
    catalog = get_catalog(data_dir)
    return catalog.candidates(lang) if lang else list(catalog.dictionaries)
