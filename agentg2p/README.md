# agentg2p

agentg2p changes text into pronunciations (grapheme-to-phoneme conversion, G2P). It operates for approximately 350 languages. Most dictionaries give the pronunciations in IPA.

```python
import agentg2p

agentg2p.transcribe("Guten Morgen", "de")
# 'ɡuːtʰn̩ mɔʁŋ'
```

For each word, agentg2p does these steps:

1. It finds the word in a pronunciation dictionary. There are 717 dictionaries from MFA, WikiPron and CharsiuG2P.
2. If the dictionary does not contain the word, a trained model gives the pronunciation. Each dictionary uses the model with the lower error rate on that dictionary: a Phonetisaurus FST or a ByT5 neural model.
3. If that model is not available or gives no result, agentg2p uses the other model.

## Install

```bash
pip install git+https://github.com/extreme-coder/agentg2p-lib
```

This installs dictionary lookup and the FST models. It does not install a ByT5 runtime or the desktop window.

For the ByT5 models, install one of two extras. For some languages, for example Korean, ByT5 is more accurate than the FST.

- `onnx`: onnxruntime, and the ByT5 models in ONNX format with int8 weights (8.3 MB for each model). This extra is smaller and faster. Its output is almost the same as the output of torch (refer to "Accuracy").
- `neural`: torch and transformers, and the original ByT5 models (29 MB for each model).

```bash
pip install "agentg2p[onnx] @ git+https://github.com/extreme-coder/agentg2p-lib"
pip install "agentg2p[neural] @ git+https://github.com/extreme-coder/agentg2p-lib"
```

The onnxruntime package is approximately 11 to 28 MB. The torch package is approximately 74 to 890 MB, and on Linux, pip can also install the CUDA libraries. Without a ByT5 extra, the FST transcribes all words that are not in the dictionary. If torch and onnxruntime are both installed, agentg2p uses torch. To select the runtime, use `runtime=` (refer to "Use").

For the desktop window, install the `ui` extra. The extra adds pywebview. Without the `ui` extra, `agentg2p ui` opens the same interface in your browser.

```bash
pip install "agentg2p[ui] @ git+https://github.com/extreme-coder/agentg2p-lib"
```

To install two extras, use a comma, for example `agentg2p[onnx,ui]`.

With [uv](https://docs.astral.sh/uv/), add agentg2p to your project with `uv add`:

```bash
uv add "agentg2p @ git+https://github.com/extreme-coder/agentg2p-lib"
uv add "agentg2p[onnx] @ git+https://github.com/extreme-coder/agentg2p-lib"     # with the ByT5 models
```

To use only the `agentg2p` command and the desktop window, install agentg2p as a uv tool:

```bash
uv tool install "agentg2p[ui] @ git+https://github.com/extreme-coder/agentg2p-lib"
```

## Use

```python
import agentg2p

g2p = agentg2p.G2P("German")                 # language: a code ("de", "deu") or an English name
for tok in g2p("Guten Morgen, Welt!"):
    if tok.is_word:
        print(tok.text, tok.phones, tok.source)   # source: lexicon (the dictionary), fst or byt5

g2p.word("Morgen")                           # ['m', 'ɔ', 'ʁ', 'ŋ']
g2p.variants("Morgen")                       # all pronunciations in the dictionary
g2p.batch(["Haus", "Häuschen"])              # many words in one call
g2p.transcribe("Guten Morgen", phone_sep=" ", word_sep=" | ")

agentg2p.languages()                         # all language tags
agentg2p.dictionaries("eng")                 # all English dictionaries, the default first
agentg2p.G2P(dictionary="wiktionary/eng_latn_us_broad")   # a specific dictionary
agentg2p.G2P("fra", backend="fst")           # only this model: fst, byt5, byt5-pooled and others
agentg2p.G2P("kor", runtime="onnx")          # the ByT5 runtime: auto (default), torch or onnx
```

On the command line:

```bash
agentg2p -l de "Guten Morgen"
agentg2p -l en-US --words < words.txt        # one output line per word: word<TAB>phones<TAB>source
agentg2p --list                              # all language tags
agentg2p --list eng                          # the dictionaries for one language, with test error rates
agentg2p -l ko -r onnx "안녕하세요"            # -r: the ByT5 runtime (auto, torch or onnx)
```

## Desktop window

```bash
agentg2p ui                 # open the agentg2p window
agentg2p ui --browser       # open the same interface in your default browser
```

The window gives all functions of the library without code. It has four views:

- **Transcribe:** Type or paste text. The window shows the phones of each word and their source (dictionary, FST or ByT5). It flags each word with letters that the model does not know, because the model does not use these letters. It also flags numbers, because agentg2p does not transcribe numbers.
- **Word list:** Open a TXT, CSV or TSV file. Export the results as a TSV file.
- **Compare:** This view shows one word in all dictionaries of the language, with all variants.
- **Dictionaries:** This view shows all 717 dictionaries, with their notation, size, model and test error rate. You can download each dictionary from this view.

The window needs the `ui` extra (pywebview). If pywebview is not installed, `agentg2p ui` opens your browser. On Linux, pywebview also uses GTK or Qt. If GTK and Qt are not installed, `agentg2p ui` opens your browser.

The window uses a small server on `127.0.0.1`. Each call to the server must contain a random key (token). The server does not send the key. `agentg2p ui` gives the key only to the window, in the part of the address after `#`. Thus web pages, and the programs of other users on the computer, cannot use the server. A program that runs as you can use the server. But such a program can also read and change your files.

With `--browser`, agentg2p shows the address with the key. To open the interface again, use this address. The address without the key does not open the interface.

The window keeps its preferences in `~/.config/agentg2p/ui.json`.

## Data

The dictionaries and models (1.6 GB in total) are on the [data-2026.12.04.2 release](https://github.com/extreme-coder/agentg2p-lib/releases/tag/data-2026.12.04.2). agentg2p **downloads only the files that it uses, when it first uses them**. For example, the default German dictionary is approximately 17 MB. A ByT5 model is 8.3 MB for onnxruntime, or 29 MB for torch. agentg2p downloads only the model files of the runtime that it uses.

agentg2p checks each file against its SHA-256 hash in the manifest of the release (`manifest.json`). The code contains the SHA-256 hash of this manifest. Thus agentg2p uses only the data as it was published, also if a file on GitHub changes. The data files do not use pickle, so a data file cannot run code when agentg2p loads it.

- agentg2p keeps the data in `~/.cache/agentg2p`. To use a different folder, set `AGENTG2P_DATA`.
- To download data before you use it, run `agentg2p --download de fr ja`. To download all data, run `agentg2p --download-all`. In Python, use `agentg2p.download("de", "fr")`.
- To stop all downloads, set `AGENTG2P_OFFLINE=1`.
- To download from a different server, set `AGENTG2P_DATA_URL` to the address of the release files. Then you select the source of the data, and agentg2p does not compare the manifest with the hash in the code. It still checks each file against the manifest.
- If the data folder contains data from an older release, agentg2p changes it to the release of the code when it opens the folder. It downloads again only the files that changed. If it cannot download the new manifest, it uses the installed files, but it does not download more files.
- The FST files of `data-2026.12.04` have a new format without pickle. agentg2p 0.1.1 and older cannot read them, and agentg2p 0.1.2 does not read the older format. Thus do not use one data folder with agentg2p 0.1.1 and a newer version.

## Languages and dictionaries

- **Language:** Give the language in one of these forms:
  - an ISO 639-3 tag, as the dictionaries use it (`deu`, `eng-us`, `cmn-tw`)
  - an ISO 639-1 code (`de`, `en-GB`, `pt-BR`)
  - an ISO 639-2/B code (`ger`)
  - an English name (`German`, `Mandarin`).

  For a macrolanguage, agentg2p uses a member language (`zh` → Mandarin, `ar` → an Arabic variety, `no` → Bokmål or Nynorsk).
- **More than one dictionary:** Most languages have more than one dictionary. Each dictionary has its own transcription convention, for example the MFA phone set, or WikiPron broad or narrow IPA.
- **Default dictionary:** The default is the IPA dictionary with the most words for the language. agentg2p counts only the entries that are words of running text. It does not count entries with punctuation or digits, for example the Common Voice transcript tokens `szkole,` and `"...Poco`. In a script without spaces, it also does not count entries of more than 16 characters (sentences). An ARPAbet, jamo, pinyin or Prosodylab dictionary is never the default.
- **Varieties:** A language code without a variety (`en`, `eng`) gives the dictionaries of all varieties (`eng-us`, `eng-uk` and others). For English, Vietnamese and Armenian, the default comes from the main variety: US English (`eng-us`), Northern Vietnamese (`vie-n`) and Eastern Armenian (`hye-e`). For other languages, a dictionary without a variety has priority. To use a different variety, give its code, for example `en-GB`.
- **Specific dictionary:** If the convention is important, use `dictionary=` or `source=`. The lookup and the models always use the same dictionary. Thus the output always has one convention.
- **Language code or dictionary name:** Some Charsiu dictionaries have a language code as name, for example `rus`. A language code always gives the default dictionary of the language. Thus `rus`, `ru` and `Russian` give the same dictionary. To use the Charsiu dictionary, give its ID: `dictionary="charsiu/rus"`.

## How agentg2p divides text

- **Words:** A word is a sequence of letters and combining marks. Apostrophes, hyphens and ZWJ/ZWNJ characters can also occur between its letters. agentg2p keeps digits and punctuation in the text, but it does not transcribe them.
- **Dictionary entries with more than one word** ("ice cream", Vietnamese syllable groups): agentg2p transcribes these words as one unit. If more than one entry is possible, it uses the longest entry.
- **Hyphenated compounds:** If a hyphenated compound is not in the dictionary, agentg2p divides it at the hyphens.
- **Scripts without spaces** (Chinese, Japanese, Thai, Lao, Khmer, Burmese): agentg2p divides the text into dictionary words. A model transcribes the parts that are not in the dictionary.
- **Case:** Before a word goes to a model, agentg2p changes each letter to the case that the model knows. For example, `Morgen` becomes `morgen` for a lowercase dictionary. It stays `Morgen` for a dictionary that writes nouns with a capital letter. The FST knows only the letters of the dictionary entries that aligned in training. Thus, it can know fewer letters than the dictionary. For example, the `wiktionary/ita_latn_broad` FST changes `Xilofonix` to `xilofonix`, because it does not know `X`.
- **Unknown letters:** The FST does not use the letters that it does not know. ByT5 uses all letters, also the letters that are not in the dictionary. The desktop window flags the letters that the FST does not use, and the letters that are not in the dictionary.

## Accuracy

- **Words in the dictionary:** agentg2p gives the first pronunciation in the dictionary. `variants()` gives all pronunciations.
- **Other words:** Each dictionary uses the model with the lower phone error rate (PER) on the held-out 10% test set of that dictionary. If the FST and ByT5 have the same PER, the dictionary uses the FST. The median test PER of the selected model is 0.73% for MFA, 10.1% for WikiPron and 1.2% for Charsiu dictionaries. The true error rates can be slightly higher, because the same test set selected the model.
- **Fallback:** If the model of the dictionary gives no output for a word, the other model transcribes the word. ByT5 does this only if all letters of the word are in the dictionary. For a word in a different script, ByT5 gives the phones of a different convention (`Привет` in German gave `p rʲ ɪ vʲ e t̪`). Thus such a word gets no transcription: `None`, or `?` from `transcribe()`. If you give a model with `backend=`, only that model transcribes words.
- **Values for each dictionary:** `agentg2p --list LANG` shows them. The manifest also contains them.
- **FST decoder:** The decoder uses only Python and numpy. It does not use the Phonetisaurus binaries, which are for Linux only. On 81,628 test words from all 717 models, it gives the same output as `phonetisaurus-g2pfst`. There are only 411 differences. For each of these words, two outputs have the same path cost, and the two decoders select different outputs.
- **ByT5 with torch:** Its output is the same as the output of the original evaluation code on 6,000 of 6,000 test words.
- **ByT5 with onnxruntime:** The ONNX models give the same output as torch if they use float32 weights: 6,000 of 6,000 test words. The released ONNX models have int8 weights. On all 2,086,584 test words of the four models, 99.62% of the outputs are the same as with torch. The phone error rate changes from 4.9780% to 4.9781% (all test words together). For each dictionary, the onnx runtime uses the model with the fewest phone errors of the int8 models. This is a different model for 13 dictionaries. onnxruntime calculates in float32, so the output of a word does not depend on the other words in a batch. On 400 test words, the output was the same with onnxruntime 1.16, 1.17 and 1.32.
- **Speed (one CPU core, Apple M3 Pro):** The FST transcribes a word in approximately 0.2 ms. ByT5 transcribes a word in approximately 23 ms with onnxruntime, and in 55 ms or more with torch (in batches of 64, with 5 beams).

## Limits

- agentg2p does not expand numbers, abbreviations or symbols.
- agentg2p transcribes each word alone, without context. A heteronym (*read*, *lead*) gets the first pronunciation in the dictionary. Pronunciations do not change across word boundaries.
- The test PER applies to held-out dictionary words. Names and loanwords are usually more difficult.
- You must give the language of the text. agentg2p does not identify languages.

## Data sources and licenses

The data comes from [MFA](https://mfa-models.readthedocs.io/), [WikiPron](https://github.com/CUNY-CL/wikipron) (Wiktionary) and [CharsiuG2P](https://github.com/lingjzhu/CharsiuG2P). The models are trained on this data. Refer to [DATA_LICENSE.md](https://github.com/extreme-coder/agentg2p-lib/blob/main/DATA_LICENSE.md). The code has the MIT license ([LICENSE](https://github.com/extreme-coder/agentg2p-lib/blob/main/LICENSE)).

The desktop window contains two fonts, [Archivo](https://github.com/Omnibus-Type/Archivo) and [Charis SIL](https://software.sil.org/charis/). Both fonts have the SIL Open Font License. The license texts are in [`src/agentg2p/ui/static/fonts/`](https://github.com/extreme-coder/agentg2p-lib/tree/main/src/agentg2p/ui/static/fonts). The English language names in the window come from the [ISO 639-3 code tables](https://iso639-3.sil.org/code_tables/download_tables) of SIL International.

## Development

The repository uses [uv](https://docs.astral.sh/uv/). The file `uv.lock` contains the versions of all dependencies for development and CI.

```bash
uv sync                          # make .venv with agentg2p and its dependencies
uv sync --extra onnx             # also install onnxruntime
uv sync --extra neural           # also install torch and transformers
uv sync --extra ui               # also install pywebview (the desktop window)
uv run python -m unittest discover -s tests
AGENTG2P_TEST_BUNDLE=~/.cache/agentg2p uv run python -m unittest discover -s tests   # with a full data folder
```

If you change the dependencies in `pyproject.toml`, run `uv lock`, and commit `uv.lock` with the change. Without uv, `pip install -e .` also installs agentg2p for development.

To release code (to PyPI) or data (to GitHub Releases), refer to [RELEASING.md](https://github.com/extreme-coder/agentg2p-lib/blob/main/RELEASING.md). For the changes in each version, refer to [CHANGELOG.md](https://github.com/extreme-coder/agentg2p-lib/blob/main/CHANGELOG.md).
