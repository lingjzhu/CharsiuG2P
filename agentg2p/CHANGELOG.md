# Changelog

`agentg2p.__version__` gives the code version. Data releases are separate GitHub releases. The code downloads data from the release in `agentg2p.remote.DATA_RELEASE` (now `data-2026.12.04.2`).

## 0.1.2 (not released)

- New: ByT5 without torch. The new `onnx` extra installs onnxruntime: `pip install "agentg2p[onnx]"`. Then agentg2p runs the ByT5 models in ONNX format with int8 weights (8.3 MB for each model, against 29 MB for torch). Now:
  - `runtime=` in `G2P`, `agentg2p.load` and `agentg2p.transcribe`, and `-r`/`--runtime` on the command line, select the ByT5 runtime: `auto` (torch if it is installed, then onnxruntime), `torch` or `onnx`. `agentg2p.download(..., runtime=...)` downloads the model files of a runtime.
  - `agentg2p.byt5_onnx` contains a copy of the beam search of transformers 5.14, in numpy. With float32 weights, the ONNX models give the same output as torch on 6,000 of 6,000 test words.
  - With the int8 weights, 99.62% of the outputs on all 2,086,584 test words are the same as with torch. The phone error rate changes from 4.9780% to 4.9781% (all test words together).
  - For each dictionary, the onnx runtime uses the model with the fewest phone errors of the int8 models (`backend_onnx` in the manifest). This is a different model for 13 dictionaries.
  - onnxruntime changes the int8 weights to float32 when it loads a model, and calculates in float32. Thus the output of a word does not depend on the other words in a batch. On 400 test words, onnxruntime 1.16, 1.17 and 1.32 gave the same output. The weights do not use `DequantizeLinear`: onnxruntime 1.32 changed `DequantizeLinear` + `MatMul` into `MatMulNBits`, and gave logits up to 0.07 away from float32. Dynamic int8 quantization (int8 activations) was not faster, and changed 2.2% to 2.8% of the outputs on 3,000 test words of each model.
  - Speed on one CPU core (Apple M3 Pro): approximately 23 ms for each word with onnxruntime, and 55 ms or more with torch.
- New data release `data-2026.12.04.2`. It adds 4 archives `byt5-onnx__<condition>.tar` (8.3 MB each). The other 721 archives are the same as in `data-2026.12.04`. The manifest has the int8 scores (`scores[<model>].onnx`) and `backend_onnx`.
- CI runs the tests with onnxruntime on Linux, macOS and Windows, with Python 3.9 and 3.13, and with the lowest permitted version (onnxruntime 1.17). onnxruntime 1.16 is not permitted: its Linux library asks for an executable stack, and current Linux systems (glibc) refuse to load it. The tests use a small trained T5 in ONNX format (`tests/fixtures/onnx`), with the output of transformers.

- Security fix: the FST files kept their symbol tables as numpy object arrays, and agentg2p loaded them with `allow_pickle=True`. Thus a changed FST file could run code when agentg2p loaded it. This applies to all 717 FSTs of the data releases up to `data-2026.12.02.2`. Now:
  - The symbol tables are UTF-8 JSON text in `uint8` arrays (`isyms_json`, `osyms_json`). `FSTModel.load` uses `allow_pickle=False`.
  - A file in the old format causes `OldFormatError` (from `G2P`: `DataNotFound`). agentg2p does not unpickle the file.
  - New data release `data-2026.12.04`. It contains the 717 FSTs in the new format. For 716 FSTs, all arrays and symbols are the same as before. The lexicons and the 4 ByT5 archives are the same as in `data-2026.12.02.2`.
  - Fix: `mfa/tamil_cv` is the one different FST. On 2026-11-19, a second training run escaped the reserved characters of its 2 entries with `_`. But the build did not convert the new model, because the downloaded file kept an older time stamp. Thus the data releases up to `data-2026.12.02.2` contained the model from before the second run. Now the release contains the new model. On all 135,739 words of the dictionary, the two models give the same output.
  - agentg2p 0.1.1 and older cannot read the new FST files.
- Security fix: agentg2p checked each archive against the SHA-256 in `manifest.json`, but it did not check the manifest. Also, the manifest selected the repository and the release of the downloads (`release.repo`, `release.tag`). Thus a changed manifest on GitHub or in the data folder could change all data. Now:
  - The code contains the SHA-256 of the manifest of its data release (`remote.MANIFEST_SHA256`). agentg2p checks the manifest when it downloads it, and when it opens a data folder.
  - agentg2p downloads archives only with this manifest, and only from `DATA_RELEASE`. The manifest does not select the URL.
  - If the manifest in the data folder has the tag of the release but a different SHA-256, agentg2p downloads the manifest again and removes the installed files. It downloads them again when it uses them.
  - If agentg2p cannot download the manifest of a new release, it uses the installed files, but it does not download more files with the old manifest.
  - If you set `AGENTG2P_DATA_URL`, you select the source of the data. Then agentg2p does not compare the manifest with the hash in the code.
  - `tools/make_release.py` shows the SHA-256 of the manifest. CI and `publish.yml` compare `MANIFEST_SHA256` with the release on GitHub (`tools/check_data_release.py`).
- Security fix: ByT5 loads only `model.safetensors` (`use_safetensors=True`). Before, transformers could also load a `pytorch_model.bin` file, which uses pickle.
- Security fix: the README and the server said that only the window can use the server of `agentg2p ui`. But the server wrote its token into the page, and each local program could read the page. Then the program could use the API, for example to change the preferences. Now:
  - The server does not send the token. `agentg2p ui` gives it to the window in the URL fragment (`#k=...`). A browser does not send the fragment to a server.
  - With `--browser`, agentg2p shows the address with the token. On Linux and Windows, the browser opens a redirect file that only you can read. Thus the token is not in the arguments of the browser, which other users can see.
  - Web pages and the programs of other users cannot use the server. A program that runs as you can use it, but such a program can also read and change your files. The README now tells this.
- pywebview is now in the optional `ui` extra: `pip install "agentg2p[ui]"`. Without it, `agentg2p ui` opens the interface in the browser. Thus a computer without a desktop does not install pywebview, pyobjc (macOS) or pythonnet (Windows). CI tests without pywebview, and with the `ui` extra on macOS.
- The package uses the `uv_build` build backend, not setuptools. The wheel and the sdist contain the same files as before. The version is in `pyproject.toml`, and `__version__` has the same value (a test makes sure of this).
- For development, the repository uses uv and the lock file `uv.lock`. Refer to "Development" in the README. CI uses uv. CI now also tests Python 3.9 on Ubuntu, and the lowest dependency versions that `pyproject.toml` permits.
- Fix: the `certifi` dependency had no lowest version. The lowest version on PyPI, 0.0.1, does not operate with Python 3. The dependency is now `certifi>=2017.4.17`.
- Fix: if the FST gave no output for a word, ByT5 transcribed it, also a word in a different script. ByT5 then gave the phones of a different language under the name of the dictionary. For example, `Привет` in `mfa/german_mfa` gave `p rʲ ɪ vʲ e t̪`. This also occurred with `backend="fst"`, and agentg2p could download a ByT5 model (29 MB) for it. Now:
  - ByT5 transcribes a word for the FST only if all letters of the word are in the dictionary. A different word gets no transcription. The desktop window flags it: "No transcription: П р и в е т never appear in this dictionary".
  - If you give a backend (`fst`, `byt5` or a model name), only that backend transcribes. Without torch, `backend="byt5"` raises ImportError. Before, the FST transcribed in its place.
  - Only words with letters that are not in the dictionary change. In a check of 48,726 words in the 438 dictionaries that use the FST, only the words in a different script changed.
- Fix: the build selected the backend of a dictionary by test PER values with different rounding. The FST values were rounded to 0.01%, and the ByT5 values to 6 decimals. Thus ByT5 was selected for 16 dictionaries where the FST and ByT5 have the same number of phone errors. For example, `wiktionary/apw_latn_narrow`: 52 errors of 86 phones for both, but 60.47% for the FST and 60.4651% for ByT5. The rule is that the FST is used if the PER is the same. Now the build compares the numbers of phone errors. These 16 dictionaries now use the FST, and also `wiktionary/fra_latn_broad`. For `wiktionary/fra_latn_broad` and `mfa/belarusian_cv`, the rounded FST value does not show which model is better, so the FST stays selected and the dictionary has a note.
- New data release `data-2026.12.02.2`. The archives are the same as in `data-2026.12.02`. Only `manifest.json` changed: the backends of 17 dictionaries, the exact PER values, the numbers of phone errors (`phone_errors`, `n_phones`) and 2 notes.
- Fix: the FST knows only the letters of the dictionary entries that aligned in training. In 89 dictionaries, the FST does not know some letters of the dictionary (840 letters in total). agentg2p changed the case of a letter to the case of the dictionary, not of the FST, and the desktop window flagged only the letters that are not in the dictionary. Thus the FST dropped some letters with no flag. For example, `Xilofonix` in `wiktionary/ita_latn_broad` gave `i l o f o n i k s`. Now:
  - agentg2p changes a letter to the case that the FST knows (82 letters in 16 dictionaries). `Xilofonix` gives `k s i l o f o n i k s`. Only words with a letter that the FST dropped change.
  - The desktop window flags each letter that the FST drops: "啻 dropped: the FST does not know this letter".
- Fix: the default dictionary was the dictionary with the most entries. Some Common Voice dictionaries contain many transcript tokens with punctuation (43% of `mfa/polish_cv`) or full sentences (65% of `mfa/thai_cv`). agentg2p cannot find these entries in text. Now the default is the dictionary with the most words of running text (`text_words` in the manifest). The default changes for 1 language: Thai, from `mfa/thai_cv` to `mfa/thai_mfa`. A dictionary with 10% or more of such entries has a note, because its test PER includes them.
- New data release `data-2026.12.02`. The archives are the same as in `v0.1.0`. Only `manifest.json` changed: it has `text_words` and the new notes. Data release tags now start with `data-`, so that they are different from code version tags.
- A data folder from an older data release changes to the release of the code when agentg2p opens it. agentg2p downloads the new manifest and removes only the files of the archives that changed. Archives always come from the release of the manifest that lists them, so their SHA-256 values agree.
- Fix: a language code without a variety gave only the dictionaries without a variety. For example, `dictionaries("eng")` and `agentg2p --list eng` gave 1 of the 15 English dictionaries. Now the code gives the dictionaries of all varieties, also in the desktop window. The default dictionary changes for 3 languages:
  - English: `mfa/english_mfa` (test PER 22.17%) changes to `charsiu/eng-us` (7.57%), from the main variety US English.
  - Vietnamese: `mfa/vietnamese_cv` (2,789 words) changes to `charsiu/vie-n` (70,901 words), from the main variety Northern Vietnamese.
  - Armenian: `mfa/armenian_cv` (3,440 words) changes to `wiktionary/hye_armn_e_narrow` (17,685 words), from the main variety Eastern Armenian.
- Fix: an ISO 639-3 or ISO 639-2/B code gave the Charsiu dictionary with that name, not the default dictionary of the language. For example, `rus` gave `charsiu/rus`, but `ru` and `Russian` gave `mfa/russian_mfa`. 50 codes had this problem, for example `jpn`, `ice` and `eng-uk`. Now a language code has priority over a dictionary name, and the library and the desktop window select the same default. `source=` is now a filter also for a dictionary that you name.
- New desktop window, `agentg2p ui`, for persons who do not write code:
  - The window has four views: Transcribe, Word list (TXT, CSV or TSV input, TSV output), Compare (one word in all dictionaries of a language) and Dictionaries (show and download).
  - Each word shows its source (dictionary, FST or ByT5). The window flags letters that a model does not use. It also flags numbers, because agentg2p does not transcribe numbers.
  - `agentg2p ui --browser` opens the window in a browser.

  The native window uses pywebview, in the `ui` extra (refer to the entry above). On Linux, pywebview also uses GTK or Qt. If pywebview, or GTK and Qt, are not installed, `agentg2p ui` opens the browser.
- PyPI package:
  - SPDX license metadata (`MIT`). `LICENSE` and `DATA_LICENSE.md` are the license files.
  - One source for the version number.
  - Python version classifiers and project URLs.
  - The source distribution now contains the tests, the test fixtures and the release tool.
- `agentg2p --version` shows the code version and the data version.
- The README links are now absolute URLs. Thus the links operate on PyPI.
- CI builds the sdist and the wheel, and checks them (`twine check --strict`). Then CI installs the wheel into a clean environment, and runs the tests from the unpacked sdist.
- New `publish` workflow. It uploads to PyPI or TestPyPI with trusted publishing (refer to `RELEASING.md`).

## 0.1.1 (2026-11-19)

- On Python installations without usable system certificates, data downloads failed with `CERTIFICATE_VERIFY_FAILED`. An example is the macOS installer from python.org. If the system certificates fail, the downloads now use the CA bundle of certifi. certifi is a new dependency.

## 0.1.0 (2026-11-19)

- First release:
  - Dictionary lookup, then the FST or ByT5 backend of each dictionary.
  - A Phonetisaurus decoder in pure Python.
  - Text segmentation and a CLI.
- Data release `v0.1.0`: 717 dictionaries and 4 ByT5 models. agentg2p downloads them when it first uses them.
