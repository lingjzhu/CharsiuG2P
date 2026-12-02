# Changelog

`agentg2p.__version__` gives the code version. Data releases are separate GitHub releases. The code downloads data from the release in `agentg2p.remote.DATA_RELEASE` (now `v0.1.0`).

## 0.1.2 (not released)

- Fix: an ISO 639-3 or ISO 639-2/B code gave the Charsiu dictionary with that name, not the default dictionary of the language. For example, `rus` gave `charsiu/rus`, but `ru` and `Russian` gave `mfa/russian_mfa`. 50 codes had this problem, for example `jpn`, `ice` and `eng-uk`. Now a language code has priority over a dictionary name, and the library and the desktop window select the same default. `source=` is now a filter also for a dictionary that you name.
- New desktop window, `agentg2p ui`, for persons who do not write code:
  - The window has four views: Transcribe, Word list (TXT, CSV or TSV input, TSV output), Compare (one word in all dictionaries of a language) and Dictionaries (show and download).
  - Each word shows its source (dictionary, FST or ByT5). The window flags letters that a model does not use. It also flags numbers, because agentg2p does not transcribe numbers.
  - `agentg2p ui --browser` opens the window in a browser.

  pywebview is a new dependency. On Linux, pywebview also uses GTK or Qt. If GTK and Qt are not installed, `agentg2p ui` opens the browser.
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
