# Release procedure for agentg2p

The code and the data have separate releases:

- **Code:** PyPI has the code as the `agentg2p` package. The version is `version` in `pyproject.toml`, and `__version__` in `src/agentg2p/__init__.py` has the same value.
- **Data:** A GitHub release contains the dictionaries and models. The current data release is [`data-2026.12.04.2`](https://github.com/extreme-coder/agentg2p-lib/releases/tag/data-2026.12.04.2). The first data release, `v0.1.0`, was also the first code release. The code downloads from the release in `DATA_RELEASE` in `src/agentg2p/remote.py`. `MANIFEST_SHA256` in the same file is the SHA-256 of the `manifest.json` of this release.

## One-time PyPI configuration (trusted publishing, no API token)

1. Make an account on <https://pypi.org>.
2. Enable two-factor authentication for the account.
3. (Optional, recommended) Do steps 1 and 2 on <https://test.pypi.org> also.
4. On PyPI, open *Your account → Publishing → Add a new pending publisher* (<https://pypi.org/manage/account/publishing/>). Enter these values:
   - PyPI project name: `agentg2p`
   - Owner: `extreme-coder`
   - Repository name: `agentg2p-lib`
   - Workflow name: `publish.yml`
   - Environment name: `pypi`
5. On TestPyPI, add the same publisher, with the environment name `testpypi`.
6. On GitHub, open *Settings → Environments*. Make two environments: `pypi` and `testpypi`.
7. (Optional) Add yourself as a required reviewer on `pypi`. Then each upload waits for your approval.

`.github/workflows/publish.yml` uploads only from these environments, with `pypa/gh-action-pypi-publish`. GitHub confirms the identity of the workflow run. Thus the repository does not keep a secret.

## Release a new code version

1. **Version and notes:** Increase the version with `uv version --bump patch` (or `minor`). This command changes `version` in `pyproject.toml` and `uv.lock`. Then change `__version__` in `src/agentg2p/__init__.py` to the same value. A test (`tests/test_package.py`) makes sure that the two values are the same. In `CHANGELOG.md`, move the "not released" notes to the new version, with the date of the release.
2. **First PyPI release only:** In `README.md`, change the install commands to these commands:
   ```bash
   pip install agentg2p
   pip install "agentg2p[neural]"     # with the ByT5 models (torch and transformers)
   ```
   Also change the uv commands to `uv add agentg2p` and `uv tool install agentg2p`. Keep `pip install git+https://github.com/extreme-coder/agentg2p-lib` as the command for the latest code from GitHub.
3. **Local checks:** Run these commands:
   ```bash
   uv build --clear                     # dist/agentg2p-X.Y.Z.tar.gz and the .whl file
   uvx twine check --strict dist/*
   uv run python -m unittest discover -s tests
   ```
   CI does the same checks on each push (the `package` job in `tests.yml`). CI also installs the wheel into a clean environment, and runs the tests from the unpacked sdist.
4. **Push:** Commit the changes. Push the commit to `main`. Wait until CI passes.
5. **Test release on TestPyPI (optional):** Go to *Actions → publish → Run workflow*, and select `testpypi`. Then examine the result in a clean environment:
   ```bash
   pip install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ agentg2p
   ```
6. **Publish:** Make a GitHub release with the tag `vX.Y.Z`. The tag must be the same as the package version (`uv version --short`).
   ```bash
   gh release create vX.Y.Z --title "agentg2p vX.Y.Z" --notes-file <notes> --latest=false
   ```
   The release starts `publish.yml`. This workflow builds and checks the package, and uploads it to PyPI. If the tag is different from the package version (for example, a release with data only), the workflow builds the package but does not upload it.

   Use `--latest=false`. Then the "Latest" badge stays on the current data release.
7. **Final check:** In a new environment, run `pip install agentg2p==X.Y.Z`. Then run `agentg2p --version` and `agentg2p -l de "Guten Morgen"`.

After you upload a version to PyPI, you cannot replace it. You can only yank it. If a release has a problem, release `X.Y.(Z+1)`.

Without trusted publishing, use a PyPI API token: `uv build --clear && UV_PUBLISH_TOKEN=<token> uv publish`.

## Release new data

1. Build the data folder in the AgentG2P research project. The data folder must contain `manifest.json`, `lexicons/`, `fst/`, `byt5/` and `byt5-onnx/`.
2. Select the tag `data-YYYY.MM.DD` (the date of the build, the same as `version` in the manifest). For a second data release on the same day, add `.2` (`.3` for a third), for example `data-2026.12.02.2`. A data tag must start with `data-`. Then it cannot be the same as a code tag `vX.Y.Z`, and `publish.yml` does not upload the package for it.
3. Pack the data folder:
   `uv run python tools/make_release.py --bundle <data folder> --out <release dir> --tag data-YYYY.MM.DD`

   The tool makes one archive for each dictionary, and two archives for each ByT5 model: `byt5__<condition>.tar` (torch) and `byt5-onnx__<condition>.tar` (onnxruntime). It shows the SHA-256 of `<release dir>/manifest.json`. Record this value for step 5.
4. Upload the files to a draft release. Compare the names and sizes of the files on the release with the files in `<release dir>`. Then publish the release:
   ```bash
   gh release create data-YYYY.MM.DD --draft --latest --title "agentg2p data YYYY.MM.DD" --notes-file <notes>
   gh release upload data-YYYY.MM.DD <release dir>/*      # in batches of approximately 60 files
   gh release view data-YYYY.MM.DD --json assets          # names and sizes
   gh release edit data-YYYY.MM.DD --draft=false
   ```
5. Change the code to use the new data:
   - In `src/agentg2p/remote.py`, set `DATA_RELEASE = "data-YYYY.MM.DD"`. Set `MANIFEST_SHA256` to the value from step 3.
   - In `pyproject.toml`, change the `Data` URL.
   - Run `uv run python tools/check_data_release.py`. It downloads the manifest from GitHub and compares it with the two values. The `data` job in CI and `publish.yml` do the same check.
   - Release a new code version (refer to the procedure above).

   When the new code opens a data folder from an older release, it downloads the new manifest. Then it removes the files of the archives that changed (their SHA-256 is different), and downloads them again when it uses them. Code 0.1.1 and older does not update a data folder: it uses the manifest in the folder, and downloads from its own release. Do not delete an older data release, because older code downloads from it.

**Do not change a published data release.** Do not replace `manifest.json` or an archive on it. The code contains the SHA-256 of the manifest, so it does not accept a changed manifest. To change the data, make a new data release. You can also enable immutable releases in the settings of the repository. Then GitHub does not let a person change a published release.

Each asset must be smaller than 2 GB (the GitHub limit). Now, the largest asset is 49 MB.
