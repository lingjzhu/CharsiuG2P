# Release procedure for agentg2p

The code and the data have separate releases:

- **Code:** PyPI has the code as the `agentg2p` package. The version is `__version__` in `src/agentg2p/__init__.py`.
- **Data:** A GitHub release contains the dictionaries and models. The current data release is [`v0.1.0`](https://github.com/extreme-coder/agentg2p-lib/releases/tag/v0.1.0). The code downloads from the release in `DATA_RELEASE` in `src/agentg2p/remote.py`.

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

1. **Version and notes:** Increase `__version__` in `src/agentg2p/__init__.py`. In `CHANGELOG.md`, move the "not released" notes to the new version, with the date of the release.
2. **First PyPI release only:** In `README.md`, change the install commands to these commands:
   ```bash
   pip install agentg2p
   pip install "agentg2p[neural]"     # with the ByT5 models (torch and transformers)
   ```
   Keep `pip install git+https://github.com/extreme-coder/agentg2p-lib` as the command for the latest code from GitHub.
3. **Local checks:** Run these commands:
   ```bash
   python -m pip install build twine
   python -m build                      # dist/agentg2p-X.Y.Z.tar.gz and the .whl file
   python -m twine check --strict dist/*
   python -m unittest discover -s tests
   ```
   CI does the same checks on each push (the `package` job in `tests.yml`). CI also installs the wheel into a clean environment, and runs the tests from the unpacked sdist.
4. **Push:** Commit the changes. Push the commit to `main`. Wait until CI passes.
5. **Test release on TestPyPI (optional):** Go to *Actions → publish → Run workflow*, and select `testpypi`. Then examine the result in a clean environment:
   ```bash
   pip install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ agentg2p
   ```
6. **Publish:** Make a GitHub release with the tag `vX.Y.Z`. The tag must be the same as `__version__`.
   ```bash
   gh release create vX.Y.Z --title "agentg2p vX.Y.Z" --notes-file <notes> --latest=false
   ```
   The release starts `publish.yml`. This workflow builds and checks the package, and uploads it to PyPI. If the tag is different from the package version (for example, a release with data only), the workflow builds the package but does not upload it.

   Use `--latest=false` while `v0.1.0` contains the data. Then the "Latest" badge stays on the release with the data files.
7. **Final check:** In a new environment, run `pip install agentg2p==X.Y.Z`. Then run `agentg2p --version` and `agentg2p -l de "Guten Morgen"`.

After you upload a version to PyPI, you cannot replace it. You can only yank it. If a release has a problem, release `X.Y.(Z+1)`.

Without trusted publishing, use a PyPI API token: `python -m build && python -m twine upload dist/*`.

## Release new data

1. Build the data folder in the AgentG2P research project. The data folder must contain `manifest.json`, `lexicons/`, `fst/` and `byt5/`.
2. Pack the data folder:
   `python tools/make_release.py --bundle <data folder> --out <release dir> --tag vA.B.C`
3. Upload the files to a draft release. When all files are on the release, publish it:
   ```bash
   gh release create vA.B.C --draft --title "agentg2p data vA.B.C" --notes-file <notes>
   gh release upload vA.B.C <release dir>/*      # in batches of approximately 60 files
   gh release edit vA.B.C --draft=false
   ```
4. Change the code to use the new data:
   - In `src/agentg2p/remote.py`, set `DATA_RELEASE = "vA.B.C"`.
   - In `pyproject.toml`, change the `Data` URL.
   - Release a new code version (refer to the procedure above).

   Older code versions continue to use their own data release.

Each asset must be smaller than 2 GB (the GitHub limit). Now, the largest asset is 49 MB.
