# -*- coding: utf-8 -*-
"""Download the data from the GitHub release.

The release contains ``manifest.json``, one archive for each dictionary
(``dict__<source>__<name>.tar``: its lexicon and FST), and two archives for each
ByT5 model: ``byt5__<condition>.tar`` for torch, and ``byt5-onnx__<condition>.tar``
for onnxruntime (since data-2026.12.04.2). The manifest gives the size and the
SHA-256 of each archive. agentg2p downloads an archive only when it first uses
the data in it. Then it checks the archive and unpacks it into the data folder
(default ``~/.cache/agentg2p``).

The code contains the SHA-256 of the manifest of DATA_RELEASE (MANIFEST_SHA256).
agentg2p checks the manifest against this value when it downloads the manifest,
and when it opens a data folder. It downloads archives only with this manifest.
Thus a change to the release files on GitHub cannot change the data.

A data folder from an older data release changes to DATA_RELEASE when
agentg2p opens it (refer to ``update_data``).

Environment variables:
- AGENTG2P_DATA: the data folder.
- AGENTG2P_OFFLINE=1: no downloads.
- AGENTG2P_DATA_URL: the base URL of the release files (default: the GitHub release).
  If you set it, you select the source of the data. Then agentg2p does not compare
  the manifest with MANIFEST_SHA256, but it still checks each archive against the manifest.
"""

import hashlib
import json
import os
import shutil
import ssl
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
import warnings
from pathlib import Path, PurePosixPath
from typing import Dict, Iterable, List, Optional, Union

from .byt5_onnx import MODEL_FILES as ONNX_FILES

REPO = "extreme-coder/agentg2p-lib"
DATA_RELEASE = "data-2026.12.04.2"
# The SHA-256 of manifest.json in DATA_RELEASE. The manifest gives the SHA-256 of each
# archive, so this value fixes all data of the release. Change it together with
# DATA_RELEASE (refer to RELEASING.md). tools/check_data_release.py compares it with GitHub.
MANIFEST_SHA256 = "69394b03e31d6ef4792e6af6f23f18128c5f0e6ed79c55fc0f1d8ebb5dd5f0be"
USER_AGENT = "agentg2p-downloader"
_CHECKED = set()  # data folders that update_data examined in this process


class DownloadError(RuntimeError):
    pass


def offline() -> bool:
    return os.environ.get("AGENTG2P_OFFLINE", "").strip() not in ("", "0", "false", "no")


def custom_url() -> Optional[str]:
    """Return AGENTG2P_DATA_URL, or None if it is not set."""
    return os.environ.get("AGENTG2P_DATA_URL") or None


def base_url() -> str:
    """Return the base URL of the archives: AGENTG2P_DATA_URL, or the GitHub release DATA_RELEASE.

    The manifest does not select the URL. agentg2p downloads only with the
    manifest of DATA_RELEASE (refer to ``pinned``), so its archives are in this release.
    """
    return custom_url() or f"https://github.com/{REPO}/releases/download/{DATA_RELEASE}"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def pinned(manifest_bytes: bytes) -> bool:
    """Return True if these bytes are the manifest of DATA_RELEASE (their SHA-256 is MANIFEST_SHA256)."""
    return _sha256_bytes(manifest_bytes) == MANIFEST_SHA256


def default_data_dir() -> Path:
    env = os.environ.get("AGENTG2P_DATA")
    return Path(env) if env else Path.home() / ".cache" / "agentg2p"


def _log(msg: str, quiet: bool) -> None:
    if not quiet:
        print(f"agentg2p: {msg}", file=sys.stderr, flush=True)


def _urlopen(req):
    """Open the URL with the system certificates. If they fail, use the certifi certificates.

    For example, the macOS Python from python.org has no usable system
    certificates until you run "Install Certificates.command". The certifi
    certificates operate in this case. The system certificates go first,
    because a company CA can be only in the system certificate store.
    """
    try:
        return urllib.request.urlopen(req, timeout=60)
    except urllib.error.URLError as e:
        if not isinstance(e.reason, ssl.SSLCertVerificationError):
            raise
        try:
            import certifi
        except ImportError:
            raise e from None
        context = ssl.create_default_context(cafile=certifi.where())
        return urllib.request.urlopen(req, timeout=60, context=context)


def _fetch(name: str, dest: Path, quiet: bool = False, size: Optional[int] = None) -> None:
    if offline():
        raise DownloadError(f"{name} is not downloaded and AGENTG2P_OFFLINE is set")
    url = f"{base_url().rstrip('/')}/{name}"
    what = f" ({size / 1e6:.1f} MB)" if size else ""
    _log(f"downloading {name}{what}", quiet)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    try:
        with _urlopen(req) as resp, open(tmp, "wb") as f:
            shutil.copyfileobj(resp, f, length=1 << 20)
    except OSError as e:
        tmp.unlink(missing_ok=True)
        raise DownloadError(f"could not download {url}: {e}") from e
    tmp.replace(dest)


def fetch_manifest(data_dir: Optional[Union[str, Path]] = None, quiet: bool = False) -> Path:
    """Download manifest.json into the data folder, and check it. It replaces an older manifest.

    Without AGENTG2P_DATA_URL, the SHA-256 of the manifest must be MANIFEST_SHA256.
    If the check fails, the data folder does not change.
    """
    data_dir = Path(data_dir) if data_dir else default_data_dir()
    path = data_dir / "manifest.json"
    tmp = data_dir / "manifest.json.download"
    _fetch("manifest.json", tmp, quiet)
    try:
        raw = tmp.read_bytes()
        if not custom_url() and not pinned(raw):
            raise DownloadError(
                f"manifest.json of data release {DATA_RELEASE} has the SHA-256 {_sha256_bytes(raw)}, "
                f"but this version of agentg2p expects {MANIFEST_SHA256}. The release changed after "
                "publication, so agentg2p does not use it.")
        try:
            json.loads(raw.decode("utf-8"))
        except ValueError as e:
            raise DownloadError(f"downloaded manifest.json is not valid JSON: {e}") from e
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_extract(archive: Path, data_dir: Path) -> List[str]:
    """Unpack only regular files. Raise DownloadError for other member types, absolute paths and '..'."""
    written = []
    with tarfile.open(archive) as tar:
        for member in tar.getmembers():
            p = PurePosixPath(member.name)
            if member.isdir():
                continue
            if not member.isfile() or p.is_absolute() or ".." in p.parts:
                raise DownloadError(f"{archive.name}: refusing archive member {member.name!r}")
            target = data_dir.joinpath(*p.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            src = tar.extractfile(member)
            tmp = target.with_name(target.name + ".part")
            with open(tmp, "wb") as f:
                shutil.copyfileobj(src, f)
            tmp.replace(target)
            written.append(str(p))
    return written


def fetch_asset(name: str, data_dir: Union[str, Path], manifest: dict, quiet: bool = False, *,
                pinned_manifest: bool = False) -> None:
    """Download one release archive, check its SHA-256 and unpack it.

    ``manifest`` must be the manifest of DATA_RELEASE: give ``pinned_manifest=True``
    if ``pinned`` is True for its bytes (``Catalog.pinned``). Without
    AGENTG2P_DATA_URL, agentg2p does not download with a different manifest,
    because that manifest can be old or changed.
    """
    data_dir = Path(data_dir)
    if offline():
        raise DownloadError(f"{name} is not downloaded and AGENTG2P_OFFLINE is set")
    if not (pinned_manifest or custom_url()):
        raise DownloadError(
            f"{name}: the manifest in {data_dir} is not the manifest of data release {DATA_RELEASE}, "
            "so agentg2p does not download with it. Connect to the internet and use agentg2p "
            "again: agentg2p then changes the manifest.")
    info = manifest.get("release", {}).get("assets", {}).get(name)
    if info is None:
        raise DownloadError(f"{name} is not part of this data release")
    with tempfile.TemporaryDirectory(dir=data_dir) as tmp:
        archive = Path(tmp) / name
        _fetch(name, archive, quiet, info.get("size"))
        digest = _sha256(archive)
        if digest != info["sha256"]:
            raise DownloadError(f"{name}: SHA-256 mismatch (got {digest}, expected {info['sha256']})")
        _safe_extract(archive, data_dir)


def _asset_files(manifest: dict) -> Dict[str, List[str]]:
    """Return the data-folder files that show that each archive is installed."""
    files: Dict[str, List[str]] = {}
    for d in manifest.get("dictionaries", []):
        if d.get("asset"):
            files.setdefault(d["asset"], []).extend([d["lexicon"]] + ([d["fst"]] if d.get("fst") else []))
    for m in manifest.get("models", {}).values():
        if m.get("asset"):
            files.setdefault(m["asset"], []).append(f"{m['path']}/model.safetensors")
        onnx = m.get("onnx") or {}
        if onnx.get("asset"):
            files.setdefault(onnx["asset"], []).extend(f"{onnx['path']}/{f}" for f in ONNX_FILES)
    return files


def update_data(data_dir: Union[str, Path], quiet: bool = False) -> bool:
    """Change the manifest of a data folder to the manifest of DATA_RELEASE.

    agentg2p calls this function when it opens a data folder, one time in each
    process. A data folder without a release (a local build) does not change.
    - A manifest from a different release: agentg2p downloads the manifest of
      DATA_RELEASE. Then it removes the files of each archive that changed.
    - A manifest with the tag DATA_RELEASE, but with a different SHA-256: the
      manifest changed after the download, so it cannot show which files are
      correct. agentg2p downloads the manifest again, and removes the files of
      all archives.
    agentg2p downloads the removed archives again when it uses them. If the
    download fails, agentg2p continues to use the installed files. Return True if
    the manifest changed.
    """
    data_dir = Path(data_dir)
    key = str(data_dir.resolve())
    if offline() or key in _CHECKED:
        return False
    _CHECKED.add(key)
    path = data_dir / "manifest.json"
    try:
        raw = path.read_bytes()
        old = json.loads(raw.decode("utf-8"))
    except (OSError, ValueError):
        return False
    tag = old.get("release", {}).get("tag")
    if not tag:
        return False
    # With AGENTG2P_DATA_URL, you selected the source of the data, so only the tag counts.
    changed_here = tag == DATA_RELEASE and not custom_url() and not pinned(raw)
    if tag == DATA_RELEASE and not changed_here:
        return False
    try:
        with tempfile.TemporaryDirectory(dir=data_dir) as tmp:
            new_path = fetch_manifest(tmp, quiet=True)
            new = json.loads(new_path.read_text(encoding="utf-8"))
            new_tag = new.get("release", {}).get("tag")
            if new_tag == tag and not changed_here:
                return False
            old_assets = old.get("release", {}).get("assets", {})
            new_assets = new.get("release", {}).get("assets", {})
            files = _asset_files(old)
            if changed_here:
                changed = sorted(set(old_assets) | set(new_assets))
                for name, rels in _asset_files(new).items():
                    files.setdefault(name, []).extend(rels)
            else:
                changed = [name for name, info in old_assets.items()
                           if new_assets.get(name, {}).get("sha256") != info.get("sha256")]
            root = data_dir.resolve()
            # Remove the old files first. If agentg2p stops before the manifest
            # changes, the old manifest is still correct.
            for name in changed:
                for rel in files.get(name, []):
                    target = (data_dir / rel).resolve()
                    if root in target.parents:
                        target.unlink(missing_ok=True)
            new_path.replace(path)
    except (DownloadError, OSError) as e:
        warnings.warn(f"agentg2p: could not update the data from release {tag} to "
                      f"{DATA_RELEASE}, so it continues to use the installed files of {tag}: {e}")
        return False
    if changed_here:
        warnings.warn(f"agentg2p: the manifest of data release {tag} in {data_dir} had changed. "
                      "agentg2p downloaded it again and removed the installed files. agentg2p "
                      "downloads them again when it uses them.")
    else:
        _log(f"data updated from release {tag} to {new_tag}; {len(changed)} changed archives "
             "download again when agentg2p uses them", quiet)
    return True


def download(*langs: str, dictionaries: Iterable[str] = (), all_dictionaries: bool = False,
             neural: Optional[bool] = None, data_dir: Optional[Union[str, Path]] = None,
             quiet: bool = False, runtime: str = "auto") -> Path:
    """Download data before you use it. Without this call, agentg2p downloads data when it first uses it.

    ``langs``: languages (code or name). agentg2p downloads the default dictionary of each language.
    ``dictionaries``: dictionary IDs.
    ``all_dictionaries``: all dictionaries (approximately 1.5 GB).
    ``neural``: also download the ByT5 models that these dictionaries use. The
    default is True only if a ByT5 runtime is installed.
    ``runtime``: the ByT5 files to download. "auto": the files of the runtime
    that ``G2P`` uses (refer to ``g2p.resolve_runtime``), or the torch files if no
    runtime is installed. "torch" or "onnx": the files of this runtime. The
    runtime does not have to be installed.
    Return the data folder.
    """
    from .assets import Catalog
    from .g2p import resolve_runtime
    data_dir = Path(data_dir) if data_dir else default_data_dir()
    if not (data_dir / "manifest.json").is_file():
        fetch_manifest(data_dir, quiet)
    else:
        update_data(data_dir, quiet)
    catalog = Catalog(data_dir)
    if all_dictionaries:
        chosen = list(catalog.dictionaries)
    else:
        chosen = [catalog.resolve(lang) for lang in langs] + [catalog.resolve(dictionary=d) for d in dictionaries]
    if runtime in ("torch", "onnx"):
        kind: Optional[str] = runtime  # the files only: the runtime does not have to be installed
    elif runtime == "auto":
        kind = resolve_runtime("auto")
    else:
        resolve_runtime(runtime)  # raises ValueError
    if neural is None:
        neural = kind is not None
    kind = kind or "torch"
    models = set()
    for d in chosen:
        if not catalog.installed(d):
            fetch_asset(d.asset, data_dir, catalog.manifest, quiet, pinned_manifest=catalog.pinned)
        backend = d.backend_for(kind)
        if neural and backend in catalog.models:
            models.add(backend)
    for name in sorted(models if not all_dictionaries else (catalog.models if neural else ())):
        if not catalog.model_installed(name, kind):
            entry = catalog.models[name].get("onnx") if kind == "onnx" else catalog.models[name]
            if not entry or not entry.get("asset"):
                raise DownloadError(f"ByT5 model {name}: this data release has no files for the {kind} runtime")
            fetch_asset(entry["asset"], data_dir, catalog.manifest, quiet, pinned_manifest=catalog.pinned)
    _log(f"data ready in {data_dir}", quiet)
    return data_dir
