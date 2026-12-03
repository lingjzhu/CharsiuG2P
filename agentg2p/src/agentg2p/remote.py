# -*- coding: utf-8 -*-
"""Download the data from the GitHub release.

The release contains ``manifest.json``, one archive for each dictionary
(``dict__<source>__<name>.tar``: its lexicon and FST) and one archive for each
ByT5 model (``byt5__<condition>.tar``). The manifest gives the size and the
SHA-256 of each archive. agentg2p downloads an archive only when it first uses
the data in it. Then it checks the archive and unpacks it into the data folder
(default ``~/.cache/agentg2p``).

A data folder from an older data release changes to DATA_RELEASE when
agentg2p opens it (refer to ``update_data``).

Environment variables:
- AGENTG2P_DATA: the data folder.
- AGENTG2P_OFFLINE=1: no downloads.
- AGENTG2P_DATA_URL: the base URL of the release files (default: the GitHub release).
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

REPO = "extreme-coder/agentg2p-lib"
DATA_RELEASE = "data-2026.12.02.2"
USER_AGENT = "agentg2p-downloader"
_CHECKED = set()  # data folders that update_data examined in this process


class DownloadError(RuntimeError):
    pass


def offline() -> bool:
    return os.environ.get("AGENTG2P_OFFLINE", "").strip() not in ("", "0", "false", "no")


def base_url() -> str:
    return os.environ.get("AGENTG2P_DATA_URL") or \
        f"https://github.com/{REPO}/releases/download/{DATA_RELEASE}"


def release_url(manifest: dict) -> str:
    """Return the base URL of the release that ``manifest`` comes from.

    Thus the archives always agree with the SHA-256 values of the manifest,
    also in a data folder from an older data release.
    """
    tag = manifest.get("release", {}).get("tag")
    if os.environ.get("AGENTG2P_DATA_URL") or not tag:
        return base_url()
    return f"https://github.com/{manifest['release'].get('repo', REPO)}/releases/download/{tag}"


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


def _fetch(name: str, dest: Path, quiet: bool = False, size: Optional[int] = None,
           base: Optional[str] = None) -> None:
    if offline():
        raise DownloadError(f"{name} is not downloaded and AGENTG2P_OFFLINE is set")
    url = f"{(base or base_url()).rstrip('/')}/{name}"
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
    """Download manifest.json into the data folder. It replaces an older manifest."""
    data_dir = Path(data_dir) if data_dir else default_data_dir()
    path = data_dir / "manifest.json"
    _fetch("manifest.json", path, quiet)
    try:
        json.loads(path.read_text(encoding="utf-8"))
    except ValueError as e:
        path.unlink()
        raise DownloadError(f"downloaded manifest.json is not valid JSON: {e}") from e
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


def fetch_asset(name: str, data_dir: Union[str, Path], manifest: dict, quiet: bool = False) -> None:
    """Download one release archive, check its SHA-256 and unpack it."""
    data_dir = Path(data_dir)
    info = manifest.get("release", {}).get("assets", {}).get(name)
    if info is None:
        raise DownloadError(f"{name} is not part of this data release")
    with tempfile.TemporaryDirectory(dir=data_dir) as tmp:
        archive = Path(tmp) / name
        _fetch(name, archive, quiet, info.get("size"), release_url(manifest))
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
    return files


def update_data(data_dir: Union[str, Path], quiet: bool = False) -> bool:
    """Change a data folder from an older data release to DATA_RELEASE.

    agentg2p calls this function when it opens a data folder. If the manifest
    comes from a different release, agentg2p downloads the new manifest. Then
    it removes the files of each archive that changed. agentg2p downloads these
    archives again when it uses them. A data folder without a release (a local
    build) does not change. If the download fails, agentg2p continues to use
    the old release. Return True if the manifest changed.
    """
    data_dir = Path(data_dir)
    key = str(data_dir.resolve())
    if offline() or key in _CHECKED:
        return False
    _CHECKED.add(key)
    path = data_dir / "manifest.json"
    try:
        old = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    tag = old.get("release", {}).get("tag")
    if not tag or tag == DATA_RELEASE:
        return False
    try:
        with tempfile.TemporaryDirectory(dir=data_dir) as tmp:
            new_path = fetch_manifest(tmp, quiet=True)
            new = json.loads(new_path.read_text(encoding="utf-8"))
            new_tag = new.get("release", {}).get("tag")
            if new_tag == tag:
                return False
            new_assets = new.get("release", {}).get("assets", {})
            changed = [name for name, info in old.get("release", {}).get("assets", {}).items()
                       if new_assets.get(name, {}).get("sha256") != info.get("sha256")]
            files = _asset_files(old)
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
                      f"{DATA_RELEASE}, so it continues to use {tag}: {e}")
        return False
    _log(f"data updated from release {tag} to {new_tag}; {len(changed)} changed archives "
         "download again when agentg2p uses them", quiet)
    return True


def download(*langs: str, dictionaries: Iterable[str] = (), all_dictionaries: bool = False,
             neural: Optional[bool] = None, data_dir: Optional[Union[str, Path]] = None,
             quiet: bool = False) -> Path:
    """Download data before you use it. Without this call, agentg2p downloads data when it first uses it.

    ``langs``: languages (code or name). agentg2p downloads the default dictionary of each language.
    ``dictionaries``: dictionary IDs.
    ``all_dictionaries``: all dictionaries (approximately 1.5 GB).
    ``neural``: also download the ByT5 models that these dictionaries use. The
    default is True only if torch and transformers are installed.
    Return the data folder.
    """
    from . import byt5
    from .assets import Catalog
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
    if neural is None:
        neural = byt5.available()
    models = set()
    for d in chosen:
        if not catalog.installed(d):
            fetch_asset(d.asset, data_dir, catalog.manifest, quiet)
        if neural and d.backend in catalog.models:
            models.add(d.backend)
    for name in sorted(models if not all_dictionaries else (catalog.models if neural else ())):
        if not catalog.model_installed(name):
            fetch_asset(catalog.models[name]["asset"], data_dir, catalog.manifest, quiet)
    _log(f"data ready in {data_dir}", quiet)
    return data_dir
