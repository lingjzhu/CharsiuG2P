# -*- coding: utf-8 -*-
"""Downloading data from a release: a toy bundle packed by tools/make_release.py, served via file://."""

import contextlib
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from agentg2p import G2P, DataNotFound, g2p as g2p_mod, remote  # noqa: E402
from agentg2p.assets import _catalog  # noqa: E402
from agentg2p.lexicon import write_lexicon  # noqa: E402
from test_g2p import make_bundle  # noqa: E402


class RemoteTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.bundle, self.release, self.data = root / "bundle", root / "release", root / "data"
        self.bundle.mkdir()
        make_bundle(self.bundle)
        # make_release needs a ByT5 folder for every model in the manifest, and the
        # ONNX files for a model with an "onnx" entry (placeholders: these tests do not run them).
        model_dir = self.bundle / "byt5" / "missing"
        model_dir.mkdir(parents=True)
        (model_dir / "config.json").write_text("{}")
        onnx_dir = self.bundle / "byt5-onnx" / "missing"
        onnx_dir.mkdir(parents=True)
        for name in ("encoder.onnx", "decoder.onnx"):
            (onnx_dir / name).write_bytes(name.encode())
        manifest = json.loads((self.bundle / "manifest.json").read_text())
        manifest["models"]["byt5-pooled"]["condition"] = "pooled"
        manifest["models"]["byt5-pooled"]["onnx"] = {"path": "byt5-onnx/missing"}
        for d in manifest["dictionaries"]:  # resolution-only entries get a placeholder lexicon
            if not (self.bundle / d["lexicon"]).exists():
                write_lexicon({"x": [["x"]]}, self.bundle / d["lexicon"])
        (self.bundle / "manifest.json").write_text(json.dumps(manifest))
        self.make_release(self.release, "test")
        self.env = {k: os.environ.get(k) for k in ("AGENTG2P_DATA_URL", "AGENTG2P_OFFLINE", "AGENTG2P_DATA")}
        os.environ["AGENTG2P_DATA_URL"] = self.release.as_uri()
        os.environ.pop("AGENTG2P_OFFLINE", None)
        os.environ["AGENTG2P_DATA"] = str(self.data)
        _catalog.cache_clear()

    def make_release(self, out: Path, tag: str) -> None:
        subprocess.run([sys.executable, str(ROOT / "tools" / "make_release.py"), "--bundle", str(self.bundle),
                        "--out", str(out), "--tag", tag], check=True, capture_output=True)

    def use_release(self, out: Path, tag: str):
        """Serve the release in ``out`` as the code's DATA_RELEASE ``tag``, as in a new process of a new code version."""
        os.environ["AGENTG2P_DATA_URL"] = out.as_uri()
        remote._CHECKED.clear()
        for cache in (_catalog, g2p_mod._load_lexicon, g2p_mod._load_fst):
            cache.cache_clear()
        return mock.patch.object(remote, "DATA_RELEASE", tag)

    @contextlib.contextmanager
    def official(self, out: Path, tag: str, pin: str = None):
        """Serve the release in ``out`` as the GitHub release DATA_RELEASE ``tag``, with no
        AGENTG2P_DATA_URL. MANIFEST_SHA256 is ``pin`` (default: the SHA-256 of its manifest)."""
        pin = pin or hashlib.sha256((out / "manifest.json").read_bytes()).hexdigest()
        os.environ.pop("AGENTG2P_DATA_URL", None)
        remote._CHECKED.clear()
        for cache in (_catalog, g2p_mod._load_lexicon, g2p_mod._load_fst):
            cache.cache_clear()
        with mock.patch.object(remote, "DATA_RELEASE", tag), mock.patch.object(remote, "MANIFEST_SHA256", pin), \
                mock.patch.object(remote, "base_url", lambda: out.as_uri()):
            yield

    def tearDown(self):
        for k, v in self.env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        _catalog.cache_clear()
        self.tmp.cleanup()

    def test_first_use_downloads_what_is_needed(self):
        self.assertFalse(self.data.exists())
        g = G2P("abc", data_dir=self.data)
        self.assertEqual(g.transcribe("cab ab"), "kab xz")
        self.assertTrue((self.data / "manifest.json").is_file())
        self.assertTrue((self.data / "lexicons" / "toy" / "abc.tsv.gz").is_file())
        self.assertTrue((self.data / "fst" / "toy" / "abc.npz").is_file())
        self.assertFalse((self.data / "lexicons" / "toy" / "deu.tsv.gz").exists())  # not needed yet
        self.assertFalse((self.data / "byt5").exists())  # the FST handled every word

    def test_download_ahead_of_time(self):
        remote.download("de", dictionaries=["toy/abc"], data_dir=self.data, neural=False, quiet=True)
        self.assertTrue((self.data / "lexicons" / "toy" / "deu.tsv.gz").is_file())
        self.assertTrue((self.data / "lexicons" / "toy" / "abc.tsv.gz").is_file())
        os.environ["AGENTG2P_OFFLINE"] = "1"  # everything needed is local now
        self.assertEqual(G2P("abc", data_dir=self.data).word("ab"), ["x", "z"])

    def test_download_the_onnx_files(self):
        manifest = json.loads((self.release / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["models"]["byt5-pooled"]["onnx"]["asset"], "byt5-onnx__pooled.tar")
        self.assertIn("byt5-onnx__pooled.tar", manifest["release"]["assets"])
        remote.download("de", data_dir=self.data, neural=True, runtime="onnx", quiet=True)
        for name in ("encoder.onnx", "decoder.onnx"):
            self.assertEqual((self.data / "byt5-onnx" / "missing" / name).read_bytes(), name.encode())
        self.assertFalse((self.data / "byt5").exists())  # not the torch files

    def test_new_data_release_replaces_a_changed_onnx_model(self):
        root = Path(self.tmp.name)
        self.make_release(root / "r1", "r1")
        with self.use_release(root / "r1", "r1"):
            remote.download("de", data_dir=self.data, neural=True, runtime="onnx", quiet=True)
        encoder = self.data / "byt5-onnx" / "missing" / "encoder.onnx"
        self.assertTrue(encoder.is_file())
        (self.bundle / "byt5-onnx" / "missing" / "decoder.onnx").write_bytes(b"new")
        self.make_release(root / "r2", "r2")
        with self.use_release(root / "r2", "r2"):
            self.assertEqual(G2P("de", data_dir=self.data).info.id, "toy/deu")  # opens the folder: update
        self.assertFalse(encoder.exists())  # the archive changed: removed, downloaded again on use
        self.assertTrue((self.data / "lexicons" / "toy" / "deu.tsv.gz").is_file())  # unchanged archive

    def test_new_data_release_replaces_changed_archives(self):
        root = Path(self.tmp.name)
        self.make_release(root / "r1", "r1")
        with self.use_release(root / "r1", "r1"):
            remote.download("de", dictionaries=["toy/abc"], data_dir=self.data, neural=False, quiet=True)
            self.assertEqual(G2P("abc", data_dir=self.data).word("cab"), ["k", "a", "b"])
        deu = self.data / "lexicons" / "toy" / "deu.tsv.gz"
        deu_stat = deu.stat()

        # Release r2 changes the abc lexicon only.
        write_lexicon({"cab": [["c", "a", "b"]]}, self.bundle / "lexicons" / "toy" / "abc.tsv.gz")
        self.make_release(root / "r2", "r2")
        with self.use_release(root / "r2", "r2"), warnings.catch_warnings():
            warnings.simplefilter("error")
            self.assertEqual(G2P("abc", data_dir=self.data).word("cab"), ["c", "a", "b"])
            self.assertEqual(G2P("de", data_dir=self.data).info.id, "toy/deu")
        manifest = json.loads((self.data / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["release"]["tag"], "r2")
        self.assertEqual(deu.stat().st_mtime_ns, deu_stat.st_mtime_ns)  # unchanged: not downloaded again

        # If the new release cannot be downloaded, agentg2p keeps the data that it has.
        with self.use_release(root / "missing", "r3"), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.assertEqual(G2P("abc", data_dir=self.data).word("cab"), ["c", "a", "b"])
        self.assertTrue(any("continues to use the installed files of r2" in str(w.message) for w in caught))
        manifest = json.loads((self.data / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["release"]["tag"], "r2")

    def test_pinned_manifest_downloads(self):
        with self.official(self.release, "test"):
            self.assertEqual(G2P("abc", data_dir=self.data).word("cab"), ["k", "a", "b"])
        self.assertEqual((self.data / "manifest.json").read_bytes(), (self.release / "manifest.json").read_bytes())

    def test_changed_manifest_on_github_is_refused(self):
        good = hashlib.sha256((self.release / "manifest.json").read_bytes()).hexdigest()
        manifest = json.loads((self.release / "manifest.json").read_text(encoding="utf-8"))
        manifest["release"]["assets"]["dict__toy__abc.tar"]["sha256"] = "0" * 64  # a changed archive
        (self.release / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        with self.official(self.release, "test", pin=good), self.assertRaises(DataNotFound) as cm:
            G2P("abc", data_dir=self.data)
        self.assertIn("expects " + good, str(cm.exception))
        self.assertFalse((self.data / "manifest.json").exists())
        self.assertFalse((self.data / "lexicons").exists())

    def test_changed_manifest_in_the_folder_is_replaced(self):
        with self.official(self.release, "test"):
            G2P("abc", data_dir=self.data).word("cab")
        # A changed lexicon, with a manifest changed to agree with it.
        lexicon = self.data / "lexicons" / "toy" / "abc.tsv.gz"
        write_lexicon({"cab": [["e", "v", "i", "l"]]}, lexicon)
        manifest = json.loads((self.data / "manifest.json").read_text(encoding="utf-8"))
        manifest["release"]["assets"]["dict__toy__abc.tar"]["sha256"] = "1" * 64
        (self.data / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        with self.official(self.release, "test"), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.assertEqual(G2P("abc", data_dir=self.data).word("cab"), ["k", "a", "b"])
        self.assertTrue(any("had changed" in str(w.message) for w in caught))
        self.assertEqual((self.data / "manifest.json").read_bytes(), (self.release / "manifest.json").read_bytes())

    def test_no_downloads_with_a_manifest_that_is_not_pinned(self):
        root = Path(self.tmp.name)
        self.make_release(root / "r1", "r1")
        with self.official(root / "r1", "r1"):
            G2P("abc", data_dir=self.data).word("cab")
        # The code changes to release r2, but r2 cannot be downloaded: the r1 files stay usable,
        # and agentg2p does not download with the r1 manifest.
        with self.official(root / "missing", "r2", pin="2" * 64), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.assertEqual(G2P("abc", data_dir=self.data).word("cab"), ["k", "a", "b"])
            with self.assertRaises(DataNotFound) as cm:
                G2P("de", data_dir=self.data)
        self.assertTrue(any("installed files of r1" in str(w.message) for w in caught))
        self.assertIn("not the manifest of data release r2", str(cm.exception))

    def test_the_manifest_does_not_select_the_url(self):
        # The manifest names a different repository and tag; the archives still come from DATA_RELEASE.
        manifest = json.loads((self.release / "manifest.json").read_text(encoding="utf-8"))
        manifest["release"].update(repo="someone/else", tag="test")
        (self.release / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        with self.official(self.release, "test"):
            self.assertEqual(G2P("abc", data_dir=self.data).word("cab"), ["k", "a", "b"])
        self.assertFalse(hasattr(remote, "release_url"))
        os.environ.pop("AGENTG2P_DATA_URL", None)
        self.assertEqual(remote.base_url(),
                         f"https://github.com/{remote.REPO}/releases/download/{remote.DATA_RELEASE}")

    def test_checksum_mismatch_is_refused(self):
        path = self.release / "dict__toy__abc.tar"
        path.write_bytes(path.read_bytes() + b"tampered")
        with self.assertRaises(Exception) as ctx:
            G2P("abc", data_dir=self.data)
        self.assertIn("SHA-256", str(ctx.exception))
        self.assertFalse((self.data / "lexicons" / "toy" / "abc.tsv.gz").exists())

    def test_offline(self):
        os.environ["AGENTG2P_OFFLINE"] = "1"
        with self.assertRaises(Exception) as ctx:
            G2P("abc", data_dir=self.data)
        self.assertIn("AGENTG2P_OFFLINE", str(ctx.exception))

    def test_unsafe_archive_member_is_refused(self):
        evil = Path(self.tmp.name) / "evil.tar"
        with tarfile.open(evil, "w") as tar:
            info = tarfile.TarInfo("../outside.txt")
            info.size = 1
            tar.addfile(info, io.BytesIO(b"x"))
        self.data.mkdir()
        with self.assertRaises(remote.DownloadError):
            remote._safe_extract(evil, self.data)
        self.assertFalse((Path(self.tmp.name) / "outside.txt").exists())


if __name__ == "__main__":
    unittest.main()
