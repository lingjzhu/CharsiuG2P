# -*- coding: utf-8 -*-
"""The desktop window's server (agentg2p ui): API results on the toy bundle, request checks, CLI."""

import contextlib
import io
import json
import os
import re
import stat
import sys
import tempfile
import types
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("AGENTG2P_OFFLINE", "1")  # tests never download
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from agentg2p import G2P, cli  # noqa: E402
from agentg2p.ui import server as ui_server  # noqa: E402
from agentg2p.ui import start_server  # noqa: E402
from test_g2p import make_bundle  # noqa: E402

BUNDLE = Path(os.environ.get("AGENTG2P_TEST_BUNDLE", ROOT / "no-bundle"))


class ToyBundle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        make_bundle(cls.root)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()


class ApiTest(ToyBundle):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.api = ui_server.Api(cls.root)

    def test_languages_and_dictionaries(self):
        langs = {l["tag"]: l for l in self.api.languages()}
        self.assertEqual(langs["deu"]["name"], "German")
        self.assertEqual(langs["deu"]["alias"], "de")
        self.assertEqual(langs["eng-uk"]["name"], "English (UK)")
        dicts = self.api.dictionaries("deu")
        self.assertEqual([d["id"] for d in dicts], ["toy/deu", "toy/deu_small", "toy/deu_ch"])
        self.assertEqual(langs["deu"]["count"], 3)  # with the variety deu-ch
        self.assertEqual(self.api.compare("de", "")["language"], "German")
        self.assertTrue(dicts[0]["default"])
        self.assertEqual(sum(d["default"] for d in dicts), 1)

    def test_info_and_dictionaries_follow_the_runtime(self):
        from agentg2p import byt5, byt5_onnx
        for torch, onnx, runtime in ((True, True, "torch"), (False, True, "onnx"), (False, False, None)):
            with mock.patch.object(byt5, "available", return_value=torch), \
                    mock.patch.object(byt5_onnx, "available", return_value=onnx):
                api = ui_server.Api(self.root)
                info = api.info()
                self.assertEqual((info["byt5"], info["runtime"]), (runtime is not None, runtime))
                deu = api.dictionaries("deu")[0]
            self.assertEqual((deu["model"], deu["per"]), ("ByT5", 0.2))  # no ONNX scores in the toy manifest

    def test_transcribe_marks_sources_and_flags(self):
        rows = self.api.transcribe("toy/abc", "cab abd zzz 9")["rows"]
        got = [(r["kind"], r["text"], r["phones"], r["source"]) for r in rows]
        self.assertEqual(got, [("word", "cab", ["k", "a", "b"], "lexicon"), ("word", "abd", ["x", "z"], "fst"),
                               ("word", "zzz", None, None), ("number", "9", None, None)])
        self.assertIsNone(rows[0]["flag"])
        self.assertEqual(rows[0]["variants"], [["k", "a", "b"], ["k", "æ", "b"]])
        self.assertEqual(rows[1]["flag"], "d dropped: the FST does not know this letter")
        self.assertTrue(rows[2]["flag"].startswith("No transcription"))
        self.assertEqual(rows[3]["flag"], "Numbers are not read out")

    def test_flags_words_in_a_different_script(self):
        rows = self.api.transcribe("toy/abcd", "Привет ab")["rows"]
        self.assertEqual([(r["text"], r["phones"], r["source"]) for r in rows],
                         [("Привет", None, None), ("ab", ["x", "z"], "fst")])
        self.assertEqual(rows[0]["flag"], "No transcription: П р и в е т never appear in this dictionary")
        row = self.api.words("toy/abc", ["zzz"])["rows"][0]
        self.assertEqual(row["flag"], "No transcription: z never appears in this dictionary")

    def test_flags_letters_that_the_fst_drops(self):
        # toy/abcd has "A" and "d" in its words, but its FST knows only a, b and c.
        rows = self.api.words("toy/abcd", ["Ab", "abd", "dAd"])["rows"]
        self.assertEqual([(r["phones"], r["flag"]) for r in rows[:2]],
                         [(["x", "z"], None), (["x", "z"], "d dropped: the FST does not know this letter")])
        self.assertEqual(rows[2]["flag"], "d dropped: the FST does not know this letter")  # "A" becomes "a"
        rows = self.api.transcribe("toy/abcd", "abdé")["rows"]
        self.assertEqual(rows[0]["flag"], "d é dropped: the FST does not know these letters")

    def test_output_is_the_library_output(self):
        text = "cab ab, ba ba!"
        g2p = G2P(dictionary="toy/abc", data_dir=self.root)
        expected = [(t.text, t.phones, t.source) for t in g2p.tokens(text) if t.is_word]
        got = [(r["text"], r["phones"], r["source"]) for r in self.api.transcribe("toy/abc", text)["rows"]]
        self.assertEqual(got, expected)
        words = ["cab", "b", "zzz", "AB"]
        rows = self.api.words("toy/abc", words)["rows"]
        self.assertEqual([r["text"] for r in rows], words)
        self.assertEqual([r["phones"] for r in rows], g2p.batch(words))

    def test_compare(self):
        res = self.api.compare("abc", "ab")
        self.assertEqual(len(res["rows"]), 1)
        self.assertEqual(res["rows"][0]["variants"], [["x", "z"]])
        self.assertEqual(res["rows"][0]["source"], "fst")

    def test_user_errors(self):
        with self.assertRaises(ui_server.UserError):
            self.api.download("nope/nothing")
        with self.assertRaises(ui_server.UserError) as cm:
            self.api.download("toy/eng_uk")  # files missing, nothing to download
        self.assertIn("eng_uk is not available to download", str(cm.exception))
        with self.assertRaises(ui_server.UserError):
            self.api.transcribe("toy/abc", "x" * (ui_server.MAX_TEXT + 1))

    def test_prefs_and_save(self):
        old = ui_server.PREFS_PATH
        with tempfile.TemporaryDirectory() as tmp:
            ui_server.PREFS_PATH = Path(tmp) / "ui.json"
            try:
                self.assertEqual(self.api.prefs(), {})
                self.api.save_prefs({"lang": "deu", "recent": ["deu"]})
                self.assertEqual(self.api.prefs()["lang"], "deu")
            finally:
                ui_server.PREFS_PATH = old
        self.assertEqual(self.api.save("x.tsv", "a\tb\n"), {"download": True})


class ServerTest(ToyBundle):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.server = start_server(0, cls.root)
        cls.base = cls.server.url

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        super().tearDownClass()

    def request(self, path, data=None, headers=None):
        req = urllib.request.Request(self.base + path.lstrip("/"), data=data, headers=headers or {})
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            with e:
                return e.code, e.read()

    def call(self, name, args, token=None):
        return self.request(f"api/{name}", json.dumps(args).encode(),
                            {"Content-Type": "application/json",
                             "X-Agentg2p-Token": self.server.token if token is None else token})

    def test_index_does_not_carry_the_token(self):
        status, body = self.request("/")
        self.assertEqual(status, 200)
        self.assertNotIn(self.server.token.encode(), body)
        self.assertNotIn(b"agentg2p-token", body)
        self.assertEqual(self.server.token_url, f"{self.server.url}#k={self.server.token}")

    def test_a_local_program_cannot_use_the_api(self):
        # The report of 2026-12-03: a program read the token from GET / and then wrote the preferences.
        old = ui_server.PREFS_PATH
        with tempfile.TemporaryDirectory() as tmp:
            ui_server.PREFS_PATH = Path(tmp) / "ui.json"
            try:
                page = self.request("/")[1].decode("utf-8")
                # Every string in the page that has the form of a token (token_urlsafe(24): 32 characters).
                guesses = set(re.findall(r"[A-Za-z0-9_-]{32}", page)) | {"", "{{TOKEN}}"}
                for guess in guesses:
                    self.assertEqual(self.call("save_prefs", {"prefs": {"pwned": True}}, token=guess)[0], 403)
                self.assertFalse(ui_server.PREFS_PATH.exists())
            finally:
                ui_server.PREFS_PATH = old

    def test_api_needs_the_token(self):
        self.assertEqual(self.call("info", {}, token="wrong")[0], 403)
        status, body = self.call("transcribe", {"dictionary": "toy/abc", "text": "cab"})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["result"]["rows"][0]["phones"], ["k", "a", "b"])

    def test_unknown_calls_and_bad_requests(self):
        self.assertEqual(self.call("__init__", {})[0], 404)
        self.assertEqual(self.call("transcribe", {"nonsense": 1})[0], 400)
        status, body = self.call("download", {"dictionary": "nope/nothing"})
        self.assertEqual(status, 400)
        self.assertIn("nope/nothing", json.loads(body)["error"])

    def test_static_files_stay_inside(self):
        self.assertEqual(self.request("/app.js")[0], 200)
        self.assertEqual(self.request("/fonts/charis-sil-ipa.woff2")[0], 200)
        self.assertEqual(self.request("/../server.py")[0], 404)
        self.assertEqual(self.request("/%2e%2e/server.py")[0], 404)


class LauncherTest(unittest.TestCase):
    """agentg2p ui: the token goes only to the window, and the window needs no pywebview."""

    def fake_server(self):
        return types.SimpleNamespace(token_url="http://127.0.0.1:1/#k=SECRET", api=types.SimpleNamespace(window=None),
                                     shutdown=lambda: None)

    def test_redirect_file_is_private(self):
        import agentg2p.ui as ui
        page = ui._redirect_file("http://127.0.0.1:1/#k=SECRET&<x>")
        try:
            text = page.read_text(encoding="utf-8")
            self.assertIn('url=http://127.0.0.1:1/#k=SECRET&amp;&lt;x&gt;"', text)
            if os.name == "posix":
                self.assertEqual(stat.S_IMODE(page.stat().st_mode), 0o600)
                self.assertEqual(stat.S_IMODE(page.parent.stat().st_mode), 0o700)
        finally:
            page.unlink()
            page.parent.rmdir()

    def test_browser_gets_no_token_in_its_arguments(self):
        import agentg2p.ui as ui
        for platform, direct in (("linux", False), ("win32", False), ("darwin", True)):
            with mock.patch.object(ui.sys, "platform", platform), mock.patch.object(ui.webbrowser, "open") as op:
                page = ui._open_browser("http://127.0.0.1:1/#k=SECRET")
            opened = op.call_args[0][0]
            if direct:
                self.assertIsNone(page)
                self.assertEqual(opened, "http://127.0.0.1:1/#k=SECRET")
            else:
                self.assertNotIn("SECRET", opened)
                self.assertEqual(opened, page.as_uri())
                page.unlink()
                page.parent.rmdir()

    def test_window_gets_the_token_url(self):
        import agentg2p.ui as ui
        opened = []
        webview = types.SimpleNamespace(create_window=lambda title, url, **kw: opened.append(url) or "window",
                                        start=lambda: None)
        server = self.fake_server()
        with mock.patch.dict(sys.modules, {"webview": webview}), mock.patch.object(ui, "start_server", lambda *a: server):
            self.assertEqual(ui.main([]), 0)
        self.assertEqual(opened, [server.token_url])

    def test_without_pywebview_the_browser_opens(self):
        import agentg2p.ui as ui
        calls, err = [], io.StringIO()
        with mock.patch.dict(sys.modules, {"webview": None}), \
                mock.patch.object(ui, "start_server", lambda *a: self.fake_server()), \
                mock.patch.object(ui, "_browser", lambda server, open_it: calls.append(open_it) or 0), \
                contextlib.redirect_stderr(err):
            self.assertEqual(ui.main([]), 0)
        self.assertEqual(calls, [True])
        self.assertIn("pip install 'agentg2p[ui]'", err.getvalue())


class CliTest(unittest.TestCase):
    def test_ui_subcommand_is_routed(self):
        import agentg2p.ui as ui
        called = []
        old = ui.main
        ui.main = lambda argv: called.append(argv) or 0
        try:
            self.assertEqual(cli.main(["ui", "--browser"]), 0)
        finally:
            ui.main = old
        self.assertEqual(called, [["--browser"]])


@unittest.skipUnless((BUNDLE / "manifest.json").exists(), "set AGENTG2P_TEST_BUNDLE to a full data folder")
class RealBundleTest(unittest.TestCase):
    def test_dropped_letters_are_flagged(self):
        api = ui_server.Api(BUNDLE)
        rows = {r["text"]: r for r in api.transcribe("mfa/german_mfa", "Der Zug nach Łódź")["rows"]}
        self.assertEqual(rows["Zug"]["source"], "lexicon")
        self.assertIn("Ł ó ź dropped", rows["Łódź"]["flag"])
        names = {l["tag"]: l["name"] for l in api.languages()}
        self.assertEqual(names["acw"], "Hijazi Arabic")
        self.assertFalse([t for t, n in names.items() if n == t], "every language has an English name")

    def test_letters_of_the_fst_decide(self):
        # These dictionaries have letters that their FST does not know (entries that did not align).
        api = ui_server.Api(BUNDLE)
        row = api.words("wiktionary/ita_latn_broad", ["Xilofonix"], backend="fst")["rows"][0]
        self.assertEqual((row["phones"][:3], row["flag"]), (["k", "s", "i"], None))  # "X" becomes "x"
        row = api.words("wiktionary/och_hani_zhengzhang_broad", ["不啻"], backend="fst", use_lexicon=False)["rows"][0]
        self.assertEqual((row["source"], row["flag"]), ("fst", "啻 dropped: the FST does not know this letter"))

    def test_no_fallback_to_a_different_convention(self):
        api = ui_server.Api(BUNDLE)
        for backend in ("auto", "fst"):
            row = api.transcribe("mfa/german_mfa", "Привет", backend=backend)["rows"][0]
            self.assertEqual((row["phones"], row["source"]), (None, None), backend)
            self.assertEqual(row["flag"], "No transcription: П р и в е т never appear in this dictionary")


if __name__ == "__main__":
    unittest.main()
