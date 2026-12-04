# -*- coding: utf-8 -*-
"""The agentg2p desktop window: ``agentg2p ui``.

A local server (server.py) sends the interface in static/ to the window. The
server uses the library to answer the calls of the interface. ``agentg2p ui``
shows the interface in a native window (pywebview, the ``ui`` extra:
``pip install 'agentg2p[ui]'``). Without pywebview, or with
``agentg2p ui --browser``, it opens the interface in the default browser.

The window gets the token of the server in its URL (``UIServer.token_url``).
On Linux, other users can see the arguments of a program. Thus the browser
does not get this URL as an argument. It gets a redirect file that only you
can read, as in Jupyter. On macOS, the browser gets the URL in an Apple event.
"""

import argparse
import html
import os
import sys
import tempfile
import threading
import webbrowser
from pathlib import Path
from typing import Optional

from .server import Api, UIServer

__all__ = ["main", "start_server"]


def start_server(port: int = 0, data_dir=None) -> UIServer:
    """Start the server on 127.0.0.1 in a background thread, and return the server."""
    server = UIServer(Api(data_dir), port)
    threading.Thread(target=server.serve_forever, name="agentg2p-ui", daemon=True).start()
    return server


def _redirect_file(url: str) -> Path:
    """Write a page that opens ``url``, in a new folder that only you can read. Return the page."""
    folder = Path(tempfile.mkdtemp(prefix="agentg2p-ui-"))  # mode 0700
    page = folder / "open.html"
    target = html.escape(url, quote=True)
    fd = os.open(page, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(f'<!doctype html>\n<meta charset="utf-8">\n<meta http-equiv="refresh" content="0;url={target}">\n'
                f'<title>agentg2p</title>\n<p><a href="{target}">Open agentg2p</a></p>\n')
    return page


def _open_browser(url: str) -> Optional[Path]:
    """Open ``url`` in the default browser. Return the redirect file, if there is one.

    On macOS, Python gives the URL to the browser in an Apple event, not as an argument.
    """
    if sys.platform == "darwin":
        webbrowser.open(url)
        return None
    page = _redirect_file(url)
    webbrowser.open(page.as_uri())
    return page


def _browser(server: UIServer, open_it: bool) -> int:
    print(f"agentg2p: the interface is at {server.token_url} (Ctrl+C to stop)", flush=True)
    page = _open_browser(server.token_url) if open_it else None
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        if page is not None:
            page.unlink(missing_ok=True)
            try:
                page.parent.rmdir()
            except OSError:
                pass
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="agentg2p ui", description="Open the agentg2p window.")
    p.add_argument("--browser", action="store_true", help="open the interface in the default browser, not in a window")
    p.add_argument("--no-open", action="store_true", help="with --browser: only print the address")
    p.add_argument("--port", type=int, default=0, help="port on 127.0.0.1 (default: a free port)")
    p.add_argument("--data-dir", help="data folder (default: $AGENTG2P_DATA, or ~/.cache/agentg2p)")
    args = p.parse_args(argv)

    server = start_server(args.port, args.data_dir)
    if args.browser:
        return _browser(server, not args.no_open)
    try:
        import webview
    except ImportError as e:
        print(f"agentg2p: the desktop window needs pywebview ({e}). Install it with: "
              "pip install 'agentg2p[ui]'. agentg2p opens the browser instead.", file=sys.stderr)
        return _browser(server, True)
    window = webview.create_window("agentg2p", server.token_url, width=1280, height=820,
                                   min_size=(960, 600), background_color="#FFFFFF")
    server.api.window = window
    try:
        webview.start()
    except Exception as e:  # e.g. Linux without GTK or Qt
        print(f"agentg2p: the desktop window could not start ({e}); opening the browser instead.",
              file=sys.stderr)
        server.api.window = None
        return _browser(server, True)
    server.shutdown()
    return 0
