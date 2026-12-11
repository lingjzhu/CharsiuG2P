#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Check that the code agrees with its data release on GitHub.

The script downloads manifest.json of DATA_RELEASE (src/agentg2p/remote.py).
The SHA-256 of the manifest must be MANIFEST_SHA256, and the tag in the
manifest must be DATA_RELEASE. If not, agentg2p cannot download data, so the
script stops with an error. CI runs this script on each push and before each
upload to PyPI.

Usage: python tools/check_data_release.py
"""

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentg2p import remote  # noqa: E402


def main() -> int:
    url = f"https://github.com/{remote.REPO}/releases/download/{remote.DATA_RELEASE}/manifest.json"
    req = urllib.request.Request(url, headers={"User-Agent": remote.USER_AGENT})
    with remote._urlopen(req) as resp:
        raw = resp.read()
    digest = hashlib.sha256(raw).hexdigest()
    tag = json.loads(raw.decode("utf-8")).get("release", {}).get("tag")
    print(f"{url}\n  SHA-256 {digest}\n  tag {tag}")
    errors = []
    if digest != remote.MANIFEST_SHA256:
        errors.append(f"MANIFEST_SHA256 is {remote.MANIFEST_SHA256}, but the release has {digest}")
    if tag != remote.DATA_RELEASE:
        errors.append(f"DATA_RELEASE is {remote.DATA_RELEASE}, but the manifest has the tag {tag}")
    for e in errors:
        print(f"error: {e}", file=sys.stderr)
    if not errors:
        print("OK: the code and the data release agree")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
