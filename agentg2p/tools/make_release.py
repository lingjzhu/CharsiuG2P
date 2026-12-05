#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pack a built data folder into GitHub release assets.

Input: a data folder (manifest.json, lexicons/, fst/, byt5/, byt5-onnx/). The
AgentG2P research repository builds it (src/agentg2p_build/bundle.py).
Output folder:
- dict__<source>__<name>.tar: the lexicon and FST of one dictionary.
- byt5__<condition>.tar: one ByT5 model, for torch.
- byt5-onnx__<condition>.tar: the same model in ONNX format with int8 weights,
  for onnxruntime (only for a model with an "onnx" entry in the manifest).
- manifest.json: the data manifest. It gives the "asset" of each dictionary and
  model, and a "release" section with the size and SHA-256 of each asset.
The tar files are deterministic (sorted, with zero mtimes and owners).

Usage: python tools/make_release.py --bundle <data folder> --out <release dir> --tag data-YYYY.MM.DD
Then:  upload <release dir>/* to the GitHub release, in batches. Refer to RELEASING.md.
The tool prints the SHA-256 of manifest.json. Put it in MANIFEST_SHA256 in
src/agentg2p/remote.py, with the tag in DATA_RELEASE.
"""

import argparse
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

REPO = "extreme-coder/agentg2p-lib"
ONNX_FILES = ("encoder.onnx", "decoder.onnx")  # agentg2p.byt5_onnx.MODEL_FILES


def add_file(tar: tarfile.TarFile, path: Path, arcname: str) -> None:
    data = path.read_bytes()
    info = tarfile.TarInfo(arcname)
    info.size = len(data)
    info.mtime = 0
    info.mode = 0o644
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    tar.addfile(info, io.BytesIO(data))


def make_tar(out: Path, files) -> dict:
    with tarfile.open(out, "w", format=tarfile.PAX_FORMAT) as tar:
        for src, arcname in sorted(files, key=lambda f: f[1]):
            add_file(tar, src, arcname)
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    return {"size": out.stat().st_size, "sha256": digest}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--bundle", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tag", required=True)
    args = p.parse_args()
    bundle, out = Path(args.bundle), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    assets = {}

    for k, d in enumerate(manifest["dictionaries"]):
        name = f"dict__{d['source']}__{d['name']}.tar"
        files = [(bundle / d["lexicon"], d["lexicon"])]
        if d.get("fst"):
            files.append((bundle / d["fst"], d["fst"]))
        for src, _ in files:
            if not src.is_file():
                sys.exit(f"missing {src}")
        assets[name] = make_tar(out / name, files)
        d["asset"] = name
        if k % 100 == 0:
            print(f"[{k + 1}/{len(manifest['dictionaries'])}] {name}", flush=True)

    for model_name, m in manifest["models"].items():
        folder = bundle / m["path"]
        name = f"byt5__{m['condition']}.tar"
        files = [(f, f"{m['path']}/{f.name}") for f in sorted(folder.iterdir()) if f.is_file()]
        assets[name] = make_tar(out / name, files)
        m["asset"] = name
        if m.get("onnx"):
            onnx = m["onnx"]
            name = f"byt5-onnx__{m['condition']}.tar"
            files = [(bundle / onnx["path"] / f, f"{onnx['path']}/{f}") for f in ONNX_FILES]
            for src, _ in files:
                if not src.is_file():
                    sys.exit(f"missing {src}")
            assets[name] = make_tar(out / name, files)
            onnx["asset"] = name

    manifest["release"] = {"repo": REPO, "tag": args.tag, "assets": assets}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    total = sum(a["size"] for a in assets.values())
    print(f"{len(assets)} assets + manifest.json, {total / 1e9:.2f} GB, largest "
          f"{max(a['size'] for a in assets.values()) / 1e6:.1f} MB")
    digest = hashlib.sha256((out / "manifest.json").read_bytes()).hexdigest()
    print(f"In src/agentg2p/remote.py, set:\n    DATA_RELEASE = \"{args.tag}\"\n    MANIFEST_SHA256 = \"{digest}\"")


if __name__ == "__main__":
    main()
