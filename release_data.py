"""Reconstruct v0.1 data and load the released inference bundle."""
from pathlib import Path
import hashlib
import os
import urllib.request
import zipfile

import numpy as np
import torch
from tokenizers import Tokenizer
import microgpt as mg

URL = "https://github.com/Zeno159/Microgpt/releases/download/v0.1-baseline/evidence.zip"
SHA = "ccde9c3430f3d37b1a2de5b32913c1918f7dbef1fbfc88915b8ed2c3547801dc"
EXCLUDED = {"data/train.bin", "data/dev.bin", "data/test.bin", "train/latest.pt"}


def download(url, path, sha, length=None):
    if path.exists() and mg.sha256_file(path) == sha:
        return
    headers = {"Range": f"bytes=0-{length-1}"} if length else {}
    request = urllib.request.Request(url, headers=headers)
    tmp = path.with_suffix(".part")
    with urllib.request.urlopen(request, timeout=120) as response, tmp.open("wb") as out:
        if length:
            mg.require(response.status == 206, "source server ignored byte range")
        while block := response.read(1 << 20):
            mg.require(out.tell() + len(block) <= (length or 50_000_000), "download too large")
            out.write(block)
    mg.require(mg.sha256_file(tmp) == sha, f"checksum mismatch for {path.name}")
    os.replace(tmp, path)


def fetch(root):
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "evidence.zip"
    download(URL, archive, SHA)
    with zipfile.ZipFile(archive) as z:
        sums = z.read("SHA256SUMS")
        entries = [line.split("  ", 1) for line in sums.decode().splitlines()]
        checked = {}
        for sha, name in entries:
            if name in EXCLUDED:
                continue
            dest = root / name
            mg.require(dest.resolve().is_relative_to(root.resolve()), "invalid archive path")
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(z.read(name))
            mg.require(mg.sha256_file(dest) == sha, f"changed release file: {name}")
            checked[name] = sha
        mg.require(set(checked) == set(z.namelist()) - {"SHA256SUMS"}, "unverified files")
        (root / "SHA256SUMS").write_bytes(sums)
    return dict(archive_sha256=SHA, files_verified=len(checked))


def verify(root, data, splits=("train", "dev", "test")):
    expected = mg.load_json(root / "stage_data.json")["files"]
    hashes = {}
    for name in splits:
        digest = mg.sha256_file(data / f"{name}.bin")
        mg.require(digest == expected[f"data/{name}.bin"], f"{name}.bin differs from v0.1")
        hashes[name] = digest
    return hashes


def rebuild(root, data):
    """Only write a new cache. Use the published tokenizer and source range."""
    data.mkdir(parents=True, exist_ok=True)
    info = mg.load_json(root / "data/provenance.json")
    source = info["source"]
    raw = data / "source_head.txt"
    length = int(source["bytes"].split("-")[1]) + 1
    url = f"https://huggingface.co/datasets/{source['name']}/resolve/{source['revision']}/{source['file']}"
    download(url, raw, source["sha256"], length)
    stories = raw.read_bytes().decode("utf-8", errors="ignore").split("<|endoftext|>")[:-1]
    seen, splits = set(), {"train": [], "dev": [], "test": []}
    for text in stories:
        text = text.strip()
        key = hashlib.sha256(" ".join(text.lower().split()).encode()).hexdigest()
        if not text or key in seen:
            continue
        seen.add(key)
        bucket = int(key[:8], 16) % 100
        splits["test" if bucket < 2 else "dev" if bucket < 4 else "train"].append(text)

    def opening(s):
        return " ".join(s.lower().split()[:25])

    train_openings = set(map(opening, splits["train"]))
    tok = Tokenizer.from_file(str(root / "data/tokenizer.json"))
    for name, docs in splits.items():
        if name != "train":
            docs = [s for s in docs if opening(s) not in train_openings]
        dest = data / f"{name}.bin"
        if dest.exists():
            verify(root, data, [name])
            continue
        tmp = dest.with_suffix(".part")
        with tmp.open("wb") as handle:
            for start in range(0, len(docs), 2000):
                encoded = tok.encode_batch(docs[start:start+2000])
                ids = [v for e in encoded for v in e.ids + [info["eot_id"]]]
                np.asarray(ids, dtype="<u2").tofile(handle)
        expected = mg.load_json(root / "stage_data.json")["files"]
        mg.require(mg.sha256_file(tmp) == expected[f"data/{name}.bin"], "rebuilt split mismatch")
        os.replace(tmp, dest)
    report = dict(source=source, split_hashes=verify(root, data))
    mg.save_json(data / "rebuild.json", report)
    return report


def tokens(data, split):
    return torch.from_numpy(np.fromfile(data / f"{split}.bin", dtype="<u2").astype(np.int32))


def model(root, device, backend="sdpa"):
    saved = torch.load(root / "train/final.pt", map_location="cpu", weights_only=True)
    net = mg.MicroGPT(saved["config"])
    net.load_state_dict(saved["state_dict"])
    net.set_attention(backend)
    return net.to(device).eval()
