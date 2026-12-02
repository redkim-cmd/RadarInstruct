"""Persistent IQ-1M build utilities; all writes stay outside the raw dataset."""

import hashlib
import json
import lzma
import os
from pathlib import Path

import numpy as np


def config(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    os.replace(temp, path)


def rows(path):
    with open(path) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def atomic_jsonl(path, values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with open(temp, "w") as f:
        for value in values:
            f.write(json.dumps(value, ensure_ascii=False) + "\n")
    os.replace(temp, path)


def uid(sequence, index):
    return hashlib.sha256(f"{sequence}:{index}".encode()).hexdigest()[:20]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def nearest(times, query):
    query = np.asarray(query)
    j = np.searchsorted(times, query).clip(0, len(times) - 1)
    k = (j - 1).clip(0, len(times) - 1)
    return np.where(abs(times[k] - query) <= abs(times[j] - query), k, j)


class SequenceReader:
    def __init__(self, root, sequence):
        self.base = Path(root) / sequence
        self.offsets = {}
        self.handles = {}

    def block(self, directory, name, index, dtype, shape):
        key = directory + "/" + name
        if key not in self.offsets:
            self.offsets[key] = np.fromfile(
                self.base / directory / (name + "_i"), "<i8"
            )
        if key not in self.handles:
            self.handles[key] = open(self.base / directory / name, "rb")
        offsets = self.offsets[key]
        f = self.handles[key]
        f.seek(int(offsets[index]))
        blob = f.read(int(offsets[index + 1] - offsets[index]))
        a = np.frombuffer(lzma.decompress(blob), dtype).reshape(shape)
        return a

    def semantic(self, index):
        return self.block("_camera", "segment", index, "u1", (160, 160))

    def iq(self, index):
        return np.fromfile(
            self.base / "radar/iq", "<i2", count=64 * 3 * 4 * 512, offset=index * 786432
        ).reshape(64, 3, 4, 512)

    def close(self):
        for f in self.handles.values():
            f.close()


def direction(centroid, buffer=0.025):
    u, v = centroid
    if any(abs(c - b) < buffer for c in [u, v] for b in [1 / 3, 2 / 3]):
        return None
    return int(min(2, v * 3)) * 3 + int(min(2, u * 3))


DIRECTIONS = [
    "左上方",
    "中上方",
    "右上方",
    "左中区域",
    "正中区域",
    "右中区域",
    "左下方",
    "中下方",
    "右下方",
]
