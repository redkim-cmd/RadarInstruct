"""Validate run-specific sampling settings and locate frozen frame manifests."""

import math
import re
from pathlib import Path


def integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"Set {name} to an integer >= {minimum}")
    return value


def fraction(value, name):
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError(f"Set {name} to a number from 0 to 1")
    return value


def frequency(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError("Set sample_hz to a positive, finite frequency in Hz")
    return value


# Older releases encoded pool size or synchronization rate in their filenames.
MANIFESTS = {
    "candidates.jsonl": re.compile(r"candidates_\d+(?:\.\d+)?hz\.jsonl", re.I),
    "selected_frames.jsonl": re.compile(
        r"candidates_\d+[km]?_\d+(?:\.\d+)?hz\.jsonl", re.I
    ),
    "candidates_eligible.jsonl": re.compile(
        r"candidates_eligible_\d+(?:\.\d+)?hz\.jsonl", re.I
    ),
}


def manifest_path(directory, name):
    path = Path(directory) / name
    if path.exists() or not path.parent.is_dir():
        return path
    candidates = sorted(
        p
        for p in path.parent.glob("candidates_*.jsonl")
        if MANIFESTS[name].fullmatch(p.name) and p.is_file()
    )
    if len(candidates) > 1:
        raise ValueError(f"Multiple historical manifests match {name} in {directory}")
    return candidates[0] if candidates else path
