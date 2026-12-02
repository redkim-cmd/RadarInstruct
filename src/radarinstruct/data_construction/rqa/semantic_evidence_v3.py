"""Exact mask geometry and diagnostic class contributions for semantic review."""

import json
from pathlib import Path

import numpy as np
from PIL import Image

PALETTE = {
    0: (217, 70, 239),
    1: (8, 145, 178),
    2: (34, 197, 94),
    3: (148, 163, 184),
    4: (234, 179, 8),
    5: (59, 130, 246),
    6: (249, 115, 22),
    7: (139, 92, 246),
}


def inputs(cfg, record):
    out = Path(cfg["output"])
    uid = record["frame_uid"]
    folder = out / "frames" / uid[:2] / uid
    facts = json.loads((folder / "facts.json").read_text())
    mask = np.asarray(Image.open(out / record["mask_ref"])) > 0
    with np.load(folder / "masks.npz") as z:
        semantic = z["semantic"].copy()
    ids = record["predicate"]["class_ids"]
    reference = np.isin(semantic, ids)
    counts = np.bincount(semantic.ravel(), minlength=8)
    statistics = {
        "mask_pixels": int(mask.sum()),
        "total_pixels": int(mask.size),
        "covered_fraction": float(mask.mean()),
        "uncovered_pixels": int((~mask).sum()),
        "reference_union_matches": bool(np.array_equal(mask, reference)),
        "requested_classes": [
            {
                "id": c,
                "name": cfg["class_names"][c],
                "label": cfg["classes"][c],
                "pixels": int(counts[c]),
                "fraction": float(counts[c] / mask.size),
                "rgb": list(PALETTE[c]),
            }
            for c in ids
        ],
        "source_label_pixels_inside_mask": {
            str(c): int((mask & (semantic == c)).sum()) for c in range(8)
        },
        "source_labels_are_pseudo_labels": True,
        "counts_do_not_certify_visual_semantic_correctness": True,
    }
    return facts, mask, semantic, statistics


def binary(mask, size=(960, 540)):
    return (
        Image.fromarray(mask.astype("uint8") * 255)
        .convert("RGB")
        .resize(size, Image.Resampling.NEAREST)
    )


def components(semantic, ids, size=(960, 540)):
    pixels = np.zeros((*semantic.shape, 3), dtype="uint8")
    for c in ids:
        pixels[semantic == c] = PALETTE[c]
    return Image.fromarray(pixels).resize(size, Image.Resampling.NEAREST)
