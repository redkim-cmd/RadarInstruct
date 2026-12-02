"""Extend verified nearest queries using the same complete instance evidence."""

import copy
import hashlib
import io

import numpy as np
from PIL import Image

from .tasks import NAMES, nearest_unique, numeric_ready, passes, stable

REVISION = "nearest-farthest-v1"


def farthest_query(parent, facts, masks, evidence, cfg, prediction):
    """Return a new reference-grounded query, or an explicit quality rejection.

    Missing/corrupt provenance is an error. An ambiguous farthest target is an
    ordinary rejection; importantly, the nearest and farthest gaps are distinct.
    """
    assert parent["subtask"] == "distance_reasoning"
    assert parent["predicate"]["op"] == "nearest"
    cid = parent["predicate"]["class_id"]
    assert cid in (4, 7) and parent["class_ids"] == [cid]
    for key in ("frame_uid", "sequence", "radar_index", "camera_index"):
        assert parent[key] == facts[key] == evidence[key], key
    assert parent["split"] == evidence["split"]
    if parent["split"] in ("test", "benchmark"):
        assert evidence["grt_pretraining_roles"] == ["test"]
    if not evidence["eligible_class_bits"] & (1 << cid):
        return None, "class_not_qualified"
    scores = {
        key: evidence["frame_scores"][key][cid]
        for key in ("iou", "precision", "recall")
    }
    if not passes(scores):
        return None, "class_not_qualified"
    if not facts["instance_inventory_complete"].get(str(cid), False):
        return None, "incomplete_class_inventory"
    peers = [obj for obj in facts["instances"] if obj["class_id"] == cid]
    if len(peers) < 2:
        return None, "fewer_than_two_instances"
    assert len({obj["instance_id"] for obj in peers}) == len(peers)
    if not numeric_ready(peers, facts, cfg):
        return None, "incomplete_or_unsynchronized_distances"
    assert all(obj["instance_id"] in masks for obj in peers)
    ordered = sorted(peers, key=lambda obj: obj["distance_m"])
    nearest = nearest_unique(peers, cfg)
    assert nearest and parent["target_ids"] == [nearest["instance_id"]]
    selected = ordered[-1]
    gap = selected["distance_m"] - ordered[-2]["distance_m"]
    if gap <= cfg["distance_min_separation_m"]:
        return None, "farthest_distance_ambiguous"
    if not selected.get("segmentation_valid", False):
        return None, "farthest_segmentation_invalid"
    mask = masks[selected["instance_id"]].astype(bool)
    assert mask.shape == (160, 160) and mask.any()
    if np.array_equal(mask, masks[nearest["instance_id"]].astype(bool)):
        return None, "identical_nearest_and_farthest_masks"
    encoded = io.BytesIO()
    Image.fromarray(mask.astype("uint8") * 255).save(encoded, format="PNG")
    encoded = encoded.getvalue()
    result = copy.deepcopy(parent)
    predicate = {**parent["predicate"], "op": "farthest"}
    sid = stable(
        [cfg["version"], parent["frame_uid"], "distance_reasoning", predicate]
    )[:24]
    result.update(
        sample_id=sid,
        predicate=predicate,
        target_ids=[selected["instance_id"]],
        reference_ids=[],
        question=f"请找出当前观测视野所有{NAMES[cid]}中距离雷达最远的一个，并标记其位置。",
        answer=f"已标记最远的{NAMES[cid]}，距离约{selected['distance_m']:.1f}米。<SEG>",
        stratum=f"{cid}:farthest",
        mask_ref=f"farthest_masks/{sid}.png",
        mask_sha256=hashlib.sha256(encoded).hexdigest(),
        distance_reasoning_revision=REVISION,
        paired_nearest_sample_id=parent["sample_id"],
        grt_target_pixel_recall_diagnostic=float(
            np.count_nonzero((prediction == cid) & mask) / mask.sum()
        ),
    )
    audit = {
        "sample_id": sid,
        "paired_nearest_sample_id": parent["sample_id"],
        "frame_uid": parent["frame_uid"],
        "split": parent["split"],
        "class_id": cid,
        "target_id": selected["instance_id"],
        "target_distance_m": selected["distance_m"],
        "runner_up_distance_m": ordered[-2]["distance_m"],
        "separation_m": gap,
        "instance_count": len(peers),
        "mask_sha256": result["mask_sha256"],
        "grt_target_pixel_recall_diagnostic": result[
            "grt_target_pixel_recall_diagnostic"
        ],
    }
    return (result, encoded, audit), None
