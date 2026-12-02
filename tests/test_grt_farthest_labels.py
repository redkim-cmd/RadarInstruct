import copy
import hashlib
import io

import numpy as np
import pytest
from PIL import Image

from radarinstruct.data_construction.grt_instructions.farthest import farthest_query
from test_grt_instruction_tasks import CFG, scene


def example(distances=(2.0, 4.0, 8.0)):
    semantic, eligible, facts, masks = scene(distances=distances)
    common = dict(
        frame_uid="frame", sequence="outdoor/place", radar_index=0, camera_index=0
    )
    facts.update(common)
    facts["sync"]["camera_lidar_gap_ms"] = 10
    for obj in facts["instances"]:
        obj.update(segmentation_valid=True, distance_eligible=True)
    parent = dict(
        common,
        sample_id="nearest",
        subtask="distance_reasoning",
        split="train",
        class_ids=[7],
        predicate={"op": "nearest", "class_id": 7, "minimum_separation_m": 0.6},
        target_ids=["vehicle_0"],
        reference_ids=[],
        question="nearest?",
        answer="nearest <SEG>",
        mask_ref="masks/nearest.png",
        mask_sha256="old",
    )
    ev = dict(
        common,
        split="train",
        eligible_class_bits=128,
        frame_scores={k: [1.0] * 8 for k in ("iou", "precision", "recall")},
    )
    cfg = {
        **CFG,
        "version": "grt-instruction-v4",
        "separate_instance_distance_eligibility": True,
    }
    return parent, facts, masks, ev, cfg, semantic


def test_changes_target_mask_answer_and_predicate_without_mutating_parent():
    args = example()
    original = copy.deepcopy(args[0])
    (record, encoded, audit), reason = farthest_query(*args)
    assert reason is None and args[0] == original
    assert record["predicate"]["op"] == "farthest" and record["target_ids"] == [
        "vehicle_2"
    ]
    assert "最远" in record["question"] and "8.0米" in record["answer"]
    assert (
        audit["separation_m"] == 4 and record["paired_nearest_sample_id"] == "nearest"
    )
    np.testing.assert_array_equal(
        np.asarray(Image.open(io.BytesIO(encoded))) > 0, args[2]["vehicle_2"]
    )
    assert record["mask_sha256"] == hashlib.sha256(encoded).hexdigest()
    assert record["sample_id"] != original["sample_id"]


@pytest.mark.parametrize(
    "distances", [(2.0, 8.0, 8.0), (2.0, 7.5, 8.0), (2.0, 7.4, 8.0)]
)
def test_farthest_ambiguity_is_not_the_nearest_gap(distances):
    result, reason = farthest_query(*example(distances))
    assert result is None and reason == "farthest_distance_ambiguous"


@pytest.mark.parametrize(
    "change,reason",
    [
        ("inventory", "incomplete_class_inventory"),
        ("distance", "incomplete_or_unsynchronized_distances"),
        ("sync", "incomplete_or_unsynchronized_distances"),
        ("mask", "farthest_segmentation_invalid"),
        ("quality", "class_not_qualified"),
    ],
)
def test_invalid_competitors_and_targets_cannot_be_silently_excluded(change, reason):
    args = example()
    if change == "inventory":
        args[1]["instance_inventory_complete"]["7"] = False
    if change == "distance":
        args[1]["instances"][1]["distance_eligible"] = False
    if change == "sync":
        args[1]["sync"]["camera_lidar_gap_ms"] = 26
    if change == "mask":
        args[1]["instances"][-1]["segmentation_valid"] = False
    if change == "quality":
        args[3]["frame_scores"]["recall"][7] = 0.79
    assert farthest_query(*args) == (None, reason)


def test_farthest_recall_is_recomputed_for_its_mask():
    args = example()
    args[-1][args[2]["vehicle_2"]] = 1
    args[0]["grt_target_pixel_recall_diagnostic"] = 1.0
    (record, _, _), _ = farthest_query(*args)
    assert record["grt_target_pixel_recall_diagnostic"] == 0.0
