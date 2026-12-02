from collections import Counter

import numpy as np
import pytest

from radarinstruct.data_construction.grt_instructions.tasks import (
    generate,
    interval,
    multiple_choice,
    nearest_unique,
)


CFG = {
    "seed": 1,
    "max_semantic_combinations": 0,
    "max_relation_instances": 0,
    "min_class_pixels": 25,
    "min_instance_pixels": 12,
    "dominant_share": 0.5,
    "dominant_margin": 0.15,
    "direction_buffer": 0.025,
    "relation_buffer": 0.04,
    "between_max_distance": 0.08,
    "distance_boundary_margin_m": 0.3,
    "distance_min_separation_m": 0.6,
    "max_distance_sync_ms": 25,
}


def scene(distances=(2.0, 4.0, 8.0), positions=((0.15, 0.5), (0.5, 0.5), (0.85, 0.5))):
    truth = np.ones((160, 160), "u1")
    masks = {}
    objects = []
    for i, (d, pos) in enumerate(zip(distances, positions)):
        x, y = (int(p * 160) for p in pos)
        mask = np.zeros_like(truth, bool)
        mask[y - 5 : y + 5, x - 5 : x + 5] = True
        iid = f"vehicle_{i}"
        masks[iid] = mask
        truth[mask] = 7
        objects.append(
            {
                "instance_id": iid,
                "class_id": 7,
                "centroid_uv": list(pos),
                "eligible_target": True,
                "area_pixels": 100,
                "distance_valid": True,
                "distance_m": d,
                "points": 40,
            }
        )
    facts = {
        "instances": objects,
        "instance_inventory_complete": {"7": True, "4": True},
        "sync": {"lidar_gap_ms": 10},
    }
    eligible = np.zeros(8, bool)
    eligible[[1, 7]] = True
    return truth, eligible, facts, masks


def test_semantic_masks_use_reference_and_qa_has_choices():
    truth = np.ones((160, 160), "u1")
    truth[:80] = 6
    prediction = truth.copy()
    prediction[0, 0] = 1
    eligible = np.zeros(8, bool)
    eligible[[1, 6]] = True
    candidates = generate(truth, prediction, eligible, None, {}, CFG)
    rec = next(
        r
        for r in candidates
        if r["subtask"] == "semantic_single" and r["class_ids"] == [6]
    )
    np.testing.assert_array_equal(rec["_mask"], truth == 6)
    assert rec["_mask"][0, 0] and prediction[0, 0] == 1
    questions = [r for r in candidates if r["task"] == "radar_qa"]
    assert questions and all(r["_mask"] is None for r in questions)
    for r in questions:
        r["sample_id"] = "id"
        out = multiple_choice(r, 1, 1)
        assert out["answer"] == "B" and "<SEG>" not in out["answer"]
        assert (
            next(o["text"] for o in out["options"] if o["key"] == "B")
            == r["correct_value"]
        )


def test_boundary_unknown_numeric_labels_and_nearest_ambiguity():
    assert interval(3.0, {"op": "range", "lower": 3, "upper": 5}) is None
    assert interval(4.0, {"op": "range", "lower": 3, "upper": 5}) is True
    assert nearest_unique([{"distance_m": 2.0}, {"distance_m": 2.5}], CFG) is None
    truth, eligible, facts, masks = scene()
    facts["sync"]["lidar_gap_ms"] = 26
    recs = generate(truth, truth, eligible, facts, masks, CFG)
    assert all(not r["requires_distance"] for r in recs)
    assert any(r["subtask"] == "multi_target_reasoning" for r in recs)


def test_reference_targets_are_excluded_and_all_between_targets_are_retained():
    truth, eligible, facts, masks = scene()
    recs = generate(truth, truth, eligible, facts, masks, CFG)
    r = next(r for r in recs if r["subtask"] == "multi_target_reasoning")
    assert r["target_ids"] == ["vehicle_1"]
    assert r["reference_ids"] == ["vehicle_0", "vehicle_2"]
    np.testing.assert_array_equal(r["_mask"], masks["vehicle_1"])
    facts["instances"][1]["eligible_target"] = False
    recs = generate(truth, truth, eligible, facts, masks, CFG)
    assert not any(
        r["subtask"]
        in ["direction_referring", "distance_referring", "multi_target_reasoning"]
        for r in recs
    )


def test_both_conditions_must_contribute_and_choice_positions_are_balanced():
    truth, eligible, facts, masks = scene(
        distances=(2.0, 8.0, 2.5), positions=((0.1, 0.5), (0.2, 0.5), (0.8, 0.5))
    )
    recs = generate(truth, truth, eligible, facts, masks, CFG)
    r = next(
        r
        for r in recs
        if r["subtask"] == "multi_condition_referring"
        and r["predicate"]["condition"] == {"op": "lt", "threshold": 5}
    )
    assert r["target_ids"] == ["vehicle_0"]
    prototype = {
        "question": "q",
        "sample_id": "s",
        "correct_value": "correct",
        "distractors": ["one", "two", "three"],
    }
    answers = [multiple_choice(prototype, i, 1)["answer"] for i in range(13)]
    assert max(Counter(answers).values()) - min(Counter(answers).values()) <= 1
    with pytest.raises(ValueError):
        multiple_choice({**prototype, "distractors": ["correct"]}, 0, 1)


def test_v2_spatial_tasks_do_not_require_lidar_returns():
    truth, eligible, facts, masks = scene()
    for o in facts["instances"]:
        o.update(
            segmentation_valid=True,
            distance_eligible=False,
            eligible_target=False,
            distance_valid=False,
            points=0,
        )
    cfg = {**CFG, "separate_instance_distance_eligibility": True}
    recs = generate(truth, truth, eligible, facts, masks, cfg)
    present = {r["subtask"] for r in recs}
    assert {
        "direction_referring",
        "spatial_reasoning",
        "multi_target_reasoning",
    } <= present
    assert not any(r["requires_distance"] for r in recs)


def test_v2_bad_peer_does_not_remove_unrelated_region_or_enter_target_union():
    truth, eligible, facts, masks = scene()
    facts["sync"]["camera_lidar_gap_ms"] = 10
    for o in facts["instances"]:
        o.update(segmentation_valid=True, distance_eligible=True)
    facts["instances"][1]["segmentation_valid"] = False
    cfg = {**CFG, "separate_instance_distance_eligibility": True}
    recs = generate(truth, truth, eligible, facts, masks, cfg)
    refs = [r for r in recs if r["subtask"] == "direction_referring"]
    assert {r["target_ids"][0] for r in refs} == {"vehicle_0", "vehicle_2"}
    assert not any("vehicle_1" in r["target_ids"] + r["reference_ids"] for r in recs)
    assert any(r["subtask"] == "distance_reasoning" for r in recs)
    facts["sync"]["camera_lidar_gap_ms"] = 26
    assert not any(
        r["requires_distance"]
        for r in generate(truth, truth, eligible, facts, masks, cfg)
    )


def test_v2_annotation_quality_separates_masks_and_distance():
    from radarinstruct.data_construction.grt_instructions.instance_quality import (
        quality,
    )

    cfg = {**CFG, "annotation": {"sam_score_min": 0.8, "semantic_agreement_min": 0.55}}
    obj = {
        "sam_score": 0.95,
        "semantic_agreement": 0.9,
        "area_pixels": 100,
        "points": 0,
        "distance_m": None,
    }
    q = quality(obj, cfg, 20.0)
    assert q["segmentation_valid"] and not q["distance_eligible"]
    assert q["segmentation_exclusion_reasons"] == []
    q = quality({**obj, "exclusion_reasons": ["human_discarded"]}, cfg, 20.0)
    assert not q["segmentation_valid"]


def test_v2_identified_distance_qa_needs_only_the_identified_targets_lidar():
    truth, eligible, facts, masks = scene()
    facts["sync"]["camera_lidar_gap_ms"] = 10
    for o in facts["instances"]:
        o.update(
            segmentation_valid=True,
            distance_eligible=False,
            distance_valid=False,
            points=0,
        )
    facts["instances"][0].update(distance_eligible=True, distance_valid=True, points=40)
    recs = generate(
        truth,
        truth,
        eligible,
        facts,
        masks,
        {**CFG, "separate_instance_distance_eligibility": True},
    )
    qa = [r for r in recs if r["subtask"] == "distance_qa"]
    assert qa and all(r["target_ids"] == ["vehicle_0"] for r in qa)
    assert all(
        r["predicate"]["reference_selector"] in ["leftmost", "grid_3"] for r in qa
    )
    assert not any(
        r["subtask"]
        in ["distance_reasoning", "distance_referring", "multi_condition_referring"]
        for r in recs
    )


def test_nested_face_like_mask_cannot_become_a_separate_person():
    from radarinstruct.data_construction.grt_instructions.instance_quality import (
        nested_quality,
    )

    body = np.zeros((160, 160), "u1")
    body[20:120, 20:60] = 1
    face = np.zeros_like(body)
    face[20:40, 30:45] = 1
    facts = {
        "radar_max_range_m": 20.0,
        "instance_inventory_complete": {"4": True},
        "instances": [
            {
                "instance_id": i,
                "class_id": 4,
                "sam_score": 0.95,
                "semantic_agreement": 0.9,
                "area_pixels": int(m.sum()),
                "points": 40,
                "distance_m": 2.0,
            }
            for i, m in [("body", body), ("face", face)]
        ],
    }
    cfg = {**CFG, "annotation": {"sam_score_min": 0.8, "semantic_agreement_min": 0.55}}
    pairs = nested_quality(facts, {"body": body, "face": face}, cfg)
    assert len(pairs) == 1 and not facts["instance_inventory_complete"]["4"]
    assert facts["instances"][0]["segmentation_valid"]
    assert (
        not facts["instances"][1]["segmentation_valid"]
        and not facts["instances"][1]["distance_eligible"]
    )


def test_disjoint_same_class_masks_keep_the_inventory_complete():
    from radarinstruct.data_construction.grt_instructions.instance_quality import (
        nested_quality,
    )

    a = np.zeros((160, 160), "u1")
    a[20:80, 20:50] = 1
    b = np.zeros_like(a)
    b[20:40, 70:80] = 1
    facts = {
        "radar_max_range_m": 20.0,
        "instance_inventory_complete": {"4": True},
        "instances": [
            {
                "instance_id": i,
                "class_id": 4,
                "sam_score": 0.95,
                "semantic_agreement": 0.9,
                "area_pixels": int(m.sum()),
                "points": 40,
                "distance_m": 2.0,
            }
            for i, m in [("a", a), ("b", b)]
        ],
    }
    cfg = {**CFG, "annotation": {"sam_score_min": 0.8, "semantic_agreement_min": 0.55}}
    assert not nested_quality(facts, {"a": a, "b": b}, cfg)
    assert facts["instance_inventory_complete"]["4"] and all(
        o["segmentation_valid"] for o in facts["instances"]
    )
