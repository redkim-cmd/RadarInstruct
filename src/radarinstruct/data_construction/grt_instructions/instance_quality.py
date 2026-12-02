"""Instance identity, mask and range quality checks used during annotation."""

import math

import numpy as np


def quality(instance, cfg, max_range):
    """Mask quality never depends on whether a LiDAR return is available."""
    a = cfg["annotation"]
    identity = []
    score = instance.get("sam_score")
    if score is None or not math.isfinite(score) or score < a["sam_score_min"]:
        identity.append("low_sam_score")
    agreement = instance.get("semantic_agreement")
    if (
        agreement is None
        or not math.isfinite(agreement)
        or agreement < a["semantic_agreement_min"]
    ):
        identity.append("semantic_conflict")
    if "human_discarded" in instance.get("exclusion_reasons", []):
        identity.append("prior_human_discarded")
    if instance.get("nested_mask_conflict"):
        identity.append("ambiguous_nested_same_class_mask")
    segmentation = identity.copy()
    if instance.get("area_pixels", 0) < cfg["min_instance_pixels"]:
        segmentation.append("small_output_mask")
    distance = identity.copy()
    if instance.get("points", 0) <= 20:
        distance.append("at_most_20_projected_points")
    value = instance.get("distance_m")
    if value is None or not math.isfinite(value) or value <= 0:
        distance.append("missing_distance")
    elif value >= max_range:
        distance.append("outside_radar_nominal_range")
    return {
        "segmentation_valid": not segmentation,
        "segmentation_exclusion_reasons": segmentation,
        "distance_eligible": not distance,
        "distance_valid": not distance,
        "distance_exclusion_reasons": distance,
    }


def nested_quality(facts, masks, cfg):
    """Quarantine uncertain instance inventories, retaining all original masks.

    IoU misses a small duplicate such as a face detected inside an entire person.
    Strong containment of a much smaller same-class mask means the two visible
    instance identities are not independently supported. Do not silently merge
    them or use them for unique/all/nearest questions.
    """
    pairs = []
    objects = facts["instances"]
    for small in objects:
        a = masks[small["instance_id"]].astype(bool)
        area = int(a.sum())
        if not area:
            continue
        for large in objects:
            if small is large or small["class_id"] != large["class_id"]:
                continue
            b = masks[large["instance_id"]].astype(bool)
            other = int(b.sum())
            if area > cfg.get("nested_mask_max_area_ratio", 0.35) * other:
                continue
            overlap = float(np.count_nonzero(a & b) / area)
            if overlap < cfg.get("nested_mask_min_containment", 0.9):
                continue
            small["nested_mask_conflict"] = True
            facts["instance_inventory_complete"][str(small["class_id"])] = False
            pairs.append(
                {
                    "nested": small["instance_id"],
                    "containing": large["instance_id"],
                    "class_id": small["class_id"],
                    "intersection_over_nested": overlap,
                }
            )
    for obj in objects:
        obj.update(quality(obj, cfg, facts["radar_max_range_m"]))
    if pairs:
        facts["instance_quality_revision"] = "nested-containment-v1"
        facts["nested_instance_conflicts"] = pairs
    return pairs
