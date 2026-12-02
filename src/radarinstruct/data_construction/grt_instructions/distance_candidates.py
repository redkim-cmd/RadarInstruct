"""Distance-task eligibility without cadence sampling or instruction quotas."""

import math

import numpy as np

from .tasks import numeric_ready

DISTANCE_TASKS = ("distance_referring", "distance_reasoning")


def sync_valid(sync, cfg):
    return all(
        isinstance(sync.get(k), (int, float))
        and math.isfinite(sync[k])
        and abs(sync[k]) <= cfg["max_distance_sync_ms"]
        for k in ["lidar_gap_ms", "camera_lidar_gap_ms"]
    )


def nearest_sync(radar_time, camera_time, lidar_times):
    """Keep the existing nearest-to-radar LiDAR matching convention."""
    if not len(lidar_times):
        return None, {
            "radar_time": radar_time,
            "camera_time": camera_time,
            "lidar_time": None,
            "camera_gap_ms": (camera_time - radar_time) * 1000,
            "lidar_gap_ms": None,
            "camera_lidar_gap_ms": None,
        }
    j = int(np.searchsorted(lidar_times, radar_time).clip(0, len(lidar_times) - 1))
    k = max(0, j - 1)
    index = (
        k if abs(lidar_times[k] - radar_time) <= abs(lidar_times[j] - radar_time) else j
    )
    t = float(lidar_times[index])
    return index, {
        "radar_time": radar_time,
        "camera_time": camera_time,
        "lidar_time": t,
        "camera_gap_ms": (camera_time - radar_time) * 1000,
        "lidar_gap_ms": (t - radar_time) * 1000,
        "camera_lidar_gap_ms": (camera_time - t) * 1000,
    }


def task_audit(semantic, eligible, facts, masks, cfg, proposals):
    """Explain class-level rejection without dropping unmeasured competitors."""
    result = []
    counts = np.bincount(semantic.ravel(), minlength=8)
    for cid in [4, 7]:
        if not eligible[cid]:
            continue
        peers = [o for o in (facts or {}).get("instances", []) if o["class_id"] == cid]
        common = []
        if counts[cid] < cfg["min_class_pixels"]:
            common.append("insufficient_reference_class_pixels")
        if facts is None:
            common.append("no_instance_reference")
        if (
            not (facts or {})
            .get("instance_inventory_complete", {})
            .get(str(cid), False)
        ):
            common.append("instance_inventory_incomplete")
        if not peers:
            common.append("no_class_instances")
        if any(o["instance_id"] not in masks for o in peers):
            common.append("missing_instance_mask")
        if not sync_valid((facts or {}).get("sync", {}), cfg):
            common.append("distance_sync_failed")
        if peers and not numeric_ready(peers, facts, cfg):
            common.append("incomplete_class_distance_evidence")
        valid_distances = sorted(
            o["distance_m"]
            for o in peers
            if o.get("distance_valid")
            and o.get("distance_m") is not None
            and math.isfinite(o["distance_m"])
        )
        gap = (
            valid_distances[1] - valid_distances[0]
            if len(valid_distances) == len(peers) and len(peers) >= 2
            else None
        )
        row = {
            "class_id": cid,
            "class_reference_pixels": int(counts[cid]),
            "instance_count": len(peers),
            "segmentation_valid_instances": sum(
                bool(o.get("segmentation_valid")) for o in peers
            ),
            "distance_valid_instances": sum(
                bool(o.get("distance_eligible")) for o in peers
            ),
            "nearest_separation_m": gap,
            "numeric_ready": bool(peers and facts and numeric_ready(peers, facts, cfg)),
        }
        for task in DISTANCE_TASKS:
            n = sum(p["subtask"] == task and p["class_ids"] == [cid] for p in proposals)
            reasons = common.copy()
            if not n and not reasons:
                if task == "distance_reasoning" and len(peers) < 2:
                    reasons.append("fewer_than_two_class_instances")
                elif task == "distance_reasoning" and (
                    gap is None or gap <= cfg["distance_min_separation_m"]
                ):
                    reasons.append("nearest_distance_ambiguous")
                else:
                    reasons.append("no_unambiguous_supported_target_mask")
            row[task + "_proposals"] = n
            row[task + "_qualified"] = bool(n)
            row[task + "_reasons"] = [] if n else reasons
        result.append(row)
    return result
