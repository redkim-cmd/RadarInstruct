"""Shared geometry, recoverable local index and durable review records.

Raw IQ-1M is read-only. Native masks are pseudo-labels; distances describe
observed LiDAR surfaces, and do not certify radar-time labels or target speed.
"""

import json
import math
import sqlite3
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .calibrate_camera_lidar import destagger, ouster_xyz, project
from .common import SequenceReader
from .common import sha256 as sha256

DISTANCE_POLICY = "any_projected_point_principal_branch_v3"
NO_POINT_POLICY = "discard_zero_projected_points_v1"
POINT_DISCARD_POLICY = "discard_at_most_20_projected_points_v1"
POINT_REVIEW_POLICY = "auto_accept_more_than_20_projected_points_v1"
AUTO_ACCEPT_POINT_THRESHOLD = 20


def auto_discard_allowed(points):
    # Missing evidence must not be treated as a measured zero.
    return points is not None and 0 <= points <= AUTO_ACCEPT_POINT_THRESHOLD


def automatic_discard_message(points):
    return f"该目标有效LiDAR投影对应点为{points}个，不超过{AUTO_ACCEPT_POINT_THRESHOLD}个，已自动舍弃，无需人工审核。"


def connect(cfg):
    path = Path(cfg["index_path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=60)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA busy_timeout=60000")
    return db


def schema(db):
    db.execute("PRAGMA journal_mode=WAL")
    db.executescript("""
    CREATE TABLE IF NOT EXISTS frames (
      uid TEXT PRIMARY KEY, sequence TEXT, scene TEXT, split TEXT,
      ordinal INTEGER UNIQUE, worker INTEGER, metadata TEXT,
      status TEXT DEFAULT 'queued', instance_count INTEGER DEFAULT 0,
      supported_count INTEGER DEFAULT 0, reviewed_count INTEGER DEFAULT 0,
      error TEXT, updated REAL);
    CREATE INDEX IF NOT EXISTS frame_search ON frames(status,scene,split,ordinal);
    CREATE TABLE IF NOT EXISTS instances (
      uid TEXT, instance_id TEXT, class TEXT, supported INTEGER,
      review_status TEXT DEFAULT 'pending', revision INTEGER DEFAULT 0,
      PRIMARY KEY(uid,instance_id));
    CREATE INDEX IF NOT EXISTS instance_review ON instances(review_status,supported,uid);
    CREATE TABLE IF NOT EXISTS frame_exclusions (
      uid TEXT PRIMARY KEY, policy TEXT NOT NULL, reason TEXT NOT NULL,
      record_json TEXT NOT NULL);
    """)
    if "projection_recheck" not in {
        r[1] for r in db.execute("PRAGMA table_info(instances)")
    }:
        db.execute(
            "ALTER TABLE instances ADD COLUMN projection_recheck INTEGER DEFAULT 0"
        )
    if "auto_discarded" not in {
        r[1] for r in db.execute("PRAGMA table_info(instances)")
    }:
        db.execute("ALTER TABLE instances ADD COLUMN auto_discarded INTEGER DEFAULT 0")
    columns = {r[1] for r in db.execute("PRAGMA table_info(instances)")}
    for name, kind in [
        ("projected_points", "INTEGER"),
        ("automatic_distance_m", "REAL"),
        ("automatic_iqr_m", "REAL"),
        ("automatic_context_id", "TEXT"),
    ]:
        if name not in columns:
            db.execute(f"ALTER TABLE instances ADD COLUMN {name} {kind}")
    db.commit()


def frame_dir(cfg, uid):
    if len(uid) != 20 or any(c not in "0123456789abcdef" for c in uid):
        raise ValueError("invalid frame id")
    return Path(cfg["output"]) / "frames" / uid[:2] / uid


def read_frame(cfg, uid):
    return json.loads((frame_dir(cfg, uid) / "frame.json").read_text())


def contour(mask):
    lines, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    return [cv2.approxPolyDP(c, 1.0, True)[:, 0].tolist() for c in lines if len(c) >= 3]


def estimate_surface(xyz, cfg):
    """Every corresponding return contributes; spread is a review diagnostic."""
    stats = surface_stats(xyz, cfg)
    n = stats["points"]
    warnings = []
    if n and stats["iqr_m"] > max(
        cfg.get("maximum_range_iqr_m", 0.5),
        cfg.get("maximum_range_iqr_fraction", 0.1) * stats["distance_m"],
    ):
        warnings.append("wide_range_distribution")
    return {
        "points": n,
        "candidate_distance_m": stats["distance_m"],
        "iqr_m": stats["iqr_m"],
        "valid_support": bool(n),
        "reason": "automatic_distance_available" if n else "no_corresponding_points",
        "warnings": warnings,
        "distance_policy": DISTANCE_POLICY,
    }, np.arange(n)


def surface_stats(xyz, cfg):
    ranges = np.linalg.norm(xyz - cfg["radar_centre_in_os_sensor_m"], axis=1)
    if not len(ranges):
        return {
            "points": 0,
            "distance_m": None,
            "iqr_m": None,
            "p10_m": None,
            "p90_m": None,
        }
    q = np.quantile(ranges, [0.1, 0.25, 0.5, 0.75, 0.9])
    return {
        "points": len(ranges),
        "distance_m": float(q[2]),
        "iqr_m": float(q[3] - q[1]),
        "p10_m": float(q[0]),
        "p90_m": float(q[4]),
    }


def load_calibration(cfg):
    return json.loads((Path(cfg["output"]) / "config/calibration.json").read_text())


def parameters(cal):
    return np.r_[
        cal["rotation_delta_from_nominal_rotvec_deg"],
        cal["camera_centre_in_os_sensor_m"],
    ]


@lru_cache(maxsize=4)
def cloud(root, sequence, lidar_index):
    base = Path(root) / sequence
    meta = json.loads((base / "lidar/lidar.json").read_text())
    specs = json.loads((base / "lidar/meta.json").read_text())
    shape = tuple(specs["rng"]["shape"])
    reader = SequenceReader(root, sequence)
    try:
        raw = reader.block("lidar", "rng", lidar_index, "<u2", shape)
        xyz = destagger(ouster_xyz(raw, meta), meta).reshape(-1, 3)
        rng = destagger(raw, meta)
        rfl = destagger(reader.block("lidar", "rfl", lidar_index, "u1", shape), meta)
        nir = destagger(reader.block("lidar", "nir", lidar_index, "<u2", shape), meta)
    finally:
        reader.close()
    return xyz, rng, rfl, nir, meta


def membership(xyz, rng, masks, cal, max_range, cfg):
    uv, z = project(xyz, parameters(cal), cal["camera_intrinsics"], scale=1.0)
    px = np.floor(np.nan_to_num(uv, nan=-1.0, posinf=-1.0, neginf=-1.0)).astype(int)
    rr = np.linalg.norm(xyz - cfg["radar_centre_in_os_sensor_m"], axis=1)
    valid = (
        (rng.ravel() > 0)
        & (z > 0)
        & np.isfinite(uv).all(1)
        & np.isfinite(rr)
        & (rr > 0)
        & (px[:, 0] >= 0)
        & (px[:, 0] < 1920)
        & (px[:, 1] >= 0)
        & (px[:, 1] < 1080)
    )
    ids = np.flatnonzero(valid)
    order = ids[np.argsort(z[ids], kind="stable")]
    _, first = np.unique(px[order, 1] * 1920 + px[order, 0], return_index=True)
    ids = order[first]
    # Compute membership without an instances x full-cloud dense matrix.
    selected = [m[px[ids, 1], px[ids, 0]] for m in masks]
    counts = np.sum(selected, axis=0) if selected else np.zeros(len(ids))
    return [ids[s & (counts == 1)] for s in selected], uv


def record_completed(cfg, frame):
    with connect(cfg) as db:
        db.execute(
            "UPDATE frames SET status='ready',instance_count=?,supported_count=?,error=NULL,updated=? WHERE uid=?",
            (
                len(frame["instances"]),
                sum(i["candidate"]["valid_support"] for i in frame["instances"]),
                time.time(),
                frame["frame_uid"],
            ),
        )
        for inst in frame["instances"]:
            db.execute(
                "INSERT OR IGNORE INTO instances(uid,instance_id,class,supported) VALUES(?,?,?,?)",
                (
                    frame["frame_uid"],
                    inst["instance_id"],
                    inst["class"],
                    int(inst["candidate"]["valid_support"]),
                ),
            )
            if frame.get("distance_policy") == DISTANCE_POLICY:
                db.execute(
                    "UPDATE instances SET auto_discarded=? WHERE uid=? AND instance_id=?",
                    (
                        int(auto_discard_allowed(inst["candidate"]["points"])),
                        frame["frame_uid"],
                        inst["instance_id"],
                    ),
                )


def annotate_surface(cfg, uid, instance_id, request):
    """Validate a review payload; never turn a manual decision into radar truth."""
    f = read_frame(cfg, uid)
    inst = next((i for i in f["instances"] if i["instance_id"] == instance_id), None)
    if inst is None:
        raise ValueError("unknown instance")
    decision = request.get("decision")
    if decision not in [
        "accepted",
        "modified",
        "no_return",
        "ambiguous",
        "time_mismatch",
        "mask_invalid",
        "pending",
    ]:
        raise ValueError("invalid decision")
    reviewer = str(request.get("reviewer", "")).strip()
    if not reviewer or len(reviewer) > 100:
        raise ValueError("reviewer name required")
    supplied = request.get("point_ids", [])
    if (
        not isinstance(supplied, list)
        or len(supplied) > 65536
        or any(type(v) is not int for v in supplied)
    ):
        raise ValueError("invalid LiDAR point indices")
    ids = np.unique(np.array(supplied, dtype=np.int64))
    xyz, rng, _, _, _ = cloud(cfg["root"], f["sequence"], f["lidar_index"])
    if len(ids) and (
        ids[0] < 0 or ids[-1] >= len(xyz) or np.any(rng.ravel()[ids] == 0)
    ):
        raise ValueError("out-of-bounds or zero-return point")
    identity = request.get("identity_confirmed") is True
    if decision in ["accepted", "modified"] and (not identity or not len(ids)):
        raise ValueError("confirm identity and select at least one real surface point")
    coverage = request.get("coverage", "partial_surface")
    if coverage not in ["partial_surface", "observed_surface"]:
        raise ValueError("invalid surface coverage")
    note = str(request.get("note", ""))[:4000]
    return {
        "frame_uid": uid,
        "instance_id": instance_id,
        "decision": decision,
        "reviewer": reviewer,
        "identity_confirmed": identity,
        "point_ids": ids.tolist(),
        "point_index_space": "destaggered_full_grid_row*2048+column",
        "surface_statistics": surface_stats(xyz[ids], cfg),
        "coverage": coverage,
        "note": note,
        "distance_at_lidar_scan_time_reviewed": bool(
            decision in ["accepted", "modified"]
        ),
        "distance_at_radar_time_valid": False,
        "numeric_rqa_export_enabled": False,
        "sync": f["sync"],
        "mask_revision": int(request.get("mask_revision", 0)),
        "mask_identity": inst.get("mask_sha256"),
        "calibration_sha256": f["provenance"]["calibration_sha256"],
        "radar_mount_assumption_m": cfg["radar_centre_in_os_sensor_m"],
        "distance_definition": cfg["distance_definition"],
    }


def reviewed_distance(record):
    if not record or record.get("decision") not in ["accepted", "modified"]:
        return None
    value = record.get(
        "distance_m", record.get("surface_statistics", {}).get("distance_m")
    )
    return (
        float(value)
        if type(value) in [float, int] and math.isfinite(value) and value > 0
        else None
    )


def automatic_discard_record(
    uid, iid, previous=None, *, points=0, distance=None, iqr=None, context=None
):
    """Derived eligibility decision; human JSON and revisions remain untouched."""
    record = {
        "annotation_schema_version": 2,
        "frame_uid": uid,
        "instance_id": iid,
        "decision": "discarded",
        "discarded": True,
        "automatic_discarded": True,
        "discard_reason": "no_corresponding_points"
        if points == 0
        else "insufficient_projected_points",
        "discard_policy": POINT_DISCARD_POLICY,
        "point_threshold_inclusive": AUTO_ACCEPT_POINT_THRESHOLD,
        "distance_policy": DISTANCE_POLICY,
        "distance_source": "automatic_no_projected_points"
        if points == 0
        else "automatic_insufficient_projected_points",
        "distance_m": None,
        "point_ids": [],
        "requires_review": False,
        "human_reviewed": False,
        "projected_points": points,
        "automatic_distance_m": distance,
        "automatic_surface_statistics": {
            "points": points,
            "distance_m": distance,
            "iqr_m": iqr,
        },
        "automatic_context_id": context,
        "point_indices_ref": {
            "file": f"frames/{uid[:2]}/{uid}/automatic_points_v3.npz",
            "key": iid,
        },
        "distance_at_lidar_scan_time_reviewed": False,
        "distance_at_radar_time_valid": False,
        "numeric_rqa_export_enabled": False,
    }
    if previous:
        record["previous_human_review"] = previous
    return record


def requires_projection_recheck(record):
    return bool(
        record
        and record.get("decision") in ["accepted", "modified"]
        and record.get("distance_source") == "automatic_confirmed"
        and record.get("distance_policy") != DISTANCE_POLICY
    )


def auto_accept_allowed(points, previous=None):
    return points > AUTO_ACCEPT_POINT_THRESHOLD and (
        not previous
        or previous.get("decision") == "pending"
        or requires_projection_recheck(previous)
    )


def auto_accept_sql(alias=""):
    p = alias + "." if alias else ""
    return (
        f"({p}auto_discarded=0 AND COALESCE({p}projected_points,0)>{AUTO_ACCEPT_POINT_THRESHOLD} "
        f"AND {p}automatic_distance_m>0 AND ({p}review_status='pending' OR {p}projection_recheck=1))"
    )


def automatic_accept_record(uid, iid, points, distance, iqr, context, previous=None):
    record = {
        "annotation_schema_version": 2,
        "frame_uid": uid,
        "instance_id": iid,
        "decision": "accepted",
        "discarded": False,
        "automatic_accepted": True,
        "requires_review": False,
        "human_reviewed": False,
        "review_policy": POINT_REVIEW_POLICY,
        "point_threshold_exclusive": AUTO_ACCEPT_POINT_THRESHOLD,
        "distance_policy": DISTANCE_POLICY,
        "distance_source": "automatic_point_count",
        "distance_m": distance,
        "surface_statistics": {"points": points, "distance_m": distance, "iqr_m": iqr},
        "automatic_context_id": context,
        "point_indices_ref": {
            "file": f"frames/{uid[:2]}/{uid}/automatic_points_v3.npz",
            "key": iid,
        },
        "distance_at_lidar_scan_time_reviewed": False,
        "distance_at_radar_time_valid": False,
        "numeric_rqa_export_enabled": False,
    }
    if previous:
        record["previous_human_review"] = previous
    return record


def annotate_distance(cfg, frame, inst, request, automatic, previous=None):
    """Explicit distance actions; typed values do not claim LiDAR point evidence."""
    action = request.get("action")
    reviewer = str(request.get("reviewer", "")).strip()
    if action not in ["confirm", "set_distance", "discard"]:
        raise ValueError("invalid distance action")
    if auto_discard_allowed(len(automatic["point_ids"])):
        raise ValueError(automatic_discard_message(len(automatic["point_ids"])))
    if not reviewer or len(reviewer) > 100:
        raise ValueError("请输入审核员姓名。")
    coverage = request.get("coverage", "partial_surface")
    if coverage not in ["partial_surface", "observed_surface"]:
        raise ValueError("invalid surface coverage")
    current = (
        None if requires_projection_recheck(previous) else reviewed_distance(previous)
    )
    auto = automatic["candidate"].get("candidate_distance_m")
    source = "discarded"
    distance = None
    ids = []
    stats = {
        "points": 0,
        "distance_m": None,
        "iqr_m": None,
        "p10_m": None,
        "p90_m": None,
    }
    if action == "confirm":
        if current is not None:
            distance = current
            source = previous.get("distance_source") or "legacy_selected_points"
            ids = previous.get("point_ids", [])
            stats = previous.get("surface_statistics", stats)
        else:
            if auto is None:
                raise ValueError("当前目标没有自动距离，请输入距离或舍弃。")
            if request.get("automatic_label_id") != automatic["automatic_label_id"]:
                raise ValueError("自动距离已更新，请重新载入目标后确认。")
            distance = auto
            source = "automatic_confirmed"
            ids = automatic["point_ids"]
            stats = {
                "points": len(ids),
                "distance_m": auto,
                "iqr_m": automatic["candidate"].get("iqr_m"),
            }
    elif action == "set_distance":
        value = request.get("distance_m")
        if type(value) not in [int, float] or not math.isfinite(value) or value <= 0:
            raise ValueError("距离必须是大于0的有限数值，单位为米。")
        distance = float(value)
        source = "manual_input"
    return {
        "annotation_schema_version": 2,
        "frame_uid": frame["frame_uid"],
        "instance_id": inst["instance_id"],
        "decision": {
            "confirm": "accepted",
            "set_distance": "modified",
            "discard": "discarded",
        }[action],
        "reviewer": reviewer,
        "distance_m": distance,
        "distance_source": source,
        "automatic_distance_m": auto,
        "automatic_label_id": automatic["automatic_label_id"],
        "distance_policy": DISTANCE_POLICY,
        "discarded": action == "discard",
        "identity_confirmed": action != "discard",
        "confirmation_method": "distance_action",
        "point_ids": ids,
        "point_index_space": "destaggered_full_grid_row*2048+column",
        "surface_statistics": stats,
        "coverage": coverage,
        "note": str(request.get("note", ""))[:4000],
        "distance_at_lidar_scan_time_reviewed": action != "discard",
        "distance_at_radar_time_valid": False,
        "numeric_rqa_export_enabled": False,
        "sync": frame["sync"],
        "mask_revision": inst.get("mask_revision", 0),
        "mask_identity": inst.get("mask_sha256"),
        "calibration_sha256": automatic["calibration_sha256"],
        "radar_mount_assumption_m": cfg["radar_centre_in_os_sensor_m"],
        "distance_definition": cfg["distance_definition"],
    }
