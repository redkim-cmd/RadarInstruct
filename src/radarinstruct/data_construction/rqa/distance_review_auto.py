"""Versioned automatic distances for existing frames, without changing reviews."""

import fcntl
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

from .common import atomic_json, sha256
from .distance_review_common import (
    DISTANCE_POLICY,
    auto_discard_allowed,
    cloud,
    connect,
    estimate_surface,
    frame_dir,
    load_calibration,
    membership,
)


@contextmanager
def frame_write_lock(cfg, uid):
    folder = Path(cfg["index_path"]).parent / "frame_locks"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / (uid + ".lock")).open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def ensure_automatic_labels(cfg, frame, cal=None, geometry_provider=None, locked=False):
    if not locked:
        with frame_write_lock(cfg, frame["frame_uid"]):
            return ensure_automatic_labels(cfg, frame, cal, geometry_provider, True)
    folder = frame_dir(cfg, frame["frame_uid"])
    edits_path = folder / "mask_edits.json"
    edits = json.loads(edits_path.read_text()) if edits_path.exists() else {}
    calibration_hash = cfg.get("calibration_sha256") or sha256(
        Path(cfg["output"]) / "config/calibration.json"
    )
    identities = [
        (
            i["instance_id"],
            edits.get(i["instance_id"], {}).get("mask_sha256", i["mask_sha256"]),
        )
        for i in frame["instances"]
    ]
    context = hashlib.sha256(
        json.dumps(
            [
                DISTANCE_POLICY,
                calibration_hash,
                cfg["radar_centre_in_os_sensor_m"],
                identities,
            ],
            sort_keys=True,
        ).encode()
    ).hexdigest()
    cache = folder / "automatic_distances_v3.json"
    cached = json.loads(cache.read_text()) if cache.exists() else None
    if cached and cached.get("context_id") == context:
        with np.load(folder / cached["points_file"]) as z:
            points = {iid: z[iid].tolist() for iid in cached["instances"]}
        candidates = cached["instances"]
        computed = False
    else:
        if frame["instances"]:
            xyz, rng = (
                geometry_provider()
                if geometry_provider
                else cloud(cfg["root"], frame["sequence"], frame["lidar_index"])[:2]
            )
            masks = []
            for inst in frame["instances"]:
                path = folder / edits.get(inst["instance_id"], {}).get(
                    "mask_file", inst["mask_file"]
                )
                image = cv2.imread(str(path), 0)
                if image is None or image.shape != (1080, 1920):
                    raise ValueError("native mask unavailable or wrong resolution")
                masks.append(image > 0)
            selections, _ = membership(
                xyz,
                rng,
                masks,
                cal or load_calibration(cfg),
                frame["radar_max_range_m"],
                cfg,
            )
        else:
            selections = []
        candidates = {}
        points = {}
        arrays = {}
        for inst, ids in zip(frame["instances"], selections):
            iid = inst["instance_id"]
            candidate, _ = estimate_surface(xyz[ids], cfg)
            candidates[iid] = candidate
            arrays[iid] = ids.astype(np.int32)
            points[iid] = ids.tolist()
        name = "automatic_points_v3.npz"
        temporary = folder / (name + ".tmp")
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
        temporary.replace(folder / name)
        atomic_json(
            cache,
            {
                "distance_policy": DISTANCE_POLICY,
                "context_id": context,
                "calibration_sha256": calibration_hash,
                "points_file": name,
                "instances": candidates,
            },
        )
        computed = True
    result = {}
    for iid, candidate in candidates.items():
        value = candidate.get("candidate_distance_m")
        available = value is not None and len(points[iid]) > 0
        label_id = hashlib.sha256(
            (context + iid + json.dumps([value, points[iid]])).encode()
        ).hexdigest()
        result[iid] = {
            "candidate": candidate,
            "point_ids": points[iid],
            "automatic_label_id": label_id,
            "available": available,
            "auto_discarded": auto_discard_allowed(len(points[iid])),
            "calibration_sha256": calibration_hash,
            "context_id": context,
        }
    with connect(cfg) as db:
        db.executemany(
            "UPDATE instances SET supported=?,auto_discarded=?,projected_points=?,automatic_distance_m=?,automatic_iqr_m=?,automatic_context_id=? WHERE uid=? AND instance_id=?",
            [
                (
                    int(r["available"]),
                    int(r["auto_discarded"]),
                    len(r["point_ids"]),
                    r["candidate"].get("candidate_distance_m"),
                    r["candidate"].get("iqr_m"),
                    context,
                    frame["frame_uid"],
                    iid,
                )
                for iid, r in result.items()
            ],
        )
        db.execute(
            "UPDATE frames SET supported_count=? WHERE uid=?",
            (sum(r["available"] for r in result.values()), frame["frame_uid"]),
        )
    return result, edits, computed
