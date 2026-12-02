"""Index current v3 cached point counts without reprocessing LiDAR or masks."""

import argparse
import json
import math
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .common import atomic_json, sha256
from .distance_review_auto import frame_write_lock
from .distance_review_common import (
    DISTANCE_POLICY,
    POINT_DISCARD_POLICY,
    POINT_REVIEW_POLICY,
    auto_accept_sql,
    auto_discard_allowed,
    connect,
    frame_dir,
    schema,
)


def index_frame(cfg, uid, calibration_hash):
    # Use the same lock as geometry/mask updates and human review writes.
    with frame_write_lock(cfg, uid):
        cache = json.loads(
            (frame_dir(cfg, uid) / "automatic_distances_v3.json").read_text()
        )
        if (
            cache.get("distance_policy") != DISTANCE_POLICY
            or cache.get("calibration_sha256") != calibration_hash
        ):
            raise ValueError("cache projection/calibration version mismatch")
        if (
            not cache.get("context_id")
            or cache.get("points_file") != "automatic_points_v3.npz"
        ):
            raise ValueError("missing point evidence context")
        updates = []
        bands = Counter()
        for iid, c in cache["instances"].items():
            n = c["points"]
            d = c.get("candidate_distance_m")
            iqr = c.get("iqr_m")
            if (
                type(n) is not int
                or n < 0
                or (n == 0 and d is not None)
                or (
                    n > 0
                    and (type(d) not in [float, int] or not math.isfinite(d) or d <= 0)
                )
            ):
                raise ValueError("invalid cached point count or distance")
            updates.append(
                (n, d, iqr, cache["context_id"], int(auto_discard_allowed(n)), uid, iid)
            )
            bands[
                "zero" if n == 0 else "one_to_twenty" if n <= 20 else "over_twenty"
            ] += 1
        with connect(cfg) as db:
            indexed = {
                r["instance_id"]: r["supported"]
                for r in db.execute(
                    "SELECT instance_id,supported FROM instances WHERE uid=?", (uid,)
                )
            }
            if set(indexed) != set(cache["instances"]) or any(
                indexed[iid] != int(c["points"] > 0)
                for iid, c in cache["instances"].items()
            ):
                raise ValueError("cache and completed instance index disagree")
            db.executemany(
                "UPDATE instances SET projected_points=?,automatic_distance_m=?,automatic_iqr_m=?,automatic_context_id=?,auto_discarded=? WHERE uid=? AND instance_id=?",
                updates,
            )
        return bands


def run(cfg, workers=8):
    root = Path(cfg["output"])
    calibration_hash = sha256(root / "config/calibration.json")
    with connect(cfg) as db:
        schema(db)
        uids = [
            r[0]
            for r in db.execute(
                "SELECT uid FROM frames WHERE status='ready' ORDER BY ordinal"
            )
        ]
    started = time.time()
    completed = 0
    failures = []
    bands = Counter()
    report = root / "reports/point_count_policy_migration.json"

    def progress(state):
        value = {
            "state": state,
            "policy": POINT_REVIEW_POLICY,
            "discard_policy": POINT_DISCARD_POLICY,
            "distance_policy": DISTANCE_POLICY,
            "assigned": len(uids),
            "completed": completed,
            "failed": len(failures),
            "failures": failures,
            "point_bands": dict(bands),
            "elapsed_s": time.time() - started,
            "updated": time.time(),
        }
        atomic_json(report, value)
        return value

    def one(uid):
        try:
            return uid, index_frame(cfg, uid, calibration_hash), None
        except Exception as error:
            return uid, None, str(error)

    progress("running")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(uids), 500):
            for uid, counts, error in pool.map(one, uids[start : start + 500]):
                if error:
                    failures.append({"frame_uid": uid, "error": error})
                else:
                    completed += 1
                    bands.update(counts)
            progress("running")
    value = progress("failed" if failures else "completed")
    with connect(cfg) as db:
        value["auto_accepted"] = db.execute(
            f"SELECT count(*) FROM instances WHERE {auto_accept_sql()}"
        ).fetchone()[0]
        value["auto_discarded"] = db.execute(
            "SELECT count(*) FROM instances WHERE auto_discarded=1"
        ).fetchone()[0]
        value["unindexed_instances"] = db.execute(
            "SELECT count(*) FROM instances WHERE projected_points IS NULL"
        ).fetchone()[0]
    atomic_json(report, value)
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    result = run(json.loads(Path(args.config).read_text()), args.workers)
    print(json.dumps(result))
    raise SystemExit(1 if result["failed"] or result["unindexed_instances"] else 0)
