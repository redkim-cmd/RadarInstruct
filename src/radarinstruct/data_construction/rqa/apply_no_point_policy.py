"""Apply zero-point eligibility from a verified, completed v3 relabel index.

This does not rewrite human annotations, masks, frames, or geometry caches.
Run with the review server stopped. Otherwise use ensure_automatic_labels
per frame, which updates the same recoverable index under the frame lock.
"""

import argparse
import json
import time
from pathlib import Path

from .common import atomic_json
from .distance_review_common import (
    AUTO_ACCEPT_POINT_THRESHOLD,
    DISTANCE_POLICY,
    NO_POINT_POLICY,
    connect,
    schema,
)


def apply(cfg):
    root = Path(cfg["output"])
    reports = [
        json.loads((root / f"reports/automatic_relabel_worker_{w}.json").read_text())
        for w in range(cfg["workers"])
    ]
    for w, r in enumerate(reports):
        if not (
            r["worker"] == w
            and r["state"] == "completed"
            and r["distance_policy"] == DISTANCE_POLICY
            and r["completed"] == r["assigned"]
            and not r.get("failed")
            and not r.get("not_ready")
        ):
            raise ValueError("complete error-free current-policy relabel required")
    with connect(cfg) as db:
        schema(db)
        db.execute("BEGIN IMMEDIATE")
        total, ready = db.execute(
            "SELECT count(*),sum(status='ready') FROM frames"
        ).fetchone()
        count, unknown = db.execute(
            "SELECT count(*),sum(supported IS NULL OR supported NOT IN (0,1)) FROM instances"
        ).fetchone()
        if (
            total != ready
            or total != sum(r["assigned"] for r in reports)
            or count != sum(r["instances"] for r in reports)
            or unknown
        ):
            raise ValueError("relabel coverage does not match the completed index")
        # Legacy zero-point migration must not re-enable known sparse targets.
        db.execute(
            "UPDATE instances SET auto_discarded=CASE WHEN projected_points IS NOT NULL THEN projected_points<=? WHEN supported=0 THEN 1 ELSE auto_discarded END",
            (AUTO_ACCEPT_POINT_THRESHOLD,),
        )
        discarded = db.execute(
            "SELECT count(*) FROM instances WHERE auto_discarded=1"
        ).fetchone()[0]
        human = db.execute(
            "SELECT count(*) FROM instances WHERE review_status!='pending'"
        ).fetchone()[0]
    result = {
        "policy": NO_POINT_POLICY,
        "distance_policy": DISTANCE_POLICY,
        "applied_at": time.time(),
        "frames": total,
        "instances": count,
        "auto_discarded": discarded,
        "with_projected_points": count - discarded,
        "human_reviews_preserved": human,
        "relabel_evidence": reports,
    }
    atomic_json(root / "reports/no_point_policy_migration.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    print(
        json.dumps(apply(json.loads(Path(args.config).read_text())), ensure_ascii=False)
    )
