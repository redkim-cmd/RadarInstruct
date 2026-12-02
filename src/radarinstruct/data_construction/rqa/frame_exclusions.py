"""Whole-frame exclusions override distance eligibility without erasing evidence."""

import json
import re
from pathlib import Path

from .distance_review_common import connect

REASONS = {
    "GLASS": "目标隔着建筑玻璃或展示柜玻璃",
    "DEPICTION": "目标来自照片、海报、绘画或屏幕",
    "REFLECTION": "目标属于镜面或玻璃反射",
    "UNCERTAIN": "疑似非直接观测，暂从有效帧中排除",
}


def frame_exclusion(cfg, uid):
    with connect(cfg) as db:
        row = db.execute(
            "SELECT record_json FROM frame_exclusions WHERE uid=?", (uid,)
        ).fetchone()
    return json.loads(row[0]) if row else None


def restore_frame_exclusions(cfg):
    """Restore only the derived exclusion index from the durable active manifest."""
    path = Path(cfg["output"]) / "manifests/frame_exclusions_current.jsonl"
    if not path.exists():
        return 0
    records = [
        json.loads(line) for line in path.read_text().splitlines() if line.strip()
    ]
    seen = set()
    for r in records:
        uid = r["frame_uid"]
        if (
            not re.fullmatch("[0-9a-f]{20}", uid)
            or uid in seen
            or r["reason"] not in REASONS
            or r.get("scope") != "whole_frame"
        ):
            raise ValueError("Invalid frame exclusion manifest")
        seen.add(uid)
    with connect(cfg) as db:
        known = {r[0] for r in db.execute("SELECT uid FROM frames")}
        if not seen <= known:
            raise ValueError("Exclusions refer to unknown frames")
        db.execute("DELETE FROM frame_exclusions")
        db.executemany(
            "INSERT INTO frame_exclusions(uid,policy,reason,record_json) VALUES(?,?,?,?)",
            [
                (
                    r["frame_uid"],
                    r["policy"],
                    r["reason"],
                    json.dumps(r, ensure_ascii=False),
                )
                for r in records
            ],
        )
    return len(records)


def assert_frame_eligible(cfg, uid):
    record = frame_exclusion(cfg, uid)
    if record:
        raise ValueError(
            "该帧已从有效数据集中排除："
            + REASONS[record["reason"]]
            + "。原始标注保留，仅供查阅。"
        )
