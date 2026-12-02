"""Versioned human corrections without changing frozen source annotations."""

import hashlib
import io
import json
import re
from pathlib import Path

REVIEW_CATEGORY_SQL = """CASE
    WHEN review_status IN ('accepted','modified') THEN 'passed'
    WHEN review_status='rejected' THEN 'rejected'
    WHEN review_status='pending' AND revision>0 THEN 'pending'
    WHEN auto_status='passed' THEN 'passed'
    ELSE 'pending' END"""


def review_category(auto_status, review_status="pending", revision=0):
    """Latest human decision overrides the completed automatic review."""
    if review_status in ("accepted", "modified"):
        return "passed"
    if review_status == "rejected":
        return "rejected"
    if review_status == "pending" and revision > 0:
        return "pending"
    return "passed" if auto_status == "passed" else "pending"


def mask_path(out, metadata):
    ref = metadata.get("ref", "")
    if not re.fullmatch(r"review/masks/[0-9a-f]{24}/[0-9]{6}\.png", ref):
        raise ValueError("修订 mask 路径无效")
    path = Path(out) / ref
    if not path.resolve().is_relative_to((Path(out) / "review/masks").resolve()):
        raise ValueError("修订 mask 超出保存目录")
    return path


def save_mask(out, sid, revision, payload, scope):
    import numpy as np
    from PIL import Image

    if (
        not isinstance(payload, dict)
        or payload.get("width") != 160
        or payload.get("height") != 160
    ):
        raise ValueError("mask 必须为 160×160")
    data = payload.get("data")
    if not isinstance(data, str) or not re.fullmatch("[01]{25600}", data):
        raise ValueError("mask 必须包含 25600 个二值像素")
    pixels = np.frombuffer(data.encode("ascii"), dtype="uint8").reshape(160, 160) - 48
    if not pixels.any():
        raise ValueError("mask 不能为空；无有效目标时请舍弃样本")
    buffer = io.BytesIO()
    Image.fromarray(pixels * 255).save(buffer, format="PNG")
    encoded = buffer.getvalue()
    metadata = {
        "ref": f"review/masks/{sid}/{revision:06d}.png",
        "sha256": hashlib.sha256(encoded).hexdigest(),
        "width": 160,
        "height": 160,
        "foreground_pixels": int(pixels.sum()),
        "scope": scope,
        "source": "human_mask_edit",
    }
    path = mask_path(out, metadata)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if hashlib.sha256(path.read_bytes()).hexdigest() != metadata["sha256"]:
            raise RuntimeError("该版本的 mask 已存在且内容不同")
    else:
        temporary = path.with_suffix(".png.tmp")
        temporary.write_bytes(encoded)
        temporary.replace(path)
    return metadata


def apply_review(record, review):
    """Return an effective export, retaining the original annotation/hash."""
    result = dict(record)
    changes = (review or {}).get("changes", {})
    if not changes:
        return result
    result["original_annotation"] = {
        k: record.get(k) for k in ["question", "answer", "mask_ref"]
    }
    result["source_sample_sha256"] = record["sample_sha256"]
    text = {k: changes[k] for k in ["question", "answer"] if k in changes}
    result.update(text)
    result["reviewed_text"] = text
    if changes.get("mask"):
        edited = changes["mask"]
        result["reviewed_mask"] = edited
        if edited["scope"] == "answer":
            result.update(
                mask_ref=edited["ref"],
                mask_type="human_binary_mask",
                mask_sha256=edited["sha256"],
            )
        else:
            result["target_support_mask_ref"] = edited["ref"]
        if record["subtask"].startswith("distance") or record.get(
            "numeric_facts", {}
        ).get("requires_lidar", False):
            result["measurement_recheck_required"] = (
                "mask_distance_association_unvalidated"
            )
    identity = {
        k: result.get(k)
        for k in [
            "question",
            "answer",
            "mask_ref",
            "mask_sha256",
            "target_support_mask_ref",
        ]
    }
    result["effective_annotation_sha256"] = hashlib.sha256(
        json.dumps(identity, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()
    return result
