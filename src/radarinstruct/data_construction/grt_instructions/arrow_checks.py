"""Read back representative IQ payloads and masks from an annotation Arrow stream."""

import hashlib
import io
import json

import pyarrow as pa
from PIL import Image

from .build import FRAME_BYTES, SHAPE


def check_payload_examples(path, rows, frame_hashes):
    """Check one row per subtask and a farthest-distance row when present."""
    examples = {}
    for row in rows:
        task = row["subtask"]
        examples.setdefault(task, row)
        if task == "distance_reasoning":
            if json.loads(row["record_json"])["predicate"]["op"] == "farthest":
                examples.setdefault("farthest", row)

    wanted = {row["sample_id"]: row for row in examples.values()}
    checked = []
    with pa.memory_map(str(path), "r") as source:
        for batch in pa.ipc.open_stream(source):
            for i, sample_id in enumerate(batch.column("sample_id").to_pylist()):
                if sample_id not in wanted:
                    continue
                expected = wanted.pop(sample_id)
                row = batch.slice(i, 1).to_pylist()[0]
                raw = row["radar_iq"]
                if (
                    row["radar_shape"] != SHAPE
                    or len(raw) != FRAME_BYTES
                    or hashlib.sha256(raw).hexdigest()
                    != frame_hashes[expected["frame_uid"]]
                ):
                    raise ValueError(f"IQ checksum or shape mismatch for {sample_id}")
                mask = row["answer_mask_png"]
                if mask != expected["answer_mask_png"]:
                    raise ValueError(f"Mask payload mismatch for {sample_id}")
                if mask is not None:
                    with Image.open(io.BytesIO(mask)) as image:
                        if image.size != (160, 160) or image.format != "PNG":
                            raise ValueError(f"Unexpected mask format for {sample_id}")
                        image.verify()
                checked.append(
                    {
                        "split": row["split"],
                        "subtask": row["subtask"],
                        "sample_id": sample_id,
                    }
                )
            if not wanted:
                break
    if wanted:
        raise ValueError(f"Missing sample IDs in {path}: {sorted(wanted)}")
    return checked
