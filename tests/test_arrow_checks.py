"""Check the public Arrow reader against its source IQ and mask before delivery."""

import hashlib
import io

import pyarrow as pa
import pytest
from PIL import Image

from radarinstruct.data_construction.grt_instructions.arrow_checks import (
    check_payload_examples,
)
from radarinstruct.data_construction.grt_instructions.build import (
    FRAME_BYTES,
    SHAPE,
    export_schema,
)


def test_arrow_payload_sample_checks_original_iq_and_mask(tmp_path):
    schema = export_schema(
        {"version": "v4", "distance_label_policy": "proxy", "benchmark_scope": "test"}
    )
    png = io.BytesIO()
    Image.new("L", (160, 160), 255).save(png, format="PNG")
    raw = bytes(FRAME_BYTES)
    row = {
        "sample_id": "one",
        "frame_uid": "frame",
        "subtask": "semantic_single",
        "split": "test",
        "radar_iq": raw,
        "radar_shape": SHAPE,
        "answer_mask_png": png.getvalue(),
    }
    path = tmp_path / "val.arrow"
    with path.open("wb") as out, pa.ipc.new_stream(out, schema) as writer:
        writer.write_table(pa.Table.from_pylist([row], schema=schema))
    hashes = {"frame": hashlib.sha256(raw).hexdigest()}
    assert check_payload_examples(path, [row], hashes) == [
        {"sample_id": "one", "subtask": "semantic_single", "split": "test"}
    ]
    with pytest.raises(ValueError, match="IQ checksum"):
        check_payload_examples(path, [row], {"frame": "wrong"})
    with pytest.raises(ValueError, match="Mask payload"):
        check_payload_examples(path, [{**row, "answer_mask_png": None}], hashes)
