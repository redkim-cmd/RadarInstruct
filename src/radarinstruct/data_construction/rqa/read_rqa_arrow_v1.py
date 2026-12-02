"""Stream an exported RQA Arrow file and decode its embedded model input/label.

Dependencies: pyarrow, numpy, pillow. Source IQ-1M paths are not needed.
"""

import argparse
import io
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
from PIL import Image


def iter_rqa(path, split=None, subtask=None):
    """Yield bounded-size batches; avoid loading all embedded IQ into RAM."""
    with pa.memory_map(str(Path(path)), "r") as source:
        for batch in pa.ipc.open_stream(source):
            for row in batch.to_pylist():
                if split is not None and row["split"] != split:
                    continue
                if subtask is not None and row["subtask"] != subtask:
                    continue
                yield row


def decode_radar(row, complex_iq=False):
    raw = np.frombuffer(row["radar_iq"], dtype=row["radar_dtype"]).reshape(
        row["radar_shape"]
    )
    if not complex_iq:
        return raw
    # The dataset stores Q0,Q1,I0,I1 groups, matching xwr sample_swap=False.
    values = raw.astype(np.float32)
    iq = np.empty((*raw.shape[:-1], raw.shape[-1] // 2), dtype=np.complex64)
    iq[..., 0::2] = values[..., 2::4] + 1j * values[..., 0::4]
    iq[..., 1::2] = values[..., 3::4] + 1j * values[..., 1::4]
    return iq


def decode_answer_mask(row):
    if row["answer_mask_png"] is None:
        return None
    with Image.open(io.BytesIO(row["answer_mask_png"])) as image:
        return np.asarray(image) > 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arrow")
    parser.add_argument("--split", choices=["train", "val", "benchmark"])
    parser.add_argument("--subtask")
    args = parser.parse_args()
    row = next(iter_rqa(args.arrow, args.split, args.subtask))
    raw = decode_radar(row)
    iq = decode_radar(row, complex_iq=True)
    # Reconstruct the packed integers as a check on all decoded samples in this row.
    packed = np.empty_like(raw)
    packed[..., 0::4] = iq[..., 0::2].imag
    packed[..., 1::4] = iq[..., 1::2].imag
    packed[..., 2::4] = iq[..., 0::2].real
    packed[..., 3::4] = iq[..., 1::2].real
    assert np.array_equal(raw, packed)
    mask = decode_answer_mask(row)
    print(
        json.dumps(
            {
                "sample_id": row["sample_id"],
                "split": row["split"],
                "subtask": row["subtask"],
                "question": row["question"],
                "answer": row["answer"],
                "raw_shape": list(raw.shape),
                "raw_dtype": str(raw.dtype),
                "complex_iq_shape": list(iq.shape),
                "complex_iq_dtype": str(iq.dtype),
                "answer_mask_shape": None if mask is None else list(mask.shape),
                "answer_mask_foreground_pixels": None
                if mask is None
                else int(mask.sum()),
                "radar_spec": json.loads(row["radar_spec_json"]),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
