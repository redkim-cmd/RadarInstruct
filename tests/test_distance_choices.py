"""Choice-only shortcut prevention and lossless mixed-message Arrow patching."""

from collections import Counter, defaultdict
import hashlib
import json

import numpy as np
import pyarrow as pa
import pytest

from radarinstruct.data_construction.grt_instructions.distance_choices import (
    build_choices,
    audit_choices,
)
from radarinstruct.data_construction.grt_instructions.arrow_choice_patch import (
    patch_stream,
)
from radarinstruct.data_construction.grt_instructions.build import (
    export_schema,
    ENCODING,
)


def question(i, d, split="train", cap=22.368):
    return {
        "sample_id": split + str(i),
        "split": split,
        "subtask": "distance_qa",
        "radar_max_range_m": cap,
        "correct_value": f"{d:.1f} m",
        "answer_value": f"{d:.1f} m",
        "question": "目标距离多少米？\n旧选项",
        "predicate": {"distance_m": d},
        "target_ids": ["target"],
        "class_ids": [7],
    }


def test_full_quartets_make_every_option_only_classifier_chance():
    rows = [question(i, d) for i, d in enumerate([2.0, 5.0, 8.0, 11.0] * 8)]
    before = json.dumps(rows, sort_keys=True)
    new, groups = build_choices(rows, seed=7)
    audit = audit_choices(list(new.values()))["train"]
    assert json.dumps(rows, sort_keys=True) == before and len(new) == len(rows)
    assert audit["ordered_options_only_oracle_accuracy"] == 0.25
    assert audit["unordered_options_only_oracle_accuracy"] == 0.25
    assert json.loads(json.dumps(audit)) == audit
    assert set(audit["correct_numeric_rank"].values()) == {8} and set(
        audit["letters"].values()
    ) == {8}
    by_options = defaultdict(Counter)
    for r in new.values():
        by_options[tuple(o["text"] for o in r["options"])][r["answer"]] += 1
    assert all(len(c) == 4 and len(set(c.values())) == 1 for c in by_options.values())
    for old in rows:
        r = new[old["sample_id"]]
        assert (
            r["predicate"] == old["predicate"] and r["target_ids"] == old["target_ids"]
        )
        assert r["answer_value"] == old["answer_value"]


def test_concentrated_distances_keep_all_rows_and_report_residual_prior():
    rows = [
        question(i, d, "test")
        for i, d in enumerate(
            [2.5] * 8 + [5.0] * 3 + [8.0] * 3 + [11.0] * 3 + [14.0] * 3
        )
    ]
    new, _ = build_choices(rows, seed=7)
    audit = audit_choices(list(new.values()))["test"]
    assert len(new) == 20 and audit["minimum_pair_gap_m"] > 1.0
    assert audit["ordered_options_only_oracle_accuracy"] == 0.4
    assert set(audit["letters"].values()) == {5}


def test_short_range_questions_only_get_physically_compatible_choices():
    distances = [0.8, 3.0, 6.0, 9.0, 1.0, 4.0, 7.0, 10.0, 12.0, 15.0, 18.0, 21.0]
    rows = [
        question(i, d, cap=11.184 if i == 0 else 22.368)
        for i, d in enumerate(distances)
    ]
    new, _ = build_choices(rows, seed=7)
    assert max(float(o["text"].split()[0]) for o in new["train0"]["options"]) <= 11.184
    assert (
        audit_choices(list(new.values()))["train"][
            "ordered_options_only_oracle_accuracy"
        ]
        == 0.25
    )


def test_seeded_construction_is_order_invariant_and_never_mixes_splits():
    rows = [
        question(i, d, s)
        for s in ["train", "test", "benchmark"]
        for i, d in enumerate([2.0, 5.0, 8.0, 11.0] * 2)
    ]
    a, groups = build_choices(rows, seed=17)
    b, _ = build_choices(list(reversed(rows)), seed=17)
    assert a == b
    for g in groups:
        assert all(
            sid.startswith(g["split"]) for sid in [*g["core_ids"], *g["residual_ids"]]
        )


def test_insufficient_distance_diversity_fails_instead_of_weakening_gap():
    with pytest.raises(ValueError):
        build_choices([question(i, 2.0) for i in range(8)], seed=7)


def stream_fixture(tmp_path):
    cfg = {
        "version": "grt-instruction-v4",
        "distance_label_policy": "proxy",
        "benchmark_scope": "conditioned",
    }
    schema = export_schema(cfg)
    raw = np.arange(64 * 3 * 4 * 512, dtype="<i2").tobytes()
    rows = []
    for i in range(6):
        rows.append(
            {
                "sample_id": str(i),
                "frame_uid": "frame" + str(i),
                "split": "train",
                "task": "radar_qa",
                "subtask": "distance_qa",
                "question": "距离？\nA. 3.0 m B. 6.0 m C. 9.0 m D. 12.0 m",
                "answer": "A",
                "correct_option": "A",
                "answer_value": "3.0 m",
                "options_json": json.dumps(
                    [
                        {"key": k, "text": f"{d:.1f} m"}
                        for k, d in zip("ABCD", [3, 6, 9, 12])
                    ]
                ),
                "record_json": "parent-" + str(i),
                "radar_iq": raw,
                "radar_dtype": "<i2",
                "radar_shape": [64, 3, 4, 512],
                "radar_encoding": ENCODING,
                "radar_valid": True,
                "review_category": "auto_checked",
                "label_tier": "auto_checked_lidar_proxy",
                "answer_mask_png": None,
                "mask_shape": None,
                "mask_space": None,
                "facts_json": "REFERENCE ONLY",
            }
        )
    path = tmp_path / "parent.arrow"
    with (
        path.open("wb") as f,
        pa.ipc.new_stream(
            f, schema, options=pa.ipc.IpcWriteOptions(compression="zstd")
        ) as writer,
    ):
        for i in range(0, 6, 2):
            writer.write_batch(
                pa.RecordBatch.from_pylist(rows[i : i + 2], schema=schema)
            )
    return path, rows, raw


def test_mixed_raw_copied_and_reencoded_messages_preserve_iq_labels_and_reader(
    tmp_path,
):
    parent, rows, raw = stream_fixture(tmp_path)
    before = parent.read_bytes()
    target = tmp_path / "updated.arrow"
    options = [{"key": k, "text": f"{d:.1f} m"} for k, d in zip("ABCD", [9, 3, 12, 6])]
    replacement = {
        "question": "距离？\n" + " ".join(f"{o['key']}. {o['text']}" for o in options),
        "answer": "B",
        "correct_option": "B",
        "options_json": json.dumps(options),
        "record_json": "revised",
    }
    result = patch_stream(
        parent, target, {"2": replacement}, hashlib.sha256(before).hexdigest()
    )
    assert parent.read_bytes() == before and result["verbatim_copied_batches"] == 2
    assert (
        result["roundtrip_verified_rewritten_batches"] == 1
        and result["modified_rows"] == 1
    )
    assert hashlib.sha256(target.read_bytes()).hexdigest() == result["sha256"]
    with pa.memory_map(str(target), "r") as source:
        actual = pa.ipc.open_stream(source).read_all().to_pylist()
    with pa.memory_map(str(parent), "r") as source:
        original = pa.ipc.open_stream(source).read_all().to_pylist()
    for i, r in enumerate(actual):
        assert r == ({**original[i], **replacement} if i == 2 else original[i])
        assert r["radar_iq"] == raw


def test_parent_checksum_failure_does_not_publish_output(tmp_path):
    parent, _, _ = stream_fixture(tmp_path)
    target = tmp_path / "bad.arrow"
    with pytest.raises(AssertionError, match="Parent Arrow checksum"):
        patch_stream(parent, target, {}, "wrong")
    assert not target.exists()
