"""Create an immutable V4-QA2 revision; only distance-QA choice text/keys change."""

import argparse
from collections import Counter, defaultdict
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import pyarrow as pa
import pyarrow.parquet as pq
import scipy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from radarinstruct.data_construction.grt_instructions.build import (
    read,
    save,
    sha,
    dump,
    state,
)
from radarinstruct.data_construction.grt_instructions.distance_choices import (
    build_choices,
    audit_choices,
    REVISION,
)
from radarinstruct.data_construction.grt_instructions.arrow_choice_patch import (
    patch_stream,
    FIELDS,
)
from radarinstruct.data_construction.grt_instructions.arrow_checks import (
    check_payload_examples,
)

SPLITS = ["train", "test", "benchmark"]
ALLOWED_RECORD_CHANGES = {
    "question",
    "options",
    "distractors",
    "answer",
    "correct_option",
    "distance_choice_revision",
}


def source_identity(cfg):
    parent = Path(cfg["source_dataset"])
    delivery = read(parent / "delivery.json")
    assert read(parent / "verification.json")["status"] == "passed"
    assert sha(parent / "verification.json") == delivery["verification_sha256"]
    assert (
        sha(parent / "manifests/final_instructions.parquet")
        == delivery["final_manifest_sha256"]
    )
    files = [
        "delivery.json",
        "verification.json",
        "dataset_report.json",
        "build_config.json",
        "manifests/final_instructions.parquet",
        "manifests/frame_hashes.parquet",
        "manifests/selected_frames.parquet",
    ]
    return {name: sha(parent / name) for name in files}


def prepare(cfg):
    out = Path(cfg["output"])
    parent = Path(cfg["source_dataset"])
    identity = source_identity(cfg)
    if (out / "reports/plan.json").exists():
        assert read(out / "provenance/parent_identity.json") == identity
        return
    state(cfg, "planning_symmetric_distance_choices")
    source = pq.read_table(parent / "manifests/final_instructions.parquet")
    rows = source.to_pylist()
    records = [
        json.loads(r["record_json"]) for r in rows if r["subtask"] == "distance_qa"
    ]
    parent_cfg = read(parent / "build_config.json")
    caps = {}
    spec_hashes = {}
    for seq in {r["sequence"] for r in records}:
        path = Path(cfg.get("iq_root", parent_cfg["root"])) / seq / "radar/radar.json"
        spec = read(path)
        caps[seq] = float(spec["range_resolution"] * spec["shape"][-1])
        spec_hashes[str(path)] = sha(path)
    augmented = [{**r, "radar_max_range_m": caps[r["sequence"]]} for r in records]
    updated, groups = build_choices(augmented, cfg["seed"], cfg["minimum_choice_gap_m"])
    new_rows = []
    new_json = []
    for row in rows:
        if row["sample_id"] not in updated:
            new_json.append(row["record_json"])
            continue
        before = json.loads(row["record_json"])
        after = updated[row["sample_id"]]
        assert before["question"].split("\n")[0] == after["question"].split("\n")[0]
        assert {k: v for k, v in before.items() if k not in ALLOWED_RECORD_CHANGES} == {
            k: v for k, v in after.items() if k not in ALLOWED_RECORD_CHANGES
        }
        assert (
            max(float(o["text"].split()[0]) for o in after["options"])
            <= caps[after["sequence"]] + 0.05
        )
        payload = {
            "sample_id": row["sample_id"],
            "split": row["split"],
            "question": after["question"],
            "answer": after["answer"],
            "correct_option": after["correct_option"],
            "options_json": dump(after["options"]),
            "record_json": dump(after),
            "parent_record_sha256": hashlib.sha256(
                row["record_json"].encode()
            ).hexdigest(),
        }
        new_rows.append(payload)
        new_json.append(payload["record_json"])
    target = source.set_column(
        source.schema.get_field_index("record_json"), "record_json", pa.array(new_json)
    )
    (out / "manifests").mkdir(exist_ok=True)
    pq.write_table(
        target, out / "manifests/final_instructions.parquet", compression="zstd"
    )
    pq.write_table(
        pa.Table.from_pylist(new_rows),
        out / "manifests/distance_qa_updates.parquet",
        compression="zstd",
    )
    for name in ["frame_hashes.parquet", "selected_frames.parquet"]:
        shutil.copy2(parent / "manifests" / name, out / "manifests" / name)
    # These are immutable audit references; the Arrow files embed IQ and target PNGs.
    for name in ["masks", "evidence"]:
        dest = out / name
        if dest.is_symlink():
            assert dest.resolve() == (parent / name).resolve()
        elif not dest.exists():
            dest.symlink_to((parent / name).resolve(), target_is_directory=True)
        else:
            raise ValueError(
                "Refusing to replace an existing audit reference: " + str(dest)
            )
    save(out / "provenance/parent_identity.json", identity)
    save(out / "provenance/radar_spec_hashes.json", spec_hashes)
    save(out / "reports/choice_groups.json", {"revision": REVISION, "groups": groups})
    audit = {
        "method": REVISION,
        "scipy_version": scipy.__version__,
        "data_partitions_never_mixed": True,
        "ground_truth_values_and_queries_unchanged": True,
        "minimum_choice_gap_m": cfg["minimum_choice_gap_m"],
        "before": audit_choices(records, min_gap_m=0.0),
        "after": audit_choices(list(updated.values()), cfg["minimum_choice_gap_m"]),
        "interpretation": "Core quartets share exactly the same ordered options and use each correct answer once. Residual questions retain all original examples and safe spacing; their exact option-only prior is reported, not hidden. Oracle scores are within-dataset mathematical ceilings, not model or held-out generalization measurements.",
    }
    save(out / "reports/distance_qa_option_audit.json", audit)
    save(
        out / "reports/plan.json",
        {
            "instructions": source.num_rows,
            "changed_distance_qa_questions": len(updated),
            "changed_by_split": dict(Counter(r["split"] for r in records)),
            "groups": len(groups),
            "sampling_or_split_changes": False,
            "created": time.time(),
        },
    )


def replacements(out, split):
    return {
        r["sample_id"]: {k: r[k] for k in FIELDS}
        for r in pq.read_table(
            out / "manifests/distance_qa_updates.parquet"
        ).to_pylist()
        if r["split"] == split
    }


def verify(cfg, exports):
    out = Path(cfg["output"])
    parent = Path(cfg["source_dataset"])
    expected = pq.read_table(out / "manifests/final_instructions.parquet").to_pylist()
    parent_rows = pq.read_table(
        parent / "manifests/final_instructions.parquet"
    ).to_pylist()
    assert [
        (r["sample_id"], r["frame_uid"], r["split"], r["subtask"], r["answer_mask_png"])
        for r in expected
    ] == [
        (r["sample_id"], r["frame_uid"], r["split"], r["subtask"], r["answer_mask_png"])
        for r in parent_rows
    ]
    by_id = {r["sample_id"]: r for r in expected}
    old_by_id = {r["sample_id"]: r for r in parent_rows}
    actual = set()
    qa = []
    counts = Counter()
    choices = defaultdict(Counter)
    seen_order = {}
    for split in SPLITS:
        state(
            cfg,
            "verifying_qa2_arrow",
            split=split,
            checked=len(actual),
            total=len(expected),
        )
        path = out / (split + ".arrow")
        assert sha(path) == exports[split]["sha256"]
        with pa.memory_map(str(path), "r") as source:
            schema = pa.ipc.open_stream(source).schema
        columns = [j for j, f in enumerate(schema) if f.name != "radar_iq"]
        order = []
        with pa.memory_map(str(path), "r") as source:
            for batch in pa.ipc.open_stream(
                source, options=pa.ipc.IpcReadOptions(included_fields=columns)
            ):
                for row in batch.to_pylist():
                    sid = row["sample_id"]
                    assert sid not in actual
                    actual.add(sid)
                    order.append(sid)
                    item = by_id[sid]
                    r = json.loads(item["record_json"])
                    old = json.loads(old_by_id[sid]["record_json"])
                    assert (
                        row["record_json"] == item["record_json"]
                        and row["answer_mask_png"] == item["answer_mask_png"]
                    )
                    assert (
                        row["question"] == r["question"]
                        and row["answer"] == r["answer"]
                    )
                    assert (
                        row["sample_id"] == r["sample_id"]
                        and row["frame_uid"] == r["frame_uid"]
                    )
                    assert (
                        row["split"] == r["split"] == split
                        and row["subtask"] == r["subtask"]
                        and row["task"] == r["task"]
                    )
                    assert row["options_json"] == dump(r.get("options", [])) and row[
                        "correct_option"
                    ] == r.get("correct_option")
                    assert (
                        row["answer_value"] == r.get("answer_value")
                        and row["radar_valid"] is True
                    )
                    assert json.loads(row["facts_json"])["split"] == split
                    if r["subtask"] == "distance_qa":
                        assert {
                            k: v
                            for k, v in old.items()
                            if k not in ALLOWED_RECORD_CHANGES
                        } == {
                            k: v
                            for k, v in r.items()
                            if k not in ALLOWED_RECORD_CHANGES
                        }
                        assert (
                            r["correct_value"]
                            == r["answer_value"]
                            == old["correct_value"]
                        )
                        qa.append(r)
                    else:
                        assert item["record_json"] == old_by_id[sid]["record_json"]
                    if r["task"] == "radar_qa":
                        assert (
                            next(
                                o["text"]
                                for o in r["options"]
                                if o["key"] == r["answer"]
                            )
                            == r["correct_value"]
                        )
                        assert all(
                            f"{o['key']}. {o['text']}" in r["question"]
                            for o in r["options"]
                        )
                        choices[split + "/" + r["subtask"]][r["answer"]] += 1
                    counts[split + "/" + r["subtask"]] += 1
        assert order == [r["sample_id"] for r in expected if r["split"] == split]
        seen_order[split] = len(order)
    assert len(actual) == len(expected) and all(
        max(v.values()) - min(v.values()) <= 1 for v in choices.values()
    )
    audit = audit_choices(qa, cfg["minimum_choice_gap_m"])
    assert audit == read(out / "reports/distance_qa_option_audit.json")["after"]
    hashes = {
        r["frame_uid"]: r["radar_sha256"]
        for r in pq.read_table(out / "manifests/frame_hashes.parquet").to_pylist()
    }
    examples = []
    for split in SPLITS:
        rows = [r for r in expected if r["split"] == split]
        examples.extend(check_payload_examples(out / (split + ".arrow"), rows, hashes))
    assert source_identity(cfg) == read(out / "provenance/parent_identity.json")
    assert all(
        sha(Path(p)) == h
        for p, h in read(out / "provenance/radar_spec_hashes.json").items()
    )
    report = {
        "status": "passed",
        "instructions_checked": len(actual),
        "distance_questions_changed": len(qa),
        "source_records_masks_iq_splits_and_counts_preserved": True,
        "non_distance_records_byte_identical": True,
        "all_iq_and_masks_proven_by_verbatim_messages_or_full_batch_roundtrips": True,
        "option_text_keys_and_ground_truth_consistent": True,
        "answer_letters_balanced": True,
        "task_counts": dict(counts),
        "choice_answer_counts": {k: dict(v) for k, v in choices.items()},
        "distance_option_audit": audit,
        "reader_examples": examples,
        "parent_dataset_unchanged": True,
        "formal_release_ready": False,
        "checked_at": time.time(),
    }
    save(out / "verification.json", report)
    return report


def package(cfg, exports, verification):
    out = Path(cfg["output"])
    parent = Path(cfg["source_dataset"])
    old = read(parent / "dataset_report.json")
    report = {
        **old,
        "files": {s: {**old["files"][s], **exports[s]} for s in SPLITS},
        "choice_answer_counts": verification["choice_answer_counts"],
        "distance_qa_options_revision": REVISION,
        "updated": time.time(),
    }
    save(out / "dataset_report.json", report)
    annotations = out / "annotations"
    annotations.mkdir(exist_ok=True)
    handles = {s: (annotations / (s + ".jsonl")).open("w") for s in SPLITS}
    try:
        for item in pq.read_table(
            out / "manifests/final_instructions.parquet",
            columns=["split", "record_json"],
        ).to_pylist():
            handles[item["split"]].write(item["record_json"] + "\n")
    finally:
        for handle in handles.values():
            handle.close()
    plan = read(out / "reports/plan.json")
    save(
        out / "delivery.json",
        {
            "status": "verified_auto_checked",
            "revision": REVISION,
            "instructions": plan["instructions"],
            "unique_frames": sum(f["unique_frames"] for f in old["files"].values()),
            "distance_qa_questions_changed": plan["changed_distance_qa_questions"],
            "parent_dataset_unchanged": True,
            "ground_truth_and_segmentation_unchanged": True,
            "final_manifest_sha256": sha(out / "manifests/final_instructions.parquet"),
            "verification_sha256": sha(out / "verification.json"),
            "formal_release_ready": False,
            "training_started": False,
            "created": time.time(),
        },
    )


def run(path):
    cfg = read(path)
    if type(cfg.get("seed")) is not int:
        raise ValueError("Set seed to an integer in the distance option config")
    out = Path(cfg["output"])
    parent = Path(cfg["source_dataset"])
    assert out.resolve() != parent.resolve() and not out.resolve().is_relative_to(
        parent.resolve()
    )
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".qa2.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (out / "build_config.json").exists():
            assert read(out / "build_config.json") == cfg
        save(out / "build_config.json", cfg)
        if (out / "delivery.json").exists() and read(out / "status.json")[
            "stage"
        ] == "complete":
            return
        try:
            prepare(cfg)
            parent_report = read(parent / "dataset_report.json")
            exports = {}
            for split in SPLITS:
                receipt = out / "reports" / ("export_" + split + ".json")
                if receipt.exists():
                    exports[split] = read(receipt)
                    continue
                state(cfg, "patching_distance_qa_arrow", split=split)
                exports[split] = patch_stream(
                    parent / (split + ".arrow"),
                    out / (split + ".arrow"),
                    replacements(out, split),
                    parent_report["files"][split]["sha256"],
                )
                save(receipt, exports[split])
            v = verify(cfg, exports)
            state(cfg, "packaging_qa2")
            package(cfg, exports, v)
            state(cfg, "complete", delivery=read(out / "delivery.json"))
            print("QA2_COMPLETE", dump(read(out / "delivery.json")), flush=True)
        except BaseException as error:
            state(cfg, "failed", error=repr(error))
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    run(parser.parse_args().config)
