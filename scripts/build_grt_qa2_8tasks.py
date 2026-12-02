"""Build the eight-task QA2 subset without changing any retained source row."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from radarinstruct.data_construction.grt_instructions.build import read, save, sha, dump
from radarinstruct.data_construction.grt_instructions.arrow_checks import (
    check_payload_examples,
)
from radarinstruct.data_construction.grt_instructions.arrow_choice_patch import (
    _batch_message,
)
from radarinstruct.data_construction.grt_instructions.distance_choices import (
    audit_choices,
)
from radarinstruct.data_construction.grt_instructions.subset import (
    TASKS,
    Sampling,
    SamplingPolicy,
    select,
    audit,
)

FILES = {"train": "train.arrow", "test": "val.arrow", "benchmark": "benchmark.arrow"}
REVISION = "qa2-eight-task-balanced-v1"
EOS = b"\xff\xff\xff\xff\0\0\0\0"


def identity(source):
    result = {
        name: sha(source / name)
        for name in [
            "delivery.json",
            "verification.json",
            "dataset_report.json",
            "manifests/final_instructions.parquet",
            "manifests/selected_frames.parquet",
            "manifests/frame_hashes.parquet",
        ]
    }
    d = read(source / "delivery.json")
    assert d["distance_reasoning_revision"] == "nearest-farthest-v1"
    assert result["manifests/final_instructions.parquet"] == d["final_manifest_sha256"]
    assert result["verification.json"] == d["verification_sha256"]
    assert read(source / "verification.json")["status"] == "passed"
    return result


def check_selection(parent, chosen, sampling):
    old = {r["sample_id"]: r for r in parent}
    assert len(chosen) == len({r["sample_id"] for r in chosen})
    assert all(r == old[r["sample_id"]] for r in chosen)
    records = [json.loads(r["record_json"]) for r in chosen]
    counts = Counter(r["split"] + "/" + r["subtask"] for r in records)
    for split, n in sampling.quotas().items():
        for task in TASKS:
            assert counts[split + "/" + task] == n
    assert {r["sample_id"] for r in chosen if r["split"] == "test"} == {
        r["sample_id"] for r in parent if r["split"] == "test" and r["subtask"] in TASKS
    }
    for split, n in sampling.quotas().items():
        rows = [r for r in records if r["split"] == split]
        for task in ("existence", "direction_qa", "distance_qa"):
            letters = Counter(r["answer"] for r in rows if r["subtask"] == task)
            assert set(letters) == set("AB" if task == "existence" else "ABCD")
            assert set(letters.values()) == {n // len(letters)}
        reasoning = [r for r in rows if r["subtask"] == "distance_reasoning"]
        assert Counter(r["predicate"]["op"] for r in reasoning) == {
            "nearest": n // 2,
            "farthest": n // 2,
        }
        ids = {r["sample_id"] for r in reasoning}
        assert all(
            r["paired_nearest_sample_id"] in ids
            for r in reasoning
            if r["predicate"]["op"] == "farthest"
        )
        referring = [r for r in rows if r["subtask"] == "distance_referring"]
        assert len({r["frame_uid"] for r in referring}) == n
    options = audit_choices([r for r in records if r["subtask"] == "distance_qa"])
    for split in ("train", "benchmark"):
        assert options[split]["ordered_options_only_oracle_accuracy"] == 0.25
        assert options[split]["unordered_options_only_oracle_accuracy"] == 0.25
    return records, counts, options


def validate_plan(plan, sampling, source_identity):
    if (
        plan.get("source_identity") != source_identity
        or plan.get("revision") != REVISION
    ):
        raise ValueError("Existing output was built from another source or revision")
    if any(plan.get(k) != value for k, value in asdict(sampling).items()):
        raise ValueError(
            "Sampling parameters differ from the existing plan. Use a new output directory."
        )


def prepare(source, out, sampling):
    before = identity(source)
    parent_table = pq.read_table(source / "manifests/final_instructions.parquet")
    parent = parent_table.to_pylist()
    frames = {
        r["frame_uid"]: r
        for r in pq.read_table(source / "manifests/selected_frames.parquet").to_pylist()
    }
    target = out / "manifests/final_instructions.parquet"
    if (out / "reports/sampling_plan.json").exists():
        plan = read(out / "reports/sampling_plan.json")
        validate_plan(plan, sampling, before)
        assert sha(target) == plan["selected_manifest_sha256"]
        chosen = pq.read_table(target).to_pylist()
    else:
        print(dump({"stage": "selecting", **asdict(sampling)}), flush=True)
        records = [json.loads(r["record_json"]) for r in parent]
        wanted = select(records, frames, sampling)
        chosen = [r for r in parent if r["sample_id"] in wanted]
        target.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(
            pa.Table.from_pylist(chosen, schema=parent_table.schema),
            target,
            compression="zstd",
        )
        plan = {
            "revision": REVISION,
            **asdict(sampling),
            "tasks": list(TASKS),
            "source_identity": before,
            "selected_manifest_sha256": sha(target),
            "replacement": False,
            "validation_policy": "all parent test rows of the eight tasks; val.arrow retains split=test",
            "class_scene_place_sequence_policy": "capacity-constrained equal allocation; scarce strata retained",
            "temporal_policy": "within-sequence time-quantile coverage; no hard frame-gap constraint",
            "distance_qa_policy": "whole symmetric four-question core blocks with priority for pedestrian/indoor blocks",
            "distance_reasoning_policy": "paired nearest/farthest questions from the same frame",
            "distance_referring_policy": "one query per frame; prefer pedestrian frames; minimize condition-quota L1 deviation",
            "existence_policy": "closest feasible configured positive fraction with equal A/B counts; no duplication",
            "created": time.time(),
        }
        save(out / "reports/sampling_plan.json", plan)
    records, counts, choices = check_selection(parent, chosen, sampling)
    save(
        out / "reports/sampling_audit.json",
        {
            "before": audit(
                [json.loads(r["record_json"]) for r in parent if r["subtask"] in TASKS],
                frames,
            ),
            "after": audit(records, frames),
            "distance_choice_audit": choices,
        },
    )
    print(
        dump(
            {
                "stage": "selection_complete",
                "instructions": len(chosen),
                "task_counts": dict(counts),
            }
        ),
        flush=True,
    )
    return chosen, plan


def filter_arrow(source, target, wanted, expected_parent_sha):
    """Copy complete selected batches verbatim; verify partial batch roundtrips."""
    temp = target.with_suffix(".partial.arrow")
    old_hash, new_hash = hashlib.sha256(), hashlib.sha256()
    order, seen, full, partial = [], set(), 0, 0
    with (
        pa.memory_map(str(source), "r") as raw,
        pa.memory_map(str(source), "r") as projected,
    ):
        header_message = pa.ipc.read_message(raw)
        schema = pa.ipc.read_schema(header_message)
        assert not any(pa.types.is_dictionary(f.type) for f in schema)
        end = raw.tell()
        raw.seek(0)
        header = raw.read_buffer(end)
        old_hash.update(header)
        reader = pa.ipc.open_stream(
            projected,
            options=pa.ipc.IpcReadOptions(
                included_fields=[schema.get_field_index("sample_id")]
            ),
        )
        with temp.open("wb") as output:

            def write(buffer):
                output.write(buffer)
                new_hash.update(buffer)

            write(header)
            for small in reader:
                start = raw.tell()
                message = pa.ipc.read_message(raw)
                end = raw.tell()
                assert message.type == "record batch"
                raw.seek(start)
                original = raw.read_buffer(end - start)
                old_hash.update(original)
                ids = small.column("sample_id").to_pylist()
                assert not seen.intersection(ids)
                seen.update(ids)
                positions = [i for i, sid in enumerate(ids) if sid in wanted]
                if not positions:
                    continue
                order.extend(ids[i] for i in positions)
                if len(positions) == len(ids):
                    write(original)
                    full += 1
                else:
                    batch = pa.ipc.read_record_batch(message, schema)
                    selected = batch.take(pa.array(positions, type=pa.int32()))
                    encoded = _batch_message(selected, schema)
                    assert pa.ipc.read_record_batch(encoded, schema).equals(
                        selected, check_metadata=True
                    )
                    write(encoded.serialize())
                    partial += 1
            tail = raw.read_buffer(raw.size() - raw.tell())
            old_hash.update(tail)
            assert bytes(tail) in (b"", EOS, b"\0\0\0\0")
            write(EOS)
            output.flush()
            os.fsync(output.fileno())
    assert old_hash.hexdigest() == expected_parent_sha
    assert set(order) == wanted and len(order) == len(wanted)
    temp.replace(target)
    return {
        "path": str(target),
        "sha256": new_hash.hexdigest(),
        "bytes": target.stat().st_size,
        "instructions": len(order),
        "source_sha256": old_hash.hexdigest(),
        "verbatim_batches": full,
        "roundtrip_verified_partial_batches": partial,
        "all_selected_fields_including_iq_and_masks_unchanged": True,
    }, order


def verify(source, out, chosen, exports):
    expected = {r["sample_id"]: r for r in chosen}
    actual, frames, places, counts = (
        set(),
        defaultdict(set),
        defaultdict(set),
        Counter(),
    )
    examples = []
    for split, filename in FILES.items():
        print(dump({"stage": "verifying", "split": split}), flush=True)
        path = out / filename
        assert sha(path) == exports[split]["sha256"]
        with pa.memory_map(str(path), "r") as f:
            schema = pa.ipc.open_stream(f).schema
        columns = [i for i, field in enumerate(schema) if field.name != "radar_iq"]
        order = []
        with pa.memory_map(str(path), "r") as f:
            reader = pa.ipc.open_stream(
                f, options=pa.ipc.IpcReadOptions(included_fields=columns)
            )
            for batch in reader:
                for row in batch.to_pylist():
                    sid = row["sample_id"]
                    assert sid not in actual
                    actual.add(sid)
                    order.append(sid)
                    item = expected[sid]
                    r = json.loads(item["record_json"])
                    ev = json.loads(row["facts_json"])
                    assert (
                        row["record_json"] == item["record_json"]
                        and row["answer_mask_png"] == item["answer_mask_png"]
                    )
                    assert (
                        row["question"] == r["question"]
                        and row["answer"] == r["answer"]
                    )
                    assert row["split"] == r["split"] == ev["split"] == split
                    assert (
                        row["frame_uid"] == r["frame_uid"]
                        and row["subtask"] == r["subtask"]
                    )
                    if split != "train":
                        assert ev["grt_pretraining_roles"] == ["test"]
                    frames[split].add(r["frame_uid"])
                    places[split].add((r["scene"], r["place"]))
                    counts[split + "/" + r["subtask"]] += 1
        assert order == [r["sample_id"] for r in chosen if r["split"] == split]
    assert actual == set(expected)
    for a in FILES:
        for b in FILES:
            if a != b:
                assert not frames[a] & frames[b] and not places[a] & places[b]
    hashes = {
        r["frame_uid"]: r["radar_sha256"]
        for r in pq.read_table(source / "manifests/frame_hashes.parquet").to_pylist()
    }
    for split, filename in FILES.items():
        rows = [row for row in chosen if row["split"] == split]
        examples.extend(check_payload_examples(out / filename, rows, hashes))
    return {
        "status": "passed",
        "revision": REVISION,
        "instructions_checked": len(actual),
        "task_counts": dict(counts),
        "unique_frames": {s: len(v) for s, v in frames.items()},
        "source_records_options_iq_masks_and_ids_unchanged": True,
        "all_selected_validation_samples_retained": True,
        "geographic_groups_disjoint": True,
        "test_and_benchmark_not_in_grt_training": True,
        "sampling_without_replacement": True,
        "reader_examples": examples,
        "formal_release_ready": False,
        "checked_at": time.time(),
    }


def run(source, out, sampling, plan_only=False):
    assert source.resolve() != out.resolve() and not out.resolve().is_relative_to(
        source.resolve()
    )
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (out / "delivery.json").exists():
            d = read(out / "delivery.json")
            validate_plan(
                read(out / "reports/sampling_plan.json"), sampling, identity(source)
            )
            assert (
                d["revision"] == REVISION
                and sha(out / "verification.json") == d["verification_sha256"]
            )
            print("ALREADY_COMPLETE " + dump(d))
            return
        chosen, plan = prepare(source, out, sampling)
        if plan_only:
            return

        def stat(path):
            info = path.stat()
            return info.st_ino, info.st_size, info.st_mtime_ns

        original_stats = {s: stat(source / (s + ".arrow")) for s in FILES}
        parent_report = read(source / "dataset_report.json")
        exports = {}
        save(
            out / "status.json",
            {"stage": "exporting", "pid": os.getpid(), "updated": time.time()},
        )
        for split, filename in FILES.items():
            print(dump({"stage": "exporting", "split": split}), flush=True)
            receipt = out / "reports" / ("export_" + split + ".json")
            if receipt.exists():
                exports[split] = read(receipt)
                assert (
                    exports[split]["source_sha256"]
                    == parent_report["files"][split]["sha256"]
                )
                continue
            wanted = {r["sample_id"] for r in chosen if r["split"] == split}
            exports[split], order = filter_arrow(
                source / (split + ".arrow"),
                out / filename,
                wanted,
                parent_report["files"][split]["sha256"],
            )
            assert order == [r["sample_id"] for r in chosen if r["split"] == split]
            save(receipt, exports[split])
        verified = verify(source, out, chosen, exports)
        assert identity(source) == plan["source_identity"]
        assert {s: stat(source / (s + ".arrow")) for s in FILES} == original_stats
        print(dump({"stage": "packaging"}), flush=True)
        used = {r["frame_uid"] for r in chosen}
        for name in ("selected_frames.parquet", "frame_hashes.parquet"):
            table = pq.read_table(source / "manifests" / name)
            selected = [r for r in table.to_pylist() if r["frame_uid"] in used]
            assert {r["frame_uid"] for r in selected} == used
            pq.write_table(
                pa.Table.from_pylist(selected, schema=table.schema),
                out / "manifests" / name,
                compression="zstd",
            )
        for name in ("evidence", "masks", "farthest_masks"):
            dest = out / name
            if dest.is_symlink():
                assert dest.resolve() == (source / name).resolve()
            else:
                dest.symlink_to(
                    os.path.relpath(source / name, out), target_is_directory=True
                )
        (out / "annotations").mkdir(exist_ok=True)
        for split, filename in FILES.items():
            with (out / "annotations" / filename.replace(".arrow", ".jsonl")).open(
                "w"
            ) as f:
                for item in chosen:
                    if item["split"] == split:
                        f.write(item["record_json"] + "\n")
        report = {
            "status": "constructed_auto_checked",
            "revision": REVISION,
            "source_dataset": str(source),
            "tasks": list(TASKS),
            "files": exports,
            "task_counts": verified["task_counts"],
            "unique_frames": verified["unique_frames"],
            "validation_file": "val.arrow",
            "validation_embedded_split": "test",
            "formal_release_ready": False,
        }
        save(out / "dataset_report.json", report)
        save(out / "verification.json", verified)
        config = {
            "format": "grt-instruction-v4",
            "revision": REVISION,
            "root": str(out),
            "source_dataset": str(source),
            "train": "train.arrow",
            "validation": "val.arrow",
            "benchmark": "benchmark.arrow",
            "train_split": "train",
            "validation_split": "test",
            "benchmark_split": "benchmark",
            "tasks": list(TASKS),
            **asdict(sampling),
            "validation_policy": "all parent test samples for retained tasks",
            "checkpoint_selection": "validation may be used for model selection; reserve benchmark for final evaluation",
            "model_inputs": ["embedded raw radar_iq", "question"],
            "labels": "inherited automatically checked independent reference masks and LiDAR distance proxies",
            "formal_release_ready": False,
        }
        save(out / "dataset_config.json", config)
        delivery = {
            "status": "verified_auto_checked",
            "revision": REVISION,
            "instructions": len(chosen),
            "split_counts": {s: exports[s]["instructions"] for s in FILES},
            "unique_frames": verified["unique_frames"],
            "source_dataset_unchanged": True,
            "final_manifest_sha256": sha(out / "manifests/final_instructions.parquet"),
            "verification_sha256": sha(out / "verification.json"),
            "formal_release_ready": False,
            "created": time.time(),
        }
        save(out / "delivery.json", delivery)
        save(out / "status.json", {"stage": "complete", "updated": time.time()})
        print("SUBSET_COMPLETE " + dump(delivery), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--train-per-task",
        type=int,
        required=True,
        help="Training rows per task (positive multiple of four)",
    )
    parser.add_argument(
        "--benchmark-per-task",
        type=int,
        required=True,
        help="Benchmark rows per task (positive multiple of four)",
    )
    parser.add_argument(
        "--seed", type=int, required=True, help="Deterministic sampling seed"
    )
    parser.add_argument(
        "--sampling-policy",
        type=Path,
        required=True,
        help="JSON file with the existence fraction, distance bins and stratum weights",
    )
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    try:
        policy = SamplingPolicy.from_config(read(args.sampling_policy))
        sampling = Sampling(
            args.train_per_task, args.benchmark_per_task, args.seed, policy
        )
        run(args.source.resolve(), args.output.resolve(), sampling, args.plan_only)
    except (ValueError, OSError) as error:
        parser.error(str(error))
