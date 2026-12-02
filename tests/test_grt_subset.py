"""Subset quotas, option-block integrity, paired extremes and lossless exports."""

from collections import Counter
import importlib.util
from pathlib import Path

import pyarrow as pa
import pytest

from radarinstruct.data_construction.grt_instructions.subset import (
    TASKS,
    Sampling,
    SamplingPolicy,
    allocate,
    stratified,
    existence,
    distance_blocks,
    distance_pairs,
    distance_referring,
)
from radarinstruct.data_construction.grt_instructions.build import (
    export_schema,
    sha,
    dump,
)


def policy(**changes):
    config = {
        "existence_positive_fraction": 0.65,
        "distance_bin_edges_m": [2.2, 5.6],
        "distance_stratum_weights": dict.fromkeys(
            ("class", "scene", "place", "sequence", "range"), 1
        ),
    }
    return SamplingPolicy.from_config({**config, **changes})


def record(i, cid=7, **extra):
    return {
        "sample_id": str(i),
        "frame_uid": str(i),
        "class_ids": [cid],
        "split": "train",
        "scene": "outdoor",
        "place": "p",
        "sequence": "outdoor/p",
        "predicate": {"op": "semantic"},
        **extra,
    }


def frames(rows):
    return {r["frame_uid"]: {"radar_time": float(i)} for i, r in enumerate(rows)}


def test_capacity_balance_preserves_rare_strata_and_respects_lower_bounds():
    assert allocate({"a": 2, "b": 100, "c": 100}, 12, seed=3) == {
        "a": 2,
        "b": 5,
        "c": 5,
    }
    q = allocate({"a": 6, "b": 10}, 12, {"a": 6}, seed=3)
    assert q == {"a": 6, "b": 6}
    with pytest.raises(ValueError):
        allocate({"a": 2}, 3, seed=3)


def test_stratified_selection_covers_time_without_replacement():
    rows = [record(i) for i in range(100)]
    chosen = stratified(rows, 10, frames(rows), seed=3)
    assert [int(r["sample_id"]) for r in chosen] == list(range(5, 100, 10))
    assert len({r["sample_id"] for r in chosen}) == 10


def test_existence_preserves_scarce_positives_and_balances_letters():
    rows = []
    for a, positive in [("A", 3), ("B", 2)]:
        for i in range(10):
            rows.append(
                record(
                    a + str(i),
                    answer=a,
                    correct_value="存在" if i < positive else "不存在",
                )
            )
    chosen = existence(rows, 12, frames(rows), seed=3, positive_fraction=0.65)
    assert Counter(r["answer"] for r in chosen) == {"A": 6, "B": 6}
    assert Counter(r["correct_value"] for r in chosen) == {"存在": 5, "不存在": 7}


def test_distance_choice_groups_are_kept_whole_and_protect_pedestrians():
    rows = []
    for group in range(4):
        for j, a in enumerate("ABCD"):
            rows.append(
                record(
                    f"{group}-{a}",
                    cid=4 if group == 3 and j == 0 else 7,
                    answer=a,
                    correct_value=f"{2 + j * 2}.0 m",
                    options=[
                        {"key": k, "text": f"{2 + i * 2}.0 m"}
                        for i, k in enumerate("ABCD")
                    ],
                    distance_choice_revision={"group_id": str(group), "role": "core"},
                )
            )
    chosen = distance_blocks(rows, 8, seed=3, policy=policy())
    counts = Counter(r["distance_choice_revision"]["group_id"] for r in chosen)
    assert len(counts) == 2 and set(counts.values()) == {4} and counts["3"] == 4
    assert Counter(r["answer"] for r in chosen) == dict.fromkeys("ABCD", 2)


def test_distance_extremes_keep_pairs_in_same_frame():
    rows = []
    for i in range(6):
        near = record(
            str(i) + "n",
            cid=4 if i == 0 else 7,
            frame_uid=str(i),
            predicate={"op": "nearest"},
            target_ids=["near"],
        )
        far = {
            **near,
            "sample_id": str(i) + "f",
            "predicate": {"op": "farthest"},
            "target_ids": ["far"],
            "paired_nearest_sample_id": near["sample_id"],
        }
        rows.extend([near, far])
    chosen = distance_pairs(rows, 8, frames(rows), seed=3)
    ids = {r["sample_id"] for r in chosen}
    assert Counter(r["predicate"]["op"] for r in chosen) == {
        "nearest": 4,
        "farthest": 4,
    }
    assert {"0n", "0f"} <= ids
    assert all(
        r["paired_nearest_sample_id"] in ids
        for r in chosen
        if r["predicate"]["op"] == "farthest"
    )


def test_distance_referring_assigns_one_balanced_query_per_frame():
    rows = []
    for i in range(25):
        for threshold in (3, 5, 10):
            rows.append(
                record(
                    f"{i}-{threshold}",
                    cid=4 if i == 0 else 7,
                    frame_uid=str(i),
                    predicate={
                        "op": "instance_distance",
                        "condition": {"op": "lt", "threshold": threshold},
                    },
                )
            )
    chosen = distance_referring(rows, 20, frames(rows), seed=3)
    assert len(chosen) == len({r["frame_uid"] for r in chosen}) == 20
    assert any(r["class_ids"] == [4] for r in chosen)
    counts = Counter(r["predicate"]["condition"]["threshold"] for r in chosen)
    assert sorted(counts.values()) == [6, 7, 7]


def script():
    path = Path(__file__).resolve().parents[1] / "scripts/build_grt_qa2_8tasks.py"
    spec = importlib.util.spec_from_file_location("subset_script_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_arrow_filter_keeps_iq_masks_choices_ids_and_test_split_exactly(tmp_path):
    m = script()
    source = tmp_path / "test.arrow"
    target = tmp_path / "val.arrow"
    schema = export_schema(
        {
            "version": "grt-instruction-v4",
            "distance_label_policy": "proxy",
            "benchmark_scope": "heldout",
        }
    )
    rows = []
    for i in range(5):
        rows.append(
            {
                "sample_id": str(i),
                "frame_uid": "frame" + str(i),
                "split": "test",
                "question": "question " + str(i),
                "answer": "B",
                "correct_option": "B",
                "options_json": '["a","b"]',
                "record_json": dump({"id": i}),
                "radar_iq": bytes([i]) * 100,
                "answer_mask_png": bytes([4 - i]) * 40,
            }
        )
    table = pa.Table.from_pylist(rows, schema=schema)
    with (
        source.open("wb") as f,
        pa.ipc.new_stream(
            f, schema, options=pa.ipc.IpcWriteOptions(compression="zstd")
        ) as writer,
    ):
        writer.write_table(table, max_chunksize=2)
    before = source.read_bytes()
    receipt, order = m.filter_arrow(source, target, {"0", "2", "3"}, sha(source))
    assert (
        order == ["0", "2", "3"]
        and receipt["verbatim_batches"] == 1
        and receipt["roundtrip_verified_partial_batches"] == 1
    )
    assert receipt["sha256"] == sha(target) and source.read_bytes() == before
    with pa.memory_map(str(target), "r") as f:
        actual = pa.ipc.open_stream(f).read_all()
    assert actual.equals(table.take(pa.array([0, 2, 3])))


def test_wrong_parent_checksum_never_publishes_subset_arrow(tmp_path):
    m = script()
    source = tmp_path / "source.arrow"
    target = tmp_path / "target.arrow"
    schema = pa.schema([("sample_id", pa.string())])
    with source.open("wb") as f, pa.ipc.new_stream(f, schema) as writer:
        writer.write_batch(
            pa.RecordBatch.from_pylist([{"sample_id": "a"}], schema=schema)
        )
    with pytest.raises(AssertionError):
        m.filter_arrow(source, target, {"a"}, "bad")
    assert not target.exists()


@pytest.mark.parametrize("args", [(0, 4, 0), (4, -4, 1), (4, 6, 2), (4, 4, 0.5)])
def test_sampling_rejects_invalid_parameters(args):
    with pytest.raises(ValueError):
        Sampling(*args, sampling_policy=policy())


def test_seed_controls_ties_independently_between_runs():
    # Equal timestamps and capacities leave only the sample ID hash to break ties.
    rows = [record(i) for i in range(24)]
    evidence = {r["frame_uid"]: {"radar_time": 0} for r in rows}

    def sample(seed):
        return [r["sample_id"] for r in stratified(rows, 8, evidence, seed=seed)]

    first = sample(1)
    assert first != sample(2)
    assert first == sample(1)


def parent_records():
    options = [{"key": a, "text": f"{2 * i + 2}.0 m"} for i, a in enumerate("ABCD")]
    for split in ("train", "benchmark", "test"):
        for task in TASKS:
            for i in range(12):
                # Pin the two reasoning questions to the same synthetic frame.
                stem = f"{split}-{task}-"
                sid = stem + str(i)
                frame_uid = stem + str(i // 2) if task == "distance_reasoning" else sid
                r = record(
                    sid,
                    subtask=task,
                    frame_uid=frame_uid,
                    split=split,
                    task="radar_qa" if task in TASKS[:3] else "segmentation",
                )
                if task == "existence":
                    r.update(
                        answer="AB"[i % 2],
                        correct_value="存在" if i % 4 < 2 else "不存在",
                    )
                elif task == "direction_qa":
                    r.update(answer="ABCD"[i % 4], correct_value="道路")
                elif task == "distance_qa":
                    a = options[i % 4]
                    r.update(
                        options=options,
                        correct_value=a["text"],
                        answer=a["key"],
                        correct_option=a["key"],
                        distance_choice_revision={
                            "group_id": f"group-{i // 4}",
                            "role": "core",
                        },
                    )
                elif task == "distance_reasoning":
                    op = "farthest" if i % 2 else "nearest"
                    r.update(predicate={"op": op}, target_ids=[op])
                    if op == "farthest":
                        r["paired_nearest_sample_id"] = stem + str(i - 1)
                elif task == "distance_referring":
                    r["predicate"] = {
                        "op": "instance_distance",
                        "condition": {"op": "lt", "threshold": 3},
                    }
                yield r


def test_plan_and_resume_check_explicit_quotas_and_seed(tmp_path):
    import json
    import pyarrow.parquet as pq
    from radarinstruct.data_construction.grt_instructions.build import save, table

    mod = script()
    source, output = tmp_path / "source", tmp_path / "subset"
    rows = list(parent_records())
    manifest = source / "manifests/final_instructions.parquet"
    table(
        manifest,
        [
            {
                **{k: r[k] for k in ("sample_id", "split", "subtask", "frame_uid")},
                "record_json": dump(r),
            }
            for r in rows
        ],
    )
    frame_rows = {
        r["frame_uid"]: {
            "frame_uid": r["frame_uid"],
            "sequence": r["sequence"],
            "radar_time": float(i),
        }
        for i, r in enumerate(rows)
    }
    table(source / "manifests/selected_frames.parquet", list(frame_rows.values()))
    table(
        source / "manifests/frame_hashes.parquet",
        [{"frame_uid": u} for u in frame_rows],
    )
    save(source / "verification.json", {"status": "passed"})
    save(source / "dataset_report.json", {})
    save(
        source / "delivery.json",
        {
            "distance_reasoning_revision": "nearest-farthest-v1",
            "final_manifest_sha256": sha(manifest),
            "verification_sha256": sha(source / "verification.json"),
        },
    )
    sampling = Sampling(4, 8, 1, policy())
    mod.run(source, output, sampling, plan_only=True)
    target = output / "manifests/final_instructions.parquet"
    first = sha(target)
    selected = pq.read_table(target).to_pylist()
    totals = Counter((r["split"], r["subtask"]) for r in selected)
    for task in TASKS:
        assert totals["train", task] == 4 and totals["benchmark", task] == 8
        assert totals["test", task] == 12
    plan = json.loads((output / "reports/sampling_plan.json").read_text())
    assert [plan[k] for k in ("train_per_task", "benchmark_per_task", "seed")] == [
        4,
        8,
        1,
    ]
    assert (
        plan["sampling_policy"]["distance_bin_edges_m"]
        == sampling.sampling_policy.distance_bin_edges_m
    )
    mod.run(source, output, sampling, plan_only=True)
    assert sha(target) == first
    for changed in (
        Sampling(8, 8, 1, policy()),
        Sampling(4, 4, 1, policy()),
        Sampling(4, 8, 2, policy()),
        Sampling(4, 8, 1, policy(existence_positive_fraction=0.8)),
        Sampling(4, 8, 1, policy(distance_bin_edges_m=[])),
        Sampling(
            4,
            8,
            1,
            policy(
                distance_stratum_weights=dict.fromkeys(
                    ("class", "scene", "place", "sequence", "range"), 2
                )
            ),
        ),
    ):
        with pytest.raises(ValueError, match="Sampling parameters"):
            mod.run(source, output, changed, plan_only=True)
    # The completed-output fast path must check the original plan too.
    save(output / "delivery.json", {})
    with pytest.raises(ValueError, match="Sampling parameters"):
        mod.run(source, output, Sampling(8, 8, 1, policy()))
    assert sha(target) == first


@pytest.mark.parametrize(
    "changes",
    [
        {"existence_positive_fraction": None},
        {"existence_positive_fraction": 1.2},
        {"distance_bin_edges_m": [6, 2]},
        {"distance_bin_edges_m": [2, 2]},
        {"distance_bin_edges_m": [float("nan")]},
        {"distance_stratum_weights": {"range": 1}},
        {
            "distance_stratum_weights": dict.fromkeys(
                ("class", "scene", "place", "sequence", "range"), -1
            )
        },
        {"unexpected": 1},
    ],
)
def test_invalid_sampling_policy_is_rejected(changes):
    with pytest.raises(ValueError):
        policy(**changes)


def test_existence_follows_target_positive_fraction_with_equal_letter_counts():
    rows = [
        record(f"{a}{i}", answer=a, correct_value="存在" if i < 6 else "不存在")
        for a in "AB"
        for i in range(12)
    ]
    for fraction, expected in ((0, 0), (0.26, 2), (0.76, 6), (1, 8)):
        selected = existence(rows, 8, frames(rows), seed=3, positive_fraction=fraction)
        assert sum(r["correct_value"] == "存在" for r in selected) == expected
        assert Counter(r["answer"] for r in selected) == {"A": 4, "B": 4}


def test_distance_block_selection_uses_configured_distance_bins_and_weights():
    rows = []
    for name, scene, low in [
        ("a", "outdoor", 10),
        ("b", "outdoor", 60),
        ("c", "bike", 10),
    ]:
        opts = [{"key": a, "text": f"{low + 2 * i}.0 m"} for i, a in enumerate("ABCD")]
        for opt in opts:
            rows.append(
                record(
                    name + opt["key"],
                    scene=scene,
                    answer=opt["key"],
                    correct_value=opt["text"],
                    options=opts,
                    distance_choice_revision={"group_id": name, "role": "core"},
                )
            )

    def groups(feature, edges):
        weights = dict.fromkeys(("class", "scene", "place", "sequence", "range"), 0)
        weights[feature] = 1
        selected = distance_blocks(
            rows,
            8,
            seed=6,
            policy=policy(distance_stratum_weights=weights, distance_bin_edges_m=edges),
        )
        return {r["distance_choice_revision"]["group_id"] for r in selected}

    assert "b" in groups("range", [40])
    assert "b" not in groups("range", [])
    assert "c" in groups("scene", [40])
    assert groups("scene", [40]) != groups("range", [40])
