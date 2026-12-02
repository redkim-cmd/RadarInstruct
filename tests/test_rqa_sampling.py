"""Sampling choices affect manifests and leave historical outputs readable."""

import json
import lzma
import re
from pathlib import Path

import numpy as np
import pytest

from radarinstruct.data_construction.rqa import (
    build_distance_candidates,
    build_rqa_v2,
    export_approved_arrow_v1,
    filter_indirect_observations,
    inventory,
    publish_frame_exclusions,
)
from radarinstruct.data_construction.rqa.common import atomic_json, atomic_jsonl, rows
from radarinstruct.data_construction.rqa.sampling import manifest_path

CONFIG = Path(__file__).resolve().parents[1] / "configs/rqa"


def template(name):
    return json.loads((CONFIG / f"{name}.json").read_text())


def raw_sequence(root):
    seq = root / "outdoor/example"
    times = np.arange(0, 4.25, 0.25, dtype="<f8")
    count = len(times)
    semantic = lzma.compress(np.zeros((160, 160), dtype=np.uint8).tobytes())
    for sensor, stream, blob in (
        ("_camera", "segment", semantic),
        ("lidar", "rng", b"x"),
    ):
        folder = seq / sensor
        folder.mkdir(parents=True)
        times.tofile(folder / "ts")
        (folder / stream).write_bytes(blob * count)
        (np.arange(count + 1, dtype="<i8") * len(blob)).tofile(folder / (stream + "_i"))
    radar = seq / "radar"
    atomic_json(radar / "radar.json", {"doppler_resolution": 1.0})
    atomic_json(radar / "meta.json", {"iq": {"shape": [1]}})
    times.tofile(radar / "ts")
    np.ones(count, dtype="u1").tofile(radar / "valid")
    np.zeros(count, dtype="<i2").tofile(radar / "iq")
    for sensor in ("_radar", "_lidar"):
        folder = seq / sensor
        folder.mkdir()
        np.savez(
            folder / "pose.npz",
            mask=np.ones(count, bool),
            t=times,
            rot=np.broadcast_to(np.eye(3), (count, 3, 3)),
            vel=np.zeros((count, 3)),
        )


def test_budget_rate_and_verification_fraction_reach_their_outputs(tmp_path):
    raw = tmp_path / "raw"
    raw_sequence(raw)
    cfg = dict(
        template("inventory"),
        root=str(raw),
        sample_hz=2.0,
        seed=13,
        pilot_frames_by_scene={"outdoor": 2},
        semantic_checks_per_sequence=2,
        splits={"train": {"outdoor": ["example"]}},
    )
    for hz, expected in ((0.5, 2), (2.0, 8)):
        prior = tmp_path / f"inventory-{hz}"
        inventory.run(dict(cfg, sample_hz=hz, output=str(prior)))
        assert len(list(rows(prior / "manifests/candidates.jsonl"))) == expected
        assert len(list(rows(prior / "manifests/pilot_frames.jsonl"))) == 2

    cal = tmp_path / "calibration.json"
    atomic_json(cal, {})
    out = tmp_path / "distance"
    screen = tmp_path / "screen"
    d = dict(
        template("distance"),
        root=str(raw),
        output=str(out),
        existing_output=str(prior),
        index_path=str(out / "index.sqlite3"),
        calibration_path=str(cal),
        target_frames=5,
        bootstrap_sequences_per_scene=0,
        screen_pilot_per_sequence=2,
        verification_seed=23,
        verification_neighbor_frames=0,
        verification_full_scenes=[],
    )
    build_distance_candidates.prepare(d)
    selected = list(rows(out / "manifests/selected_frames.jsonl"))
    assert len({r["frame_uid"] for r in selected}) == 5
    filter_indirect_observations.prepare(d, screen)
    assert len(list(rows(screen / "pilot_manifest.jsonl"))) == 2
    atomic_jsonl(
        screen / "screen/screen_worker_0.jsonl",
        [dict(row, label="CLEAR", parse_valid=True) for row in selected],
    )
    assert (
        publish_frame_exclusions.prepare_verify(
            screen, dict(d, verification_control_fraction=0)
        )
        == 0
    )
    (screen / "verify_manifest.jsonl").unlink()
    assert publish_frame_exclusions.prepare_verify(
        screen, dict(d, verification_control_fraction=1)
    ) == len(selected)


@pytest.mark.parametrize(
    "field,value",
    [("seed", None), ("max_per_frame", 0), ("existence_positive_fraction", -1)],
)
def test_rqa_requires_explicit_valid_parameters(field, value):
    cfg = dict(
        template("rqa"),
        seed=17,
        max_per_frame=3,
        max_candidates_per_template=2,
        max_relation_instances=9,
        existence_positive_fraction=0.25,
    )
    cfg["quota"] = {
        split: dict.fromkeys(tasks, 1) for split, tasks in cfg["quota"].items()
    }
    build_rqa_v2.validate_sampling(cfg)
    cfg[field] = value
    with pytest.raises(ValueError, match=re.escape(field)):
        build_rqa_v2.validate_sampling(cfg)


def test_arrow_plan_requires_all_sampling_options_before_creating_output(tmp_path):
    with pytest.raises(ValueError, match="train-quota"):
        export_approved_arrow_v1.plan({}, tmp_path / "destination", 17, None, 2)
    assert not (tmp_path / "destination").exists()


def test_historical_manifest_resolution_is_unambiguous(tmp_path):
    old = tmp_path / "candidates_8_2hz.jsonl"
    old.touch()
    assert manifest_path(tmp_path, "selected_frames.jsonl") == old
    (tmp_path / "candidates_4_3hz.jsonl").touch()
    with pytest.raises(ValueError, match="Multiple historical"):
        manifest_path(tmp_path, "selected_frames.jsonl")
    canonical = tmp_path / "selected_frames.jsonl"
    canonical.touch()
    assert manifest_path(tmp_path, canonical.name) == canonical


def test_rqa_limits_control_generated_records_and_freeze_the_config(tmp_path):
    from PIL import Image

    from radarinstruct.data_construction.rqa import (
        distance_review_common,
        validate_rqa_v2,
    )
    from radarinstruct.data_construction.rqa.common import sha256

    source = tmp_path / "reviewed"
    uid = "b" * 20
    meta = {
        "frame_uid": uid,
        "sequence": "outdoor/example",
        "scene": "outdoor",
        "place": "example",
        "split": "train",
        "radar_index": 0,
        "lidar_index": 0,
        "camera_index": 0,
        "radar_ref": "test/iq",
        "radar_spec_id": "test",
        "sync": {},
        "platform_motion": {},
        "radar_max_range_m": 10,
        "radar_quality": {"rms": 5, "saturation_fraction": 0},
        "instances": [],
    }
    frame = source / "frames" / uid[:2] / uid
    atomic_json(frame / "frame.json", meta)
    mask = np.ones((160, 160), dtype=np.uint8)
    mask[:, :80] = 2
    Image.fromarray(mask).save(frame / "semantic_160.png")
    atomic_json(source / "config/calibration.json", {})
    centre = [0, 0, 0]
    atomic_json(source / "config/build.json", {"radar_centre_in_os_sensor_m": centre})
    calibration = sha256(source / "config/calibration.json")
    atomic_json(
        frame / "automatic_distances_v3.json",
        {
            "distance_policy": distance_review_common.DISTANCE_POLICY,
            "calibration_sha256": calibration,
            "context_id": build_rqa_v2.digest(
                [distance_review_common.DISTANCE_POLICY, calibration, centre, []]
            ),
            "instances": {},
        },
    )
    atomic_jsonl(source / "manifests/candidates_eligible.jsonl", [meta])
    atomic_jsonl(source / "manifests/frame_exclusions_current.jsonl", [])
    with distance_review_common.connect(
        {"index_path": str(source / "index.sqlite3")}
    ) as db:
        distance_review_common.schema(db)
    cfg = dict(
        template("rqa"),
        seed=23,
        source_output=str(source),
        source_index_path=str(source / "index.sqlite3"),
        existence_positive_fraction=0.5,
        max_candidates_per_template=4,
        max_relation_instances=10,
    )
    cfg["quota"] = {
        split: dict.fromkeys(tasks, 0) for split, tasks in cfg["quota"].items()
    }
    cfg["quota"]["train"].update(semantic_single=1, semantic_multi=1)
    for limit in (1, 2):
        output = tmp_path / f"build-{limit}"
        run = dict(
            cfg,
            output=str(output),
            index_path=str(output / "index.sqlite3"),
            max_per_frame=limit,
        )
        manifest = build_rqa_v2.prepare(run)
        assert build_rqa_v2.worker(run, manifest, 0, 1) == {"prepared": 1}
        assert build_rqa_v2.generate(run, manifest)["instructions"] == limit
        validate_rqa_v2.run(run)
        report = json.loads((output / "reports/validation.json").read_text())
        assert report["status"] == "passed"
        with pytest.raises(ValueError, match="max_per_frame"):
            build_rqa_v2.prepare(dict(run, max_per_frame=limit + 1))


@pytest.mark.parametrize(
    "edges,overflow,field",
    [
        (None, 4, "distance_edges_m"),
        ([], 4, "distance_edges_m"),
        ([2.5, 2.5], 4, "distance_edges_m"),
        ([2.5, float("inf")], 4, "distance_edges_m"),
        ([7], 0, "target_count_overflow"),
    ],
)
def test_arrow_stratification_rejects_invalid_boundaries_before_writing(
    tmp_path, edges, overflow, field
):
    cfg = {
        "export_stratification": {
            "distance_edges_m": edges,
            "target_count_overflow": overflow,
        }
    }
    with pytest.raises(ValueError, match=field):
        export_approved_arrow_v1.plan(cfg, tmp_path / "destination", 13, 1, 1)
    assert not (tmp_path / "destination").exists()


def test_arrow_reselection_uses_new_strata_on_same_frozen_evidence(tmp_path):
    import sqlite3

    from radarinstruct.data_construction.rqa.common import sha256

    fact_file = tmp_path / "facts.json"
    atomic_json(
        fact_file,
        {
            "instances": [
                {"instance_id": "a", "distance_m": 2.5},
                {"instance_id": "b", "distance_m": 2.5},
            ]
        },
    )
    record = {
        "sample_id": "a",
        "frame_uid": "f",
        "split": "train",
        "task": "radar_qa",
        "subtask": "distance_qa",
        "predicate": {"class_id": 7},
        "template_id": "Q05",
        "scene": "outdoor",
        "sequence": "example",
        "radar_index": 0,
        "target_ids": ["a", "b"],
        "answer": "2.5 米。",
        "sample_sha256": "source",
        "provenance": {"facts_ref": str(fact_file)},
    }
    dbpath = tmp_path / "review.sqlite3"
    with sqlite3.connect(dbpath) as db:
        db.execute(
            "CREATE TABLE samples (sample_id,frame_uid,split,subtask,record,auto_status,review_status,revision,review_json)"
        )
        db.execute(
            "INSERT INTO samples VALUES (?,?,?,?,?,?,?,?,?)",
            (
                "a",
                "f",
                "train",
                "distance_qa",
                json.dumps(record),
                "passed",
                "pending",
                0,
                None,
            ),
        )
    cfg = dict(template("rqa"), index_path=str(dbpath))
    destination = tmp_path / "destination"
    previous_hash = None
    for reselect, edges, overflow, expected_range, expected_count in (
        (False, [1, 2.5, 9], 2, "[2.5,9)m", "2+"),
        (True, [2.75], 4, "<2.75m", "2"),
    ):
        cfg["export_stratification"] = {
            "distance_edges_m": edges,
            "target_count_overflow": overflow,
        }
        export_approved_arrow_v1.plan(
            cfg, destination, 13, 1, 1, reuse_snapshot=reselect
        )
        settings = json.loads((destination / "selection_report.json").read_text())[
            "export_stratification"
        ]
        assert settings == cfg["export_stratification"]
        row = next(rows(destination / "selection.jsonl"))["features"]
        assert row["answer_semantic"] == row["distance_bin"] == expected_range
        assert row["target_count"] == expected_count
        snapshot_hash = sha256(destination / "provenance/review_snapshot.sqlite3")
        if reselect:
            assert snapshot_hash == previous_hash
            assert (
                json.loads((destination / "provenance/build_config.json").read_text())
                == cfg
            )
        previous_hash = snapshot_hash
    assert export_approved_arrow_v1.distance_bin(2.75, [2.75]) == ">=2.75m"
