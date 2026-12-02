import json
from pathlib import Path

import h5py
import numpy as np
import pyarrow.parquet as pq
import pytest

from radarinstruct.data_construction.grt_instructions import build


def test_fully_excluded_sequence_does_not_stop_remaining_sequences(
    tmp_path, monkeypatch
):
    cfg = json.loads(
        (Path(__file__).parents[1] / "configs/grt/from_pool.json").read_text()
    )
    cfg.update(
        root=str(tmp_path / "raw"),
        output=str(tmp_path / "output"),
        pool=str(tmp_path / "pool"),
        seed=19,
        max_semantic_combinations=0,
        max_relation_instances=0,
        max_instructions_per_frame=3,
        minimum_frame_gap_s=0.25,
        known_bad_frame_buffer_s=0.5,
        evaluation_test_places={},
        per_task_limit=dict.fromkeys(build.SPLITS, 3),
    )
    build.validate_sampling(cfg)
    pool = Path(cfg["pool"])
    (pool / "sequences").mkdir(parents=True)
    inventory = []
    for name in ("outdoor/excluded", "outdoor/kept"):
        inventory.append(
            {
                "sequence": name,
                "candidate_source_eligible": True,
                "split": "train",
                "place": name.split("/")[1],
                "scene": "outdoor",
                "grt_pretraining_roles": [],
            }
        )
        radar = Path(cfg["root"]) / name / "radar"
        radar.mkdir(parents=True)
        np.array([0.0], dtype="<f8").tofile(radar / "ts")
        with h5py.File(
            pool / "sequences" / (name.replace("/", "__") + ".h5"), "w"
        ) as h:
            h["status"] = [1]
            h["eligible_frame"] = [True]
            h["eligible_classes"] = [[True] * 8]
            h["camera_index"] = [0]
            h["frame_miou"] = [1.0]
    build.save(
        pool / "inventory.json",
        {
            "sequences": inventory,
            "signature": "fixture",
            "weights_sha256": "fixture",
            "configuration": {"quality": {}},
        },
    )
    bad = {
        "frame_uid": build.uid("outdoor/excluded", 0),
        "sequence": "outdoor/excluded",
        "radar_index": 0,
    }
    monkeypatch.setattr(build, "freeze_sources", lambda cfg: ([], [bad]))
    build.scan(cfg)
    selected = pq.read_table(
        Path(cfg["output"]) / "manifests/selected_frames.parquet"
    ).to_pylist()
    assert [row["sequence"] for row in selected] == ["outdoor/kept"]


def test_bulk_template_requires_caller_sampling_parameters():
    cfg = json.loads(
        (Path(__file__).parents[1] / "configs/grt/from_pool.json").read_text()
    )
    with pytest.raises(ValueError, match="seed"):
        build.validate_sampling(cfg)


def test_frame_usage_cap_is_shared_across_tasks():
    from collections import Counter

    candidate = {
        "sample_id": "demo",
        "frame_uid": "f",
        "record": {
            "class_ids": [1],
            "task": "semantic_segmentation",
            "stratum": "s",
            "scene": "indoor",
            "source_tier": "whole_core",
        },
    }
    usage = Counter({"f": 2})
    assert not build.choose_balanced(
        [candidate], 1, usage, 17, max_instructions_per_frame=2, gap=0
    )
    assert build.choose_balanced(
        [candidate], 1, usage, 17, max_instructions_per_frame=3, gap=0
    ) == [candidate]
    assert build.choose_balanced(
        [candidate], 1, usage, 17, max_instructions_per_frame=0, gap=0
    ) == [candidate]
