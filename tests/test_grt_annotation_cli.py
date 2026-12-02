import json

import numpy as np
import pytest
from PIL import Image

from radarinstruct.data_construction.grt_instructions.__main__ import run
from test_grt_instruction_tasks import scene

OPTIONS = {"seed": 71, "max_semantic_combinations": 0}


def frame_manifest(folder):
    truth, _, facts, masks = scene()
    pred = truth.copy()
    pred[80, 24] = 1
    np.save(folder / "prediction.npy", pred)
    np.savez_compressed(folder / "masks.npz", semantic=truth, **masks)
    identity = {
        "frame_uid": "frame1",
        "sequence": "demo",
        "radar_index": 0,
        "camera_index": 0,
    }
    facts.update(identity, radar_max_range_m=20.0)
    facts["sync"]["camera_lidar_gap_ms"] = 0
    for o in facts["instances"]:
        o.update(sam_score=0.95, semantic_agreement=1.0)
    (folder / "facts.json").write_text(json.dumps(facts))
    manifest = folder / "manifest.jsonl"
    row = {
        **identity,
        "split": "train",
        "prediction": "prediction.npy",
        "masks": "masks.npz",
        "facts": "facts.json",
    }
    manifest.write_text(json.dumps(row) + "\n")
    return manifest


def test_pipeline_builds_all_eight_task_candidates_and_valid_mask(tmp_path):
    manifest = frame_manifest(tmp_path)
    # Add a third semantic class, so a two-class union is smaller than 95% of the image.
    with np.load(tmp_path / "masks.npz") as archive:
        arrays = dict(archive)
    arrays["semantic"][:48] = 6
    np.savez(tmp_path / "masks.npz", **arrays)
    pred = np.load(tmp_path / "prediction.npy")
    pred[:48] = 6
    np.save(tmp_path / "prediction.npy", pred)

    target = tmp_path / "out"
    result = run(manifest, target, **OPTIONS)
    records = [
        json.loads(line)
        for line in (target / "instructions.jsonl").read_text().splitlines()
    ]
    assert result["frames"] == 1 and result["instructions"] == len(records)
    assert len({r["subtask"] for r in records}) == 8
    farthest = next(r for r in records if r["predicate"]["op"] == "farthest")
    assert any(r["sample_id"] == farthest["paired_nearest_sample_id"] for r in records)
    np.testing.assert_array_equal(
        np.asarray(Image.open(target / farthest["mask_ref"])) > 0, arrays["vehicle_2"]
    )
    assert all((target / r["evidence_ref"]).exists() for r in records)
    with pytest.raises(FileExistsError):
        run(manifest, target, **OPTIONS)


def test_mismatched_frame_ids_leave_no_partial_release(tmp_path):
    manifest = frame_manifest(tmp_path)
    row = json.loads(manifest.read_text())
    manifest.write_text(json.dumps({**row, "camera_index": 12}))
    with pytest.raises(ValueError, match="line 1.*camera_index"):
        run(manifest, tmp_path / "out", **OPTIONS)
    assert not (tmp_path / "out").exists()


def test_prediction_pool_checks_camera_alignment(tmp_path):
    h5py = pytest.importorskip("h5py")
    manifest = frame_manifest(tmp_path)
    row = json.loads(manifest.read_text())
    del row["prediction"]
    manifest.write_text(json.dumps(row))
    sequences = tmp_path / "pool" / "sequences"
    sequences.mkdir(parents=True)
    with h5py.File(sequences / "demo.h5", "w") as h:
        h.create_dataset("status", data=[1])
        h.create_dataset("eligible_classes", data=np.ones((1, 8), bool))
        h.create_dataset("camera_index", data=[0])
        h.create_dataset("prediction", data=np.load(tmp_path / "prediction.npy")[None])
    assert (
        run(manifest, tmp_path / "valid", sequences.parent, **OPTIONS)["instructions"]
        > 0
    )
    with h5py.File(sequences / "demo.h5", "r+") as h:
        h["eligible_classes"][0] = np.zeros(8, bool)
    assert (
        run(manifest, tmp_path / "excluded", sequences.parent, **OPTIONS)[
            "instructions"
        ]
        == 0
    )
    with h5py.File(sequences / "demo.h5", "r+") as h:
        h["camera_index"][0] = 1
    with pytest.raises(ValueError, match="aligned prediction"):
        run(manifest, tmp_path / "invalid", sequences.parent, **OPTIONS)
    assert not (tmp_path / "invalid").exists()
