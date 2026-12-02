"""Exercise calibration sampling on synthetic points and stationary stops."""

import json
import sys
from types import SimpleNamespace

import numpy as np

from radarinstruct.data_construction.rqa import calibrate_camera_lidar as calibration


def test_point_caps_seed_and_input_masks():
    good = np.ones(96, dtype=bool)
    good[::9] = False
    even = np.arange(len(good)) % 2 == 0
    caps = dict(max_intensity_points=7, max_geometry_points=11, max_cloud_points=24)
    first = calibration.sample_points(good, even, ~even, seed=3, **caps)
    again = calibration.sample_points(good, even, ~even, seed=3, **caps)
    other = calibration.sample_points(good, even, ~even, seed=4, **caps)
    for a, b in zip(first, again):
        np.testing.assert_array_equal(a, b)
    points, labels, cloud = first
    assert len(set(points)) == 18 and len(set(cloud)) == 24
    assert good[points].all() and good[cloud].all()
    assert even[points[labels == 0]].all() and (~even[points[labels == 1]]).all()
    assert np.bincount(labels).tolist() == [7, 11]
    assert not np.array_equal(points, other[0])


def test_prepare_cli_uses_frame_limit_and_records_point_limits(tmp_path, monkeypatch):
    roles = tmp_path / "roles.json"
    intrinsics = tmp_path / "intrinsics.json"
    roles.write_text(json.dumps({"seq": "fit"}))
    intrinsics.write_text("{}")
    monkeypatch.setattr(
        calibration,
        "motion_stops",
        lambda *args: [{"lidar_index": i} for i in range(7)],
    )
    calls = []

    def extract(root, sequence, stop, intr, cache, role, **options):
        calls.append((stop["lidar_index"], options))
        return {"intensity_edge_points": 1, "geometry_edge_points": 1}

    monkeypatch.setattr(calibration, "extract_frame", extract)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "calibration",
            "prepare",
            "--root",
            str(tmp_path),
            "--work",
            str(tmp_path / "out"),
            "--intrinsics",
            str(intrinsics),
            "--sequences",
            str(roles),
            "--seed",
            "2",
            "--max-frames-per-sequence",
            "3",
            "--max-intensity-points",
            "90",
            "--max-geometry-points",
            "50",
            "--max-cloud-points",
            "39",
        ],
    )
    calibration.main()
    limits = {
        "max_intensity_points": 90,
        "max_geometry_points": 50,
        "max_cloud_points": 39,
    }
    assert calls == [(i, {**limits, "seed": 2 + i}) for i in (0, 3, 6)]
    manifest = json.loads((tmp_path / "out/manifest.json").read_text())
    assert manifest["sampling"] == {**limits, "seed": 2, "max_frames_per_sequence": 3}


def test_fit_reuses_seed_and_limits_previews(tmp_path, monkeypatch):
    work, output = tmp_path / "cache", tmp_path / "out"
    work.mkdir()
    (work / "manifest.json").write_text("{}")
    sample = [{"frame_id": str(i)} for i in range(9)]
    monkeypatch.setattr(
        calibration, "load_frames", lambda *args: ({"intrinsics": {}}, sample)
    )
    monkeypatch.setattr(
        calibration,
        "least_squares",
        lambda fn, start, **kw: SimpleNamespace(
            x=start, cost=1.0, success=True, nfev=1, optimality=0.0
        ),
    )
    previews = []
    monkeypatch.setattr(
        calibration, "overlay", lambda frame, *args: previews.append(frame["frame_id"])
    )

    def starts(seed):
        previews.clear()
        args = SimpleNamespace(
            work=work,
            output=output,
            starts=2,
            seed=seed,
            preview_frames=1,
            max_evaluations=8,
        )
        calibration.fit(args)
        result = json.loads((output / "fit_result.json").read_text())
        assert result["seed"] == seed and result["starts"] == len(result["trials"]) == 2
        assert previews == ["0", "0"]
        return result["trials"][1]["start"]

    original = starts(2)
    assert original == starts(2)
    assert original != starts(5)
