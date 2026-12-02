"""Check independent masks and recompute selected LiDAR distance evidence."""

from functools import lru_cache
from pathlib import Path
import hashlib
import json

import cv2
import numpy as np

from ..rqa.calibrate_camera_lidar import ouster_xyz, destagger
from ..rqa.distance_review_common import membership
from .instance_quality import quality


@lru_cache(maxsize=512)
def file_sha(path, size, mtime_ns):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha(path):
    path = Path(path)
    s = path.stat()
    return file_sha(str(path), s.st_size, s.st_mtime_ns)


def check_reference(cfg, facts, masks, reader, numeric):
    folder = (
        Path(cfg["annotation_root"])
        / "frames"
        / facts["frame_uid"][:2]
        / facts["frame_uid"]
    )
    provenance = facts["annotation_provenance"]
    mode = provenance["mode"]
    cache = facts.get("annotation_cache_reuse")
    if cache:
        assert sha(cache["source_facts_ref"]) == cache["source_facts_sha256"]
        for name, expected in cache["copied_file_sha256"].items():
            assert sha(folder / name) == expected
    assert facts["annotation_version"] == "grt-instance-v2"
    assert (
        facts["distance_at_radar_time_valid"] is False
        and facts["numeric_rqa_export_enabled"] is False
    )
    for obj in facts["instances"]:
        expected = quality(obj, cfg, facts["radar_max_range_m"])
        assert all(obj[k] == v for k, v in expected.items()), (
            facts["frame_uid"],
            obj["instance_id"],
            "quality",
        )
    if mode == "reused_frozen_instances":
        source = Path(provenance["source_facts_ref"])
        assert sha(source) == provenance["source_facts_sha256"]
        assert sha(source.parent / "masks.npz") == provenance["source_masks_sha256"]
        for path, expected in facts.get("source_hashes", {}).items():
            assert sha(path) == expected
    elif mode == "new_native_yolo_sam_lidar":
        assert sha(folder / "native_masks.npz") == provenance["native_masks_sha256"]
        assert sha(folder / "surface_points.npz") == provenance["surface_points_sha256"]
        assert sha(facts["source_rgb"]) == provenance["rgb_sha256"]
        for name, expected in provenance["models"].items():
            assert sha(Path(cfg["annotation"]["models_root"]) / name) == expected
        assert (
            sha(Path(cfg["annotation_root"]) / "calibration.json")
            == facts["calibration_sha256"]
        )
        with np.load(folder / "native_masks.npz", allow_pickle=False) as z:
            native = {k: z[k].astype(bool) for k in z.files}
        assert set(native) == {o["instance_id"] for o in facts["instances"]}
        for key, mask in native.items():
            assert mask.shape == (1080, 1920)
            np.testing.assert_array_equal(
                cv2.resize(
                    mask.astype("u1"), (160, 160), interpolation=cv2.INTER_NEAREST
                ),
                masks[key],
            )
    else:
        raise ValueError("Unknown annotation provenance: " + mode)
    if not numeric:
        return
    meta = json.loads((reader.base / "lidar/lidar.json").read_text())
    shape = tuple(
        json.loads((reader.base / "lidar/meta.json").read_text())["rng"]["shape"]
    )
    raw = reader.block("lidar", "rng", facts["lidar_index"], "<u2", shape)
    xyz = destagger(ouster_xyz(raw, meta), meta).reshape(-1, 3)
    if mode == "new_native_yolo_sam_lidar":
        calibration = json.loads(
            (Path(cfg["annotation_root"]) / "calibration.json").read_text()
        )
        selected, _ = membership(
            xyz,
            destagger(raw, meta),
            [native[o["instance_id"]] for o in facts["instances"]],
            calibration,
            facts["radar_max_range_m"],
            cfg["annotation"],
        )
        with np.load(folder / "surface_points.npz", allow_pickle=False) as z:
            for obj, ids in zip(facts["instances"], selected):
                np.testing.assert_array_equal(ids, z[obj["instance_id"]])
    for obj in facts["instances"]:
        if not obj["distance_eligible"]:
            continue
        ref = obj["point_indices_ref"]
        with np.load(ref["file"], allow_pickle=False) as z:
            ids = z[ref["key"]]
        assert (
            ids.ndim == 1
            and len(ids) == obj["points"]
            and len(np.unique(ids)) == len(ids)
        )
        assert (
            ids.min() >= 0
            and ids.max() < len(xyz)
            and np.all(destagger(raw, meta).ravel()[ids] > 0)
        )
        distances = np.linalg.norm(
            xyz[ids] - cfg["annotation"]["radar_centre_in_os_sensor_m"], axis=1
        )
        assert abs(float(np.median(distances)) - obj["distance_m"]) < 1e-6, (
            facts["frame_uid"],
            obj["instance_id"],
            "distance evidence mismatch",
        )
