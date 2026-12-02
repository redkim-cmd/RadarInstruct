"""Independent native RGB instance masks and separately gated LiDAR proxies.

This worker runs in the existing YOLO/SAM environment (no Arrow dependency).
Original datasets and human review records are read-only.
"""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import argparse
import json
import os
import re
from pathlib import Path
import time
from threading import Event

import cv2
import numpy as np

from .instance_quality import quality, nested_quality
from ..rqa.common import SequenceReader, atomic_json, sha256
from ..rqa.calibrate_camera_lidar import ouster_xyz, destagger
from ..rqa.distance_review_common import membership, estimate_surface
from ..rqa.build_distance_candidates import ImageBatchPredictor, prefetch


def read(path):
    return json.loads(Path(path).read_text())


def save_npz(path, arrays):
    path = Path(path)
    tmp = path.with_suffix(".npz.tmp")
    with tmp.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    tmp.replace(path)


def reused(cfg, f, folder):
    u = f["frame_uid"]
    oldpath = Path(cfg["source_rqa"]) / "frames" / u[:2] / u / "facts.json"
    old = read(oldpath)
    if any(
        old[key] != f[key]
        for key in ("frame_uid", "sequence", "radar_index", "camera_index")
    ):
        raise ValueError("Frozen annotation camera index mismatch")
    with np.load(oldpath.parent / "masks.npz", allow_pickle=False) as z:
        arrays = {k: z[k].copy() for k in z.files}
    facts = {
        **old,
        **{
            k: f[k]
            for k in [
                "split",
                "sequence",
                "scene",
                "place",
                "radar_index",
                "camera_index",
            ]
        },
    }
    sync = dict(old["sync"])
    if sync.get("camera_time") is not None and sync.get("lidar_time") is not None:
        sync["camera_lidar_gap_ms"] = (
            abs(sync["camera_time"] - sync["lidar_time"]) * 1000
        )
    facts["sync"] = sync
    facts["instances"] = []
    for obj in old["instances"]:
        instance = dict(obj)
        instance.update(quality(instance, cfg, old["radar_max_range_m"]))
        facts["instances"].append(instance)
    facts.update(
        annotation_version="grt-instance-v2",
        annotation_provenance={
            "mode": "reused_frozen_instances",
            "source_facts_ref": str(oldpath),
            "source_facts_sha256": sha256(oldpath),
            "source_masks_sha256": sha256(oldpath.parent / "masks.npz"),
        },
        distance_at_radar_time_valid=False,
        numeric_rqa_export_enabled=False,
    )
    save_npz(folder / "masks.npz", arrays)
    nested_quality(facts, arrays, cfg)
    atomic_json(folder / "facts.json", facts)
    return facts


def batches(cfg, data, batch_size, stop):
    cap = reader = None
    sequence = None
    batch = []
    try:
        for f in data:
            if stop.is_set():
                break
            item = {"frame": f, "seeds": None}
            try:
                if f["sequence"] != sequence:
                    if cap is not None:
                        cap.release()
                    if reader is not None:
                        reader.close()
                    sequence = f["sequence"]
                    reader = SequenceReader(cfg["root"], sequence)
                    cap = cv2.VideoCapture(str(reader.base / "_camera/video.avi"))
                    meta = read(reader.base / "lidar/lidar.json")
                    shape = tuple(read(reader.base / "lidar/meta.json")["rng"]["shape"])
                    radar = read(reader.base / "radar/radar.json")
                cap.set(cv2.CAP_PROP_POS_FRAMES, f["camera_index"])
                ok, bgr = cap.read()
                if (
                    not ok
                    or bgr.shape[:2] != (1080, 1920)
                    or int(round(cap.get(cv2.CAP_PROP_POS_FRAMES)))
                    != f["camera_index"] + 1
                ):
                    raise ValueError("RGB index/resolution mismatch")
                item.update(
                    bgr=bgr,
                    semantic=reader.semantic(f["camera_index"]).copy(),
                    max_range=float(radar["range_resolution"] * radar["shape"][-1]),
                )
                if f["lidar_index"] is not None:
                    raw = reader.block("lidar", "rng", f["lidar_index"], "<u2", shape)
                    item.update(
                        xyz=destagger(ouster_xyz(raw, meta), meta).reshape(-1, 3),
                        rng=destagger(raw, meta),
                    )
            except Exception as error:
                item["error"] = repr(error)
            batch.append(item)
            if len(batch) == batch_size:
                yield batch
                batch = []
        if batch:
            yield batch
    finally:
        if cap is not None:
            cap.release()
        if reader is not None:
            reader.close()


def finish(cfg, item, calibration, model_hashes):
    f = item["frame"]
    u = f["frame_uid"]
    folder = Path(cfg["annotation_root"]) / "frames" / u[:2] / u
    folder.mkdir(parents=True, exist_ok=True)
    semantic = item["semantic"]
    rgb = folder / "rgb.jpg"
    if not cv2.imwrite(str(rgb), item["bgr"], [cv2.IMWRITE_JPEG_QUALITY, 94]):
        raise OSError("RGB reference write failed")
    # Deduplicate masks of the same class; retain invalid nonduplicate peers so
    # an "all" or nearest predicate cannot silently ignore a known instance.
    instances = []
    native = []
    small_masks = []
    outputs = list(zip(item["seeds"], item["masks"], item["scores"]))
    outputs.sort(key=lambda v: -v[0]["detection_score"])
    duplicates = []
    for seed, mask, score in outputs:
        small = (
            cv2.resize(mask.astype("u1"), (160, 160), interpolation=cv2.INTER_NEAREST)
            > 0
        )
        cid = seed["class_id"]
        if any(
            p["class_id"] == cid
            and np.count_nonzero(sm & small) / max(1, np.count_nonzero(sm | small))
            > 0.6
            for p, sm in zip(instances, small_masks)
        ):
            duplicates.append({"class_id": cid, "box": seed["box"]})
            continue
        yy, xx = np.where(mask)
        centre = (
            [float((xx.mean() + 0.5) / 1920), float((yy.mean() + 0.5) / 1080)]
            if len(xx)
            else [
                float((seed["box"][0] + seed["box"][2]) / 3840),
                float((seed["box"][1] + seed["box"][3]) / 2160),
            ]
        )
        instances.append(
            {
                "class_id": cid,
                "class": "person" if cid == 4 else "vehicle",
                "box_xyxy": seed["box"],
                "detection_score": seed["detection_score"],
                "sam_score": float(score),
                "area_pixels": int(small.sum()),
                "semantic_agreement": float(np.mean(semantic[small] == cid))
                if small.any()
                else 0.0,
                "centroid_uv": centre,
                "native_area_pixels": int(mask.sum()),
            }
        )
        native.append(mask)
        small_masks.append(small)
    if native and "xyz" in item:
        selected, _ = membership(
            item["xyz"],
            item["rng"],
            native,
            calibration,
            item["max_range"],
            cfg["annotation"],
        )
    else:
        selected = [np.array([], dtype="i4") for _ in native]
    arrays = {"semantic": semantic}
    native_arrays = {}
    point_arrays = {}
    counts = Counter()
    for inst, mask, small, ids in zip(instances, native, small_masks, selected):
        counts[inst["class"]] += 1
        iid = inst["class"] + "_" + str(counts[inst["class"]]).zfill(2)
        inst["instance_id"] = iid
        arrays[iid] = small.astype("u1")
        native_arrays[iid] = mask.astype("u1")
        point_arrays[iid] = ids.astype("i4")
        candidate, _ = (
            estimate_surface(item["xyz"][ids], cfg["annotation"])
            if "xyz" in item
            else ({"points": 0, "candidate_distance_m": None, "iqr_m": None}, None)
        )
        inst.update(
            points=int(candidate["points"]),
            distance_m=candidate["candidate_distance_m"],
            iqr_m=candidate["iqr_m"],
            distance_source="automatic_point_count",
            distance_at_radar_time_valid=False,
            point_indices_ref={"file": str(folder / "surface_points.npz"), "key": iid},
            native_mask_ref={"file": str(folder / "native_masks.npz"), "key": iid},
        )
        inst.update(quality(inst, cfg, item["max_range"]))
    complete = {}
    coverage = {}
    for cid in [4, 7]:
        peers = [
            (o, sm) for o, sm in zip(instances, small_masks) if o["class_id"] == cid
        ]
        union = (
            np.logical_or.reduce([sm for o, sm in peers])
            if peers
            else np.zeros((160, 160), bool)
        )
        truth = semantic == cid
        coverage[str(cid)] = float((union & truth).sum() / max(1, truth.sum()))
        bad_identity = any(
            o["area_pixels"] >= cfg["min_instance_pixels"]
            and (
                o["sam_score"] < cfg["annotation"]["sam_score_min"]
                or o["semantic_agreement"] < cfg["annotation"]["semantic_agreement_min"]
            )
            for o, sm in peers
        )
        complete[str(cid)] = bool(
            not bad_identity
            and (coverage[str(cid)] >= 0.8 or (not truth.any() and not peers))
        )
    save_npz(folder / "masks.npz", arrays)
    save_npz(folder / "native_masks.npz", native_arrays)
    save_npz(folder / "surface_points.npz", point_arrays)
    facts = {
        **f,
        "annotation_version": "grt-instance-v2",
        "instances": instances,
        "instance_inventory_complete": complete,
        "semantic_instance_coverage": coverage,
        "source_rgb": str(rgb),
        "radar_max_range_m": item["max_range"],
        "distance_at_radar_time_valid": False,
        "numeric_rqa_export_enabled": False,
        "calibration_sha256": sha256(Path(cfg["annotation_root"]) / "calibration.json"),
        "distance_definition": "near-sync LiDAR visible-surface median distance proxy",
        "annotation_provenance": {
            "mode": "new_native_yolo_sam_lidar",
            "models": model_hashes,
            "native_masks_sha256": sha256(folder / "native_masks.npz"),
            "surface_points_sha256": sha256(folder / "surface_points.npz"),
            "rgb_sha256": sha256(rgb),
            "duplicates_removed": duplicates,
        },
    }
    nested_quality(facts, arrays, cfg)
    atomic_json(folder / "facts.json", facts)
    return facts


def run(cfg, manifest, worker):
    cv2.setNumThreads(1)
    data = [
        json.loads(line)
        for line in Path(manifest).read_text().splitlines()
        if line.strip()
    ]
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", str(worker)):
        raise ValueError("Invalid worker identifier")
    seen = set()
    for frame in data:
        uid = frame["frame_uid"]
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", uid) or uid in seen:
            raise ValueError(f"Invalid or repeated frame identifier: {uid!r}")
        if (
            Path(frame["sequence"]).is_absolute()
            or ".." in Path(frame["sequence"]).parts
        ):
            raise ValueError("sequence must be relative to the raw dataset root")
        seen.add(uid)
    output = Path(cfg["annotation_root"])
    a = cfg["annotation"]
    progress = output / "reports" / f"worker_{worker}.json"
    started = time.time()
    counts = Counter()
    pending = []

    def report(stage):
        atomic_json(
            progress,
            {
                "stage": stage,
                "worker": worker,
                "pid": os.getpid(),
                "assigned": len(data),
                **dict(counts),
                "elapsed_s": time.time() - started,
                "updated": time.time(),
            },
        )

    report("resuming")
    for f in data:
        u = f["frame_uid"]
        folder = output / "frames" / u[:2] / u
        if (folder / "facts.json").exists():
            prior = read(folder / "facts.json")
            if (
                any(
                    prior[k] != f[k]
                    for k in (
                        "frame_uid",
                        "sequence",
                        "radar_index",
                        "camera_index",
                        "lidar_index",
                    )
                )
                or not (folder / "masks.npz").is_file()
            ):
                raise ValueError(f"Existing output does not match manifest for {u}")
            counts["ready"] += 1
            continue
        if f.get("existing_facts"):
            folder.mkdir(parents=True, exist_ok=True)
            reused(cfg, f, folder)
            counts["reused"] += 1
        else:
            pending.append(f)
        if sum(counts.values()) % 100 == 0:
            report("preparing")
    if not pending:
        report("completed")
        return
    infer_cfg = {**a, "existing_output": str(Path(a["models_root"]).parent)}
    predictor = ImageBatchPredictor(infer_cfg, a.get("device", "cuda:0"))
    models = {
        name: sha256(Path(a["models_root"]) / name)
        for name in ["yolo11x.pt", "sam2.1_hiera_small.pt"]
    }
    calibration = read(output / "calibration.json")
    stop = Event()
    futures = []

    def collect(future):
        facts = future.result()
        counts["new"] += 1
        counts["new_instances"] += len(facts["instances"])
        report("annotating")

    def failure(item):
        counts["failed"] += 1
        atomic_json(output / "failures" / (item["frame"]["frame_uid"] + ".json"), item)
        report("failed")
        raise RuntimeError(str(item))

    report("annotating")
    try:
        with ThreadPoolExecutor(a["postprocess_workers"]) as pool:
            with prefetch(
                batches(cfg, pending, a["batch_size"], stop),
                a["prefetch_batches"],
                stop,
            ) as stream:
                for items in stream:
                    while futures and (
                        futures[0].done() or len(futures) >= a["batch_size"] * 2
                    ):
                        collect(futures.pop(0))
                    for item in items:
                        if "error" in item:
                            failure({"frame": item["frame"], "error": item["error"]})
                    predictor.predict_resilient(items)
                    for item in items:
                        if "error" in item:
                            failure({"frame": item["frame"], "error": item["error"]})
                        futures.append(
                            pool.submit(finish, cfg, item, calibration, models)
                        )
                    report("annotating")
            for future in futures:
                collect(future)
        report("completed")
        print(
            json.dumps({"worker": worker, **dict(counts)}, ensure_ascii=False),
            flush=True,
        )
    except BaseException as error:
        report("failed")
        print("ANNOTATION_FAILED", repr(error), flush=True)
        raise


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--worker", required=True)
    args = p.parse_args()
    run(read(args.config), args.manifest, args.worker)
