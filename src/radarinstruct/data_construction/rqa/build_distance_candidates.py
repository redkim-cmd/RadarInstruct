"""Deterministic sampled manifest, native SAM2 masks and resumable GPU workers."""

import argparse
import json
import math
import os
import shutil
import signal
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Thread

import cv2
import numpy as np

from .calibrate_camera_lidar import destagger, ouster_xyz
from .common import SequenceReader, atomic_json, atomic_jsonl, rows, sha256
from .distance_review_common import (
    DISTANCE_POLICY,
    connect,
    contour,
    estimate_surface,
    frame_dir,
    load_calibration,
    membership,
    record_completed,
    schema,
)


def prepare(cfg):
    from .sampling import integer, manifest_path

    target = integer(cfg.get("target_frames"), "target_frames", 1)
    output = Path(cfg["output"])
    prior = Path(cfg["existing_output"])
    if output.resolve().is_relative_to(Path(cfg["root"]).resolve()):
        raise ValueError("output cannot be inside the raw dataset")
    manifest = manifest_path(output / "manifests", "selected_frames.jsonl")
    if manifest.exists():
        if sum(1 for _ in manifest.open()) != cfg["target_frames"]:
            raise ValueError("existing manifest size mismatch; refusing replacement")
        ready = output / "reports/preparation.json"
        if ready.is_file() and Path(cfg["index_path"]).is_file():
            report = json.loads(ready.read_text())
            if (
                "bootstrap_sequences_per_scene" in report
                and cfg.get("bootstrap_sequences_per_scene")
                != report["bootstrap_sequences_per_scene"]
            ):
                raise ValueError(
                    "Changed bootstrap_sequences_per_scene for a frozen manifest; select a new output and index_path"
                )
            if sha256(manifest) != report["manifest_sha256"]:
                raise ValueError("The candidate manifest has changed since preparation")
            print("REUSING_IMMUTABLE_MANIFEST", manifest, flush=True)
            return
    bootstrap_count = integer(
        cfg.get("bootstrap_sequences_per_scene"), "bootstrap_sequences_per_scene"
    )
    for name in [
        "config",
        "manifests",
        "reports",
        "frames",
        "annotations/current",
        "annotations/events",
        "logs",
    ]:
        (output / name).mkdir(parents=True, exist_ok=True)
    atomic_json(output / "config/build.json", cfg)
    source_calibration = Path(
        cfg.get(
            "calibration_path",
            prior / "config/calibration/camera_lidar_extrinsics.json",
        )
    )
    shutil.copy2(source_calibration, output / "config/calibration.json")
    candidates = list(rows(manifest_path(prior / "manifests", "candidates.jsonl")))
    pilot = {r["frame_uid"] for r in rows(prior / "manifests/pilot_frames.jsonl")}
    groups = defaultdict(list)
    for r in candidates:
        groups[r["sequence"]].append(r)
    total = len(candidates)
    if total < target:
        raise ValueError("not enough unique candidates")
    sizes = {s: math.floor(len(rs) * target / total) for s, rs in groups.items()}
    order = sorted(
        groups, key=lambda s: (-(len(groups[s]) * target / total - sizes[s]), s)
    )
    for s in order[: target - sum(sizes.values())]:
        sizes[s] += 1
    selected = []
    for s, rs in sorted(groups.items()):
        rs.sort(key=lambda r: r["radar_index"])
        mandatory = {j for j, r in enumerate(rs) if r["frame_uid"] in pilot}
        if len(mandatory) > sizes[s]:
            ordered = sorted(mandatory)
            mandatory = {
                ordered[j]
                for j in np.linspace(0, len(ordered) - 1, sizes[s], dtype=int)
            }
        available = [j for j in range(len(rs)) if j not in mandatory]
        n = sizes[s] - len(mandatory)
        ids = sorted(
            mandatory
            | {available[j] for j in np.linspace(0, len(available) - 1, n, dtype=int)}
        )
        selected.extend(rs[j] for j in ids)
    if len(selected) != target or len({r["frame_uid"] for r in selected}) != target:
        raise ValueError("sampling did not yield unique exact target")
    # Whole-sequence sharding permits sequential decoding and balances GPU loads.
    loads = [0] * cfg["workers"]
    assignment = {}
    for s in sorted(groups, key=lambda s: (-sizes[s], s)):
        w = min(range(cfg["workers"]), key=lambda w: loads[w])
        assignment[s] = w
        loads[w] += sizes[s]
    for n, r in enumerate(selected):
        r["ordinal"] = n
        r["worker"] = assignment[r["sequence"]]
        r["sensor_refs"] = {
            "rgb_video": str(Path(cfg["root"]) / r["sequence"] / "_camera/video.avi"),
            "lidar_directory": str(Path(cfg["root"]) / r["sequence"] / "lidar"),
            "semantic_directory": str(Path(cfg["root"]) / r["sequence"] / "_camera"),
            "radar_pose": str(Path(cfg["root"]) / r["sequence"] / "_radar/pose.npz"),
            "lidar_pose": str(Path(cfg["root"]) / r["sequence"] / "_lidar/pose.npz"),
        }
        r["camera_lidar_gap_ms"] = (
            abs(r["sync"]["camera_time"] - r["sync"]["lidar_time"]) * 1000
        )
        r["sync_verification"] = (
            "host_timestamp_nearest_match_hardware_timing_unvalidated"
        )
    atomic_jsonl(manifest, selected)
    for w in range(cfg["workers"]):
        atomic_jsonl(
            output / f"manifests/worker_{w}.jsonl",
            [r for r in selected if r["worker"] == w],
        )
    # Bootstrap prioritizes known visible instances, across all three environments.
    prior_facts = {
        json.loads(p.read_text())["frame_uid"]: json.loads(p.read_text())
        for p in (prior / "facts").rglob("*.json")
    }
    priority = []
    byuid = {r["frame_uid"]: r for r in selected}
    for scene in sorted({r["scene"] for r in selected}) if bootstrap_count else []:
        fs = [
            r
            for r in selected
            if r["scene"] == scene
            and r["frame_uid"] in prior_facts
            and prior_facts[r["frame_uid"]]["instances"]
        ]
        seen = set()
        for r in sorted(
            fs,
            key=lambda r: (
                -len(prior_facts[r["frame_uid"]]["instances"]),
                r["frame_uid"],
            ),
        ):
            if r["sequence"] in seen or r in priority:
                continue
            priority.append(r)
            seen.add(r["sequence"])
            if len(seen) >= bootstrap_count:
                break
    atomic_jsonl(output / "manifests/bootstrap.jsonl", priority)
    with connect(cfg) as db:
        schema(db)
        db.executemany(
            "INSERT OR IGNORE INTO frames(uid,sequence,scene,split,ordinal,worker,metadata,updated) VALUES(?,?,?,?,?,?,?,?)",
            [
                (
                    r["frame_uid"],
                    r["sequence"],
                    r["scene"],
                    r["split"],
                    r["ordinal"],
                    r["worker"],
                    json.dumps(r),
                    time.time(),
                )
                for r in selected
            ],
        )
    summary = {
        "target": target,
        "source_candidates": total,
        "sequences": len(groups),
        "split_counts": dict(Counter(r["split"] for r in selected)),
        "scene_counts": dict(Counter(r["scene"] for r in selected)),
        "worker_loads": loads,
        "bootstrap_frames": len(priority),
        "bootstrap_sequences_per_scene": bootstrap_count,
        "pilot_frames_retained": len(pilot & set(byuid)),
        "manifest_sha256": sha256(manifest),
        "camera_lidar_host_gap_le25ms": sum(
            r["camera_lidar_gap_ms"] <= 25 for r in selected
        ),
        "numeric_rqa_export_enabled": False,
        "original_data_modified": False,
        "distance_definition": cfg["distance_definition"],
    }
    atomic_json(output / "reports/preparation.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def pose_motion(root, sequence):
    with np.load(Path(root) / sequence / "_lidar/pose.npz") as z:
        ids = np.flatnonzero(z["mask"])
        rot = z["rot"]
        t = z["t"]
        speed = np.linalg.norm(z["vel"], axis=1)
    cos = (np.einsum("nij,nij->n", rot[:-1], rot[1:]) - 1) / 2
    omega = np.r_[np.arccos(np.clip(cos, -1, 1)) / np.maximum(np.diff(t), 1e-8), np.inf]
    return ids, speed, omega


class ImageBatchPredictor:
    """Batch YOLO images and SAM2 image embeddings; preserve per-image prompts."""

    def __init__(self, cfg, device):
        import torch
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        from ultralytics import YOLO

        self.torch = torch
        self.cfg = cfg
        self.device = device
        self.fallbacks = 0
        torch.set_num_threads(2)
        torch.cuda.set_device(device)
        models = (
            Path(cfg["models_root"])
            if cfg.get("models_root")
            else Path(cfg["existing_output"]) / "models"
        )
        self.detector = YOLO(str(models / "yolo11x.pt"))
        self.sam = SAM2ImagePredictor(
            build_sam2(
                "configs/sam2.1/sam2.1_hiera_s.yaml",
                str(models / "sam2.1_hiera_small.pt"),
                device=device,
                apply_postprocessing=False,
            )
        )
        self.seconds = Counter()
        self.batches = 0
        self.images = 0

    def predict(self, items):
        start = time.perf_counter()
        detect = [i for i in items if i["seeds"] is None]
        if detect:
            results = self.detector.predict(
                [i["bgr"] for i in detect],
                imgsz=1280,
                rect=True,
                conf=self.cfg["detection_confidence"],
                iou=0.6,
                classes=[0, 1, 2, 3, 5, 7],
                device=self.device,
                verbose=False,
            )
            if len(results) != len(detect):
                raise ValueError("detector batch/image count mismatch")
            for item, det in zip(detect, results):
                seeds = [
                    {
                        "box": b.tolist(),
                        "class_id": 4 if int(c) == 0 else 7,
                        "detection_score": float(s),
                        "old": None,
                    }
                    for b, c, s in zip(
                        det.boxes.xyxy.cpu().numpy(),
                        det.boxes.cls.cpu().numpy(),
                        det.boxes.conf.cpu().numpy(),
                    )
                ]
                seeds.sort(key=lambda i: (i["class_id"], i["box"][0], i["box"][1]))
                item["seeds"] = seeds
        self.seconds["detector_s"] += time.perf_counter() - start
        start = time.perf_counter()
        segment = [i for i in items if i["seeds"]]
        if segment:
            with (
                self.torch.inference_mode(),
                self.torch.autocast("cuda", dtype=self.torch.bfloat16),
            ):
                self.sam.set_image_batch(
                    [cv2.cvtColor(i["bgr"], cv2.COLOR_BGR2RGB) for i in segment]
                )
                masks, scores, _ = self.sam.predict_batch(
                    box_batch=[
                        np.array([s["box"] for s in i["seeds"]]) for i in segment
                    ],
                    multimask_output=False,
                )
            if len(masks) != len(segment) or len(scores) != len(segment):
                raise ValueError("SAM2 batch/image count mismatch")
            for item, mm, ss in zip(segment, masks, scores):
                if mm.ndim == 3:
                    mm = mm[:, None]
                expected = (len(item["seeds"]), 1, *item["bgr"].shape[:2])
                if mm.shape != expected or np.asarray(ss).size != len(item["seeds"]):
                    raise ValueError("SAM2 prompt/mask count or resolution mismatch")
                item["masks"] = mm[:, 0] > 0
                item["scores"] = np.asarray(ss).reshape(-1)
            self.sam.reset_predictor()
        for item in items:
            if not item["seeds"]:
                item["masks"] = []
                item["scores"] = []
        self.seconds["sam2_s"] += time.perf_counter() - start
        self.batches += 1
        self.images += len(items)

    def predict_resilient(self, items):
        # Split a failed batch so an OOM or one bad image cannot reject good frames.
        error = None
        try:
            self.predict(items)
            return
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
        self.fallbacks += 1
        self.sam.reset_predictor()
        self.torch.cuda.empty_cache()
        print("INFERENCE_BATCH_RETRY", len(items), error, flush=True)
        if len(items) == 1:
            items[0]["error"] = error
            return
        mid = len(items) // 2
        self.predict_resilient(items[:mid])
        self.predict_resilient(items[mid:])


def load_batches(cfg, data, prior_facts, batch_size, stop):
    """A single reader owns video/stream handles; errors stay attached to frames."""
    sequence = None
    cap = None
    reader = None
    batch = []
    try:
        for f in data:
            if stop.is_set():
                break
            start = time.perf_counter()
            item = {"frame": f}
            try:
                if f["sequence"] != sequence:
                    if cap:
                        cap.release()
                    if reader:
                        reader.close()
                    # Commit the new sequence identity only after its metadata loads.
                    sequence = None
                    reader = SequenceReader(cfg["root"], f["sequence"])
                    cap = cv2.VideoCapture(str(reader.base / "_camera/video.avi"))
                    meta = json.loads((reader.base / "lidar/lidar.json").read_text())
                    spec = json.loads((reader.base / "radar/radar.json").read_text())
                    motion = pose_motion(cfg["root"], f["sequence"])
                    sequence = f["sequence"]
                cap.set(cv2.CAP_PROP_POS_FRAMES, f["camera_index"])
                ok, bgr = cap.read()
                if (
                    not ok
                    or bgr.shape[:2] != (1080, 1920)
                    or int(round(cap.get(cv2.CAP_PROP_POS_FRAMES)))
                    != f["camera_index"] + 1
                ):
                    raise ValueError("native RGB decoding/index mismatch")
                a = reader.iq(f["radar_index"]).astype(np.float32)
                quality = {
                    "rms": float(np.sqrt(np.mean(a * a))),
                    "saturation_fraction": float(np.mean(abs(a) >= 32760)),
                }
                if quality["rms"] <= 1 or quality["saturation_fraction"] >= 0.005:
                    raise ValueError("radar quality failed")
                old = None
                seeds = None
                uid = f["frame_uid"]
                if uid in prior_facts:
                    old = json.loads(prior_facts[uid].read_text())
                    seeds = [
                        {
                            "box": i["box_xyxy"],
                            "class_id": i["class_id"],
                            "detection_score": i["detection_score"],
                            "old": i,
                        }
                        for i in old["instances"]
                    ]
                raw_rng = reader.block(
                    "lidar", "rng", f["lidar_index"], "<u2", (128, 2048)
                )
                xyz = destagger(ouster_xyz(raw_rng, meta), meta).reshape(-1, 3)
                mi = int(np.searchsorted(motion[0], f["lidar_index"]))
                motion_info = {"available": False}
                if mi < len(motion[0]) and motion[0][mi] == f["lidar_index"]:
                    lo = max(0, mi - 3)
                    hi = min(len(motion[0]), mi + 4)
                    motion_info = {
                        "available": True,
                        "speed_mps": float(motion[1][mi]),
                        "angular_speed_radps": float(motion[2][mi])
                        if np.isfinite(motion[2][mi])
                        else None,
                        "platform_low_motion_margin": bool(
                            hi - lo == 7
                            and np.all(motion[1][lo:hi] < 0.15)
                            and np.all(motion[2][lo:hi] < 0.02)
                        ),
                        "target_motion_validated": False,
                    }
                item.update(
                    bgr=bgr,
                    semantic=reader.semantic(f["camera_index"]),
                    radar_quality=quality,
                    old=old,
                    seeds=seeds,
                    xyz=xyz,
                    rng=destagger(raw_rng, meta),
                    max_range=float(spec["range_resolution"] * spec["shape"][-1]),
                    motion_info=motion_info,
                )
            except Exception as e:
                item["error"] = f"{type(e).__name__}: {e}"
            item["load_s"] = time.perf_counter() - start
            batch.append(item)
            if len(batch) == batch_size:
                yield batch
                batch = []
        if batch and not stop.is_set():
            yield batch
    finally:
        if cap:
            cap.release()
        if reader:
            reader.close()


@contextmanager
def prefetch(source, depth, stop):
    """Bounded CPU prefetch, including cancellation when a consumer stops early."""
    queue = Queue(maxsize=depth)
    end = object()

    def put(value):
        while not stop.is_set():
            try:
                queue.put(value, timeout=0.2)
                return
            except Full:
                pass

    def producer():
        try:
            for value in source:
                if stop.is_set():
                    break
                put(value)
        except Exception as e:
            put(e)
        finally:
            source.close()
            put(end)

    def consume():
        while not stop.is_set():
            try:
                value = queue.get(timeout=0.2)
            except Empty:
                continue
            if value is end:
                return
            if isinstance(value, Exception):
                raise value
            yield value

    thread = Thread(target=producer, name="sensor-prefetch", daemon=True)
    thread.start()
    try:
        yield consume()
    finally:
        stop.set()
        thread.join()


def finish_frame(cfg, item, cal, provenance):
    """Commit one frame; GPU inference never writes masks or review records."""
    start = time.perf_counter()
    f = item["frame"]
    folder = frame_dir(cfg, f["frame_uid"])
    # A complete frame (including any manual revisions) must never be replaced.
    if (folder / "frame.json").exists():
        return {"skipped": True, "finish_s": 0}
    folder.mkdir(parents=True, exist_ok=True)
    bgr = item["bgr"]
    semantic = item["semantic"]
    if not cv2.imwrite(str(folder / "rgb.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 94]):
        raise OSError("RGB write failed")
    if not cv2.imwrite(str(folder / "semantic_160.png"), semantic):
        raise OSError("semantic write failed")
    instances = []
    masks = []
    counts = Counter()
    for seed, mask, ss in zip(item["seeds"], item["masks"], item["scores"]):
        cid = seed["class_id"]
        name = cfg["classes"][str(cid)]
        counts[cid] += 1
        iid = (
            seed["old"]["instance_id"]
            if seed["old"]
            else name + "_" + str(counts[cid]).zfill(2)
        )
        small = (
            cv2.resize(
                mask.astype(np.uint8), (160, 160), interpolation=cv2.INTER_NEAREST
            )
            > 0
        )
        agreement = float(np.mean(semantic[small] == cid)) if small.any() else 0
        ss = float(ss)
        flags = []
        if ss < cfg["sam_score_min"]:
            flags.append("sam_score_low")
        if agreement < cfg["semantic_agreement_min"]:
            flags.append("semantic_class_conflict")
        if not mask.any():
            flags.append("empty_mask")
        ref = iid + "_initial.png"
        if not cv2.imwrite(str(folder / ref), mask.astype(np.uint8) * 255):
            raise OSError("mask write failed")
        old_contours = []
        if seed["old"]:
            old_mask = (
                cv2.imread(
                    str(Path(cfg["existing_output"]) / seed["old"]["mask_ref"]), 0
                )
                > 0
            )
            old_contours = contour(
                cv2.resize(
                    old_mask.astype(np.uint8),
                    (1920, 1080),
                    interpolation=cv2.INTER_NEAREST,
                )
            )
        instances.append(
            {
                "instance_id": iid,
                "class": name,
                "class_id": cid,
                "box_xyxy": seed["box"],
                "detection_score": seed["detection_score"],
                "sam_score": ss,
                "semantic_agreement": agreement,
                "quality_flags": flags,
                "area_pixels": int(mask.sum()),
                "mask_file": ref,
                "mask_sha256": sha256(folder / ref),
                "initial_contours": contour(mask),
                "old_160_contours": old_contours,
                "mask_revision": 0,
            }
        )
        masks.append(mask)
    xyz = item["xyz"]
    selections, _ = membership(xyz, item["rng"], masks, cal, item["max_range"], cfg)
    arrays = {}
    for inst, ids in zip(instances, selections):
        candidate, local = estimate_surface(xyz[ids], cfg)
        chosen = ids[local]
        inst["candidate"] = candidate
        inst["distance_valid"] = False
        inst["review_status"] = "pending"
        arrays[inst["instance_id"]] = chosen.astype(np.int32)
    np.savez_compressed(folder / "candidate_points.npz", **arrays)
    result = {
        **f,
        "status": "ready",
        "distance_policy": DISTANCE_POLICY,
        "instances": instances,
        "rgb_size": [1920, 1080],
        "lidar_grid_size": [2048, 128],
        "radar_centre_in_os_sensor_m": cfg["radar_centre_in_os_sensor_m"],
        "radar_max_range_m": item["max_range"],
        "radar_quality": item["radar_quality"],
        "platform_motion": item["motion_info"],
        "distance_definition": cfg["distance_definition"],
        "numeric_rqa_export_enabled": False,
        "distance_at_radar_time_valid": False,
        "provenance": {
            **provenance,
            "old_contours_source": "existing_160_pseudo_masks" if item["old"] else None,
            "created": time.time(),
        },
    }
    atomic_json(folder / "frame.json", result)
    record_completed(cfg, result)
    failure_file = Path(cfg["output"]) / f"reports/failures/{f['frame_uid']}.json"
    if failure_file.exists():
        failure_file.unlink()
    return {
        "skipped": False,
        "finish_s": time.perf_counter() - start,
        "instances": len(instances),
    }


def run(cfg, manifest, worker_id, device, predictor=None):
    output = Path(cfg["output"])
    prior = Path(cfg["existing_output"])
    data = list(rows(manifest))
    cal = load_calibration(cfg)
    batch_size = int(cfg.get("batch_size", 1))
    depth = int(cfg.get("prefetch_batches", 2))
    cpu_workers = int(cfg.get("postprocess_workers", 1))
    inflight_limit = batch_size * int(cfg.get("postprocess_batches", 2))
    if min(batch_size, depth, cpu_workers, inflight_limit) < 1:
        raise ValueError("batch/pipeline settings must be positive")
    started = time.time()
    work_started = None
    done = failed = skipped = 0
    current = None
    seconds = Counter()
    stop = Event()
    progress_path = output / f"reports/worker_{worker_id}.json"

    def progress(state):
        value = {
            "worker": worker_id,
            "pid": os.getpid(),
            "device": device,
            "physical_gpu": os.environ.get("CUDA_VISIBLE_DEVICES", device),
            "state": state,
            "assigned": len(data),
            "completed": done,
            "failed": failed,
            "skipped_ready": skipped,
            "elapsed_s": time.time() - started,
            "current": current,
            "updated": time.time(),
            "batch_size": batch_size,
            "prefetch_batches": depth,
            "postprocess_workers": cpu_workers,
            "stage_seconds": dict(seconds),
        }
        if work_started:
            value.update(
                processing_elapsed_s=time.time() - work_started,
                frames_per_s=done / max(time.time() - work_started, 1e-6),
            )
        if predictor:
            value.update(
                inference_batches=predictor.batches,
                inference_images=predictor.images,
                batch_fallbacks=predictor.fallbacks,
                inference_seconds=dict(predictor.seconds),
                peak_gpu_allocated_gib=predictor.torch.cuda.max_memory_allocated(device)
                / 2**30,
            )
        atomic_json(progress_path, value)
        return value

    def fail(f, error):
        nonlocal failed
        failed += 1
        uid = f["frame_uid"]
        atomic_json(
            output / f"reports/failures/{uid}.json",
            {"frame_uid": uid, "error": str(error), "worker": worker_id},
        )
        with connect(cfg) as db:
            db.execute(
                "UPDATE frames SET status='failed',error=?,updated=? WHERE uid=?",
                (str(error), time.time(), uid),
            )
        print("FRAME_FAILED", uid, str(error), flush=True)

    def collect(f, future):
        nonlocal done, skipped, current
        current = f["frame_uid"]
        try:
            result = future.result()
            seconds["finish_s"] += result["finish_s"]
            if result["skipped"]:
                skipped += 1
            else:
                done += 1
        except Exception as e:
            fail(f, f"{type(e).__name__}: {e}")
        progress("draining" if stop.is_set() else "running")

    old_handlers = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}
    for s in old_handlers:
        signal.signal(s, lambda *_: stop.set())
    progress("resuming")
    pending = []
    futures = []
    try:
        with connect(cfg) as db:
            ready = {
                r[0] for r in db.execute("SELECT uid FROM frames WHERE status='ready'")
            }
        for f in data:
            if stop.is_set():
                break
            if (frame_dir(cfg, f["frame_uid"]) / "frame.json").exists():
                if f["frame_uid"] not in ready:
                    record_completed(
                        cfg,
                        json.loads(
                            (frame_dir(cfg, f["frame_uid"]) / "frame.json").read_text()
                        ),
                    )
                skipped += 1
            else:
                pending.append(f)
            if (len(pending) + skipped) % 250 == 0:
                progress("resuming")
        if not stop.is_set() and pending:
            predictor = predictor or ImageBatchPredictor(cfg, device)
            prior_facts = {p.stem: p for p in (prior / "facts").rglob("*.json")}
            models = Path(cfg.get("models_root", prior / "models"))
            provenance = {
                "models": {
                    "detector": sha256(models / "yolo11x.pt"),
                    "sam2": sha256(models / "sam2.1_hiera_small.pt"),
                },
                "calibration_sha256": sha256(output / "config/calibration.json"),
                "builder_sha256": sha256(Path(__file__)),
                "original_data_modified": False,
                "instance_source": "detector_box_SAM2_native_RGB",
                "deskew": cfg["deskew"],
                "inference_batch_size": batch_size,
            }
            work_started = time.time()
            progress("running")
            with ThreadPoolExecutor(
                max_workers=cpu_workers, thread_name_prefix="frame-finish"
            ) as pool:
                try:
                    with prefetch(
                        load_batches(cfg, pending, prior_facts, batch_size, stop),
                        depth,
                        stop,
                    ) as batches:
                        for items in batches:
                            wait = time.perf_counter()
                            while futures and (
                                futures[0][1].done()
                                or len(futures) + len(items) > inflight_limit
                            ):
                                collect(*futures.pop(0))
                            seconds["postprocess_wait_s"] += time.perf_counter() - wait
                            if stop.is_set():
                                break
                            valid = []
                            for item in items:
                                seconds["load_s"] += item["load_s"]
                                if "error" in item:
                                    fail(item["frame"], item["error"])
                                else:
                                    valid.append(item)
                            with connect(cfg) as db:
                                db.executemany(
                                    "UPDATE frames SET status='processing',updated=? WHERE uid=?",
                                    [
                                        (time.time(), i["frame"]["frame_uid"])
                                        for i in valid
                                    ],
                                )
                            if valid:
                                predictor.predict_resilient(valid)
                            for item in valid:
                                if "error" in item:
                                    fail(item["frame"], item["error"])
                                else:
                                    futures.append(
                                        (
                                            item["frame"],
                                            pool.submit(
                                                finish_frame, cfg, item, cal, provenance
                                            ),
                                        )
                                    )
                            current = items[-1]["frame"]["frame_uid"]
                            progress("draining" if stop.is_set() else "running")
                finally:
                    for f, future in futures:
                        collect(f, future)
    finally:
        stop.set()
        for s, handler in old_handlers.items():
            signal.signal(s, handler)
        summary = progress(
            "completed" if done + failed + skipped == len(data) else "interrupted"
        )
    print("WORKER_FINISHED", worker_id, done, failed, skipped, flush=True)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["prepare", "worker"])
    p.add_argument("--config", required=True)
    p.add_argument("--manifest")
    p.add_argument("--worker", default="0")
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    if a.mode == "prepare":
        prepare(cfg)
    else:
        run(
            cfg,
            a.manifest
            or str(Path(cfg["output"]) / f"manifests/worker_{a.worker}.jsonl"),
            a.worker,
            a.device,
        )
