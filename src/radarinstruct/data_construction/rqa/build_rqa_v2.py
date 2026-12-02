"""Build traceable v1.2 draft RQA from the existing reviewed-distance store.

Draft numerical facts do not assert radar-time validity. Raw sensors, distance
annotations and previous releases are never modified. Per-frame source hashes
and complete instance inventories remain available to judges and reviewers.
"""

import argparse
import hashlib
import json
import math
import os
import shutil
import sqlite3
import time
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image

from .common import atomic_json, atomic_jsonl, direction, rows, sha256
from .rqa_templates_v2 import candidates, relation_issues, segmentation_allowed
from .sampling import fraction, integer, manifest_path

TASK_ORDER = [
    "multi_target_reasoning",
    "distance_reasoning",
    "spatial_reasoning",
    "distance_referring",
    "direction_referring",
    "distance_qa",
    "direction_qa",
    "existence",
    "semantic_multi",
    "semantic_single",
]


def validate_sampling(cfg):
    integer(cfg.get("seed"), "seed")
    for field in (
        "max_per_frame",
        "max_candidates_per_template",
        "max_relation_instances",
    ):
        integer(cfg.get(field), field, 1)
    fraction(cfg.get("existence_positive_fraction"), "existence_positive_fraction")
    quotas = cfg.get("quota")
    for split in ("train", "val", "benchmark"):
        if not isinstance(quotas, dict) or not isinstance(quotas.get(split), dict):
            raise ValueError(f"Set quota.{split} to a subtask-to-count object")
        for task in TASK_ORDER:
            integer(quotas[split].get(task), f"quota.{split}.{task}")


def read(p):
    return json.loads(Path(p).read_text())


def digest(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def dest(cfg, uid):
    return Path(cfg["output"]) / "frames" / uid[:2] / uid


def candidate_record(cfg, uid, c, facts=None):
    """Materialize one executable candidate without changing frozen sources."""
    if not segmentation_allowed(c, cfg):
        raise ValueError("Excluded segmentation class")
    out = Path(cfg["output"])
    folder = dest(cfg, uid)
    facts = facts or read(folder / "facts.json")
    mask_ref = None
    mask_type = None
    if c["task"] != "radar_qa":
        with np.load(folder / "masks.npz") as z:
            if c["predicate"].get("version") == "multi-target-diversity-v1":
                from .multi_target_templates_v3 import answer_mask

                mask = answer_mask(c["predicate"], facts, z, cfg)
                mask_type = (
                    "semantic_relation_region"
                    if c["predicate"]["op"] == "semantic_span"
                    else "visible_instance_union"
                )
            elif c["_classes"] is not None:
                mask = np.isin(z["semantic"], c["_classes"])
                mask_type = "semantic_union"
            else:
                mask = np.zeros((160, 160), bool)
                for iid in c["target_ids"]:
                    mask |= z[iid].astype(bool)
                mask_type = "visible_instance_union"
        if not mask.any():
            return None
        mh = hashlib.sha256(uid.encode() + np.packbits(mask).tobytes()).hexdigest()[:24]
        mask_ref = "masks/targets/" + mh + ".png"
        mp = out / mask_ref
        mp.parent.mkdir(parents=True, exist_ok=True)
        if not mp.exists():
            Image.fromarray(mask.astype("uint8") * 255).save(mp)
    rec = {
        k: facts[k]
        for k in [
            "frame_uid",
            "split",
            "sequence",
            "scene",
            "place",
            "radar_index",
            "radar_ref",
            "radar_spec_id",
            "camera_index",
            "lidar_index",
            "sync",
        ]
    }
    rec.update({k: v for k, v in c.items() if not k.startswith("_") and k != "rank"})
    sampleid = digest([cfg["version"], uid, c["template_id"], c["predicate"]])[:24]
    numerical = c["subtask"] in [
        "distance_qa",
        "distance_referring",
        "distance_reasoning",
    ] or c.get("numeric_facts", {}).get("requires_lidar", False)
    blockers = ["distance_at_radar_time_unvalidated"] if numerical else []
    rec.update(
        sample_id=sampleid,
        mask_ref=mask_ref,
        mask_type=mask_type,
        mask_space="camera_aligned_160x160" if mask_ref else None,
        quality={
            "structural_checks": "passed",
            "measurement_checks": "pending" if numerical else "not_applicable",
            "automatic_gate_issues": blockers,
            "human_review": "pending",
            "split_overlap_audit": "pending",
            "formal_release_ready": False,
        },
        provenance={
            "config_version": cfg["version"],
            "facts_ref": str(folder / "facts.json"),
            "label_source": "rgb_sam2_lidar_pseudo_labels",
            "language_source": "template_v1.2",
            "source_context_id": facts["automatic_context_id"],
            "release_status": "draft_pending_judge_and_human_review",
        },
    )
    rec["sample_sha256"] = digest(rec)
    return rec


def prepare(cfg):
    validate_sampling(cfg)
    frozen = Path(cfg["output"]) / "config/build.json"
    if frozen.is_file():
        previous = read(frozen)
        for key in (
            "seed",
            "max_per_frame",
            "max_candidates_per_template",
            "max_relation_instances",
            "existence_positive_fraction",
            "quota",
            "allowed_templates",
        ):
            if previous.get(key) != cfg[key]:
                raise ValueError(
                    f"Changed {key} for an existing build. Select a new output and index_path."
                )
    out = Path(cfg["output"])
    out.mkdir(parents=True, exist_ok=True)
    for name in [
        "config",
        "manifests",
        "reports",
        "annotations",
        "judge",
        "review/events",
        "review/current",
    ]:
        (out / name).mkdir(parents=True, exist_ok=True)
    local = Path(cfg["index_path"]).parent
    local.mkdir(parents=True, exist_ok=True)
    snapshot = local / "source_index.sqlite3"
    if not snapshot.exists():
        with (
            sqlite3.connect(
                "file:" + cfg["source_index_path"] + "?mode=ro", uri=True
            ) as source,
            sqlite3.connect(snapshot) as target,
        ):
            source.backup(target)
    inp = Path(cfg["source_output"])
    sources = {}
    for rel in [
        "manifests/candidates_eligible.jsonl",
        "manifests/frame_exclusions_current.jsonl",
        "config/build.json",
        "config/calibration.json",
    ]:
        p = inp / rel
        target = out / "inputs" / rel
        if p.name == "candidates_eligible.jsonl":
            p = manifest_path(p.parent, p.name)
            target = manifest_path(target.parent, target.name)
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copyfile(p, target)
        if sha256(p) != sha256(target):
            raise ValueError("Source changed since frozen snapshot: " + rel)
        sources[str(p)] = sha256(p)
    atomic_json(out / "config/build.json", cfg)
    atomic_json(
        out / "reports/source_snapshot.json",
        {
            "created": time.time(),
            "files": sources,
            "source_index_snapshot": str(snapshot),
            "source_index_sha256": sha256(snapshot),
            "raw_data_modified": False,
            "distance_store_modified": False,
        },
    )
    return manifest_path(out / "inputs/manifests", "candidates_eligible.jsonl")


def frame_candidates(cfg, meta, db):
    import cv2

    cv2.setNumThreads(1)
    source = (
        Path(cfg["source_output"])
        / "frames"
        / meta["frame_uid"][:2]
        / meta["frame_uid"]
    )
    uid = meta["frame_uid"]
    folder = dest(cfg, uid)
    result_path = folder / "facts.json"
    if all(
        (folder / name).exists()
        for name in ["facts.json", "candidates.json", "status.json", "masks.npz"]
    ):
        return read(folder / "status.json")
    frame = read(source / "frame.json")
    auto = read(source / "automatic_distances_v3.json")
    if auto["distance_policy"] != "any_projected_point_principal_branch_v3":
        raise ValueError("Outdated projection")
    semantic = np.asarray(Image.open(source / "semantic_160.png")).copy()
    if semantic.shape != (160, 160) or semantic.max() > 7:
        raise ValueError("Invalid semantic map")
    rq = frame.get("radar_quality", {})
    if not (
        rq.get("rms", rq.get("iq_rms", 0)) > 1
        and rq.get("saturation_fraction", 1) < 0.005
    ):
        return {"status": "rejected", "reason": "radar_quality"}
    edits = (
        read(source / "mask_edits.json")
        if (source / "mask_edits.json").exists()
        else {}
    )
    indexed = {
        r["instance_id"]: dict(r)
        for r in db.execute("SELECT * FROM instances WHERE uid=?", (uid,))
    }
    objects = []
    arrays = {"semantic": semantic}
    hashes = {
        str(source / "frame.json"): sha256(source / "frame.json"),
        str(source / "automatic_distances_v3.json"): sha256(
            source / "automatic_distances_v3.json"
        ),
        str(source / "semantic_160.png"): sha256(source / "semantic_160.png"),
    }
    if edits:
        hashes[str(source / "mask_edits.json")] = sha256(source / "mask_edits.json")
    for original in frame["instances"]:
        obj = {**original, **edits.get(original["instance_id"], {})}
        iid = obj["instance_id"]
        idx = indexed[iid]
        mask_path = source / obj["mask_file"]
        mask_bytes = mask_path.read_bytes()
        im = cv2.imdecode(np.frombuffer(mask_bytes, dtype="uint8"), 0)
        if im is None or im.shape != (1080, 1920):
            raise ValueError("Invalid native mask " + iid)
        small = cv2.resize(im, (160, 160), interpolation=cv2.INTER_NEAREST) > 0
        arrays[iid] = small.astype("uint8")
        yy, xx = np.where(small)
        area = int(small.sum())
        centre = (
            [float((xx.mean() + 0.5) / 160), float((yy.mean() + 0.5) / 160)]
            if area
            else [
                (obj["box_xyxy"][0] + obj["box_xyxy"][2]) / 3840,
                (obj["box_xyxy"][1] + obj["box_xyxy"][3]) / 2160,
            ]
        )
        cid = obj["class_id"]
        agreement = float(np.mean(semantic[small] == cid)) if area else 0.0
        ap = auto["instances"][iid]
        n = ap["points"]
        distance = ap.get("candidate_distance_m")
        reason = []
        review_path = (
            Path(cfg["source_output"]) / "annotations/current" / f"{uid}_{iid}.json"
        )
        review = read(review_path) if review_path.exists() else None
        src = "automatic_point_count"
        pointref = {"file": str(source / "automatic_points_v3.npz"), "key": iid}
        if review:
            hashes[str(review_path)] = sha256(review_path)
            if review.get("decision") in ["discarded", "no_return"]:
                reason.append("human_discarded")
            if (
                not idx.get("projection_recheck")
                and review.get("decision") in ["accepted", "modified"]
                and review.get("distance_m") is not None
            ):
                distance = review["distance_m"]
                src = review.get("distance_source", "human_review")
                pointref = review.get("point_indices_ref", pointref)
        if n <= cfg["source_point_min_exclusive"]:
            reason.append("at_most_20_projected_points")
        if area < cfg["min_instance_pixels"]:
            reason.append("small_output_mask")
        if obj.get("sam_score", 0) < cfg["sam_score_min"]:
            reason.append("low_sam_score")
        if agreement < cfg["semantic_agreement_min"]:
            reason.append("semantic_conflict")
        if distance is None or not np.isfinite(distance) or distance <= 0:
            reason.append("missing_distance")
        in_range = bool(
            distance is not None and 0 < distance < frame["radar_max_range_m"]
        )
        if not in_range:
            reason.append("outside_radar_nominal_range")
        maskhash = hashlib.sha256(mask_bytes).hexdigest()
        hashes[str(mask_path)] = maskhash
        objects.append(
            {
                "instance_id": iid,
                "class": obj["class"],
                "class_id": cid,
                "centroid_uv": centre,
                "direction": direction(centre, cfg["direction_buffer"]),
                "box_xyxy": obj["box_xyxy"],
                "area_pixels": area,
                "sam_score": obj.get("sam_score"),
                "semantic_agreement": agreement,
                "source_mask": str(mask_path),
                "source_mask_sha256": maskhash,
                "mask_revision": obj.get("mask_revision", 0),
                "distance_m": distance,
                "distance_uncertainty_m": cfg["candidate_distance_margin_m"],
                "distance_margin_kind": "provisional_engineering_margin_not_measured_uncertainty",
                "distance_valid": not reason,
                "distance_valid_scope": "draft_candidate_only",
                "distance_at_radar_time_valid": False,
                "distance_source": src,
                "points": n,
                "iqr_m": ap.get("iqr_m"),
                "point_indices_ref": pointref,
                "eligible_target": not reason,
                "exclusion_reasons": reason,
                "quality_flags": obj.get("quality_flags", []),
                "distance_warnings": ap.get("warnings", []),
            }
        )
    complete = {}
    coverage = {}
    for cid in [4, 7]:
        union = np.zeros((160, 160), bool)
        for o in objects:
            if o["class_id"] == cid:
                union |= arrays[o["instance_id"]].astype(bool)
        gt = semantic == cid
        coverage[str(cid)] = float((union & gt).sum() / max(1, gt.sum()))
        complete[str(cid)] = bool(
            coverage[str(cid)] >= 0.8
            or (not gt.any() and not any(o["class_id"] == cid for o in objects))
        )
    facts = {
        k: frame[k]
        for k in [
            "frame_uid",
            "sequence",
            "scene",
            "place",
            "split",
            "radar_index",
            "camera_index",
            "lidar_index",
            "radar_ref",
            "radar_spec_id",
            "sync",
            "platform_motion",
            "radar_max_range_m",
            "radar_quality",
        ]
    }
    facts.update(
        instances=objects,
        instance_inventory_complete=complete,
        semantic_instance_coverage=coverage,
        source_rgb=str(source / "rgb.jpg"),
        source_semantic=str(source / "semantic_160.png"),
        source_hashes=hashes,
        distance_at_radar_time_valid=False,
        numeric_rqa_export_enabled=False,
        calibration_sha256=auto["calibration_sha256"],
        automatic_context_id=auto["context_id"],
    )
    options = candidates(facts, semantic, cfg)
    from .multi_target_templates_v3 import TEMPLATES
    from .multi_target_templates_v3 import candidates as multi_target_candidates

    enabled_extra = set(cfg["allowed_templates"]) & TEMPLATES.keys()
    if enabled_extra:
        options.extend(
            option
            for option in multi_target_candidates(facts, arrays, cfg)
            if option["template_id"] in enabled_extra
        )
    valid = []
    seen = set()
    counts = Counter()
    lookup = {o["instance_id"]: o for o in objects}
    for c in sorted(
        options, key=lambda c: digest([uid, c["template_id"], c["predicate"]])
    ):
        if c["template_id"] not in cfg["allowed_templates"]:
            raise ValueError("Forbidden template")
        if any(
            not lookup[i]["eligible_target"]
            for i in c["target_ids"] + c["reference_ids"]
        ):
            continue
        if c["template_id"] in ["R05", "R07", "R08"] and relation_issues(
            c["predicate"], facts, cfg
        ):
            continue
        key = digest([c["template_id"], c["predicate"]])
        if key in seen:
            continue
        seen.add(key)
        # Bound storage without adding paraphrases or shrinking the candidate universe.
        if counts[c["template_id"]] >= cfg["max_candidates_per_template"]:
            continue
        counts[c["template_id"]] += 1
        c["rank"] = digest([cfg["seed"], uid, c["template_id"], c["predicate"]])
        valid.append(c)
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / "masks.tmp"
    with tmp.open("wb") as h:
        np.savez_compressed(h, **arrays)
    tmp.replace(folder / "masks.npz")
    atomic_json(result_path, facts)
    atomic_json(folder / "candidates.json", valid)
    status = {
        "status": "prepared",
        "uid": uid,
        "split": frame["split"],
        "options": len(valid),
        "templates": dict(counts),
        "eligible_instances": sum(o["eligible_target"] for o in objects),
    }
    atomic_json(folder / "status.json", status)
    return status


def worker(cfg, manifest, w, n):
    os.environ["OMP_NUM_THREADS"] = "1"
    out = Path(cfg["output"])
    db = sqlite3.connect(
        "file:"
        + str(Path(cfg["index_path"]).parent / "source_index.sqlite3")
        + "?mode=ro",
        uri=True,
    )
    db.row_factory = sqlite3.Row
    work = [r for r in rows(manifest) if zlib.crc32(r["frame_uid"].encode()) % n == w]
    counts = Counter()
    started = time.time()
    for j, r in enumerate(work):
        try:
            status = frame_candidates(cfg, r, db)
            counts[status["status"]] += 1
        except Exception as e:
            counts["failed"] += 1
            atomic_json(
                out / "reports/frame_failures" / f"{r['frame_uid']}.json",
                {"frame_uid": r["frame_uid"], "error": repr(e)},
            )
        if j % 20 == 0 or j + 1 == len(work):
            atomic_json(
                out / f"reports/prepare_{w:02}.json",
                {
                    "worker": w,
                    "completed": j + 1,
                    "total": len(work),
                    "counts": dict(counts),
                    "elapsed_s": time.time() - started,
                    "status": "complete" if j + 1 == len(work) else "running",
                    "updated": time.time(),
                },
            )
    return dict(counts)


def generate(cfg, manifest):
    out = Path(cfg["output"])
    path = Path(cfg["index_path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA busy_timeout=60000")
    db.executescript("""CREATE TABLE IF NOT EXISTS samples(sample_id TEXT PRIMARY KEY,frame_uid TEXT,split TEXT,subtask TEXT,template_id TEXT,sequence TEXT,scene TEXT,record TEXT,judge_status TEXT DEFAULT 'pending',judge_json TEXT,auto_status TEXT DEFAULT 'pending',review_status TEXT DEFAULT 'pending',review_json TEXT,revision INTEGER DEFAULT 0);
    CREATE INDEX IF NOT EXISTS sample_filter ON samples(split,subtask,auto_status,review_status);
    CREATE INDEX IF NOT EXISTS sample_frame ON samples(frame_uid);
    DROP TABLE IF EXISTS candidate_pool;
    CREATE TABLE candidate_pool(rank TEXT PRIMARY KEY,uid TEXT,split TEXT,subtask TEXT,record TEXT);
    CREATE INDEX pool_task ON candidate_pool(split,subtask,rank);""")
    if db.execute("SELECT count(*) FROM samples").fetchone()[0]:
        raise ValueError(
            "Generation already exists; refusing to overwrite reviewable samples"
        )
    processed = 0
    for f in rows(manifest):
        p = dest(cfg, f["frame_uid"]) / "candidates.json"
        if not p.exists():
            continue
        options = read(p)
        db.executemany(
            "INSERT INTO candidate_pool VALUES(?,?,?,?,?)",
            [
                (
                    o["rank"],
                    f["frame_uid"],
                    f["split"],
                    o["subtask"],
                    json.dumps(o, ensure_ascii=False),
                )
                for o in options
            ],
        )
        processed += 1
        if processed % 1000 == 0:
            db.commit()
            atomic_json(
                out / "reports/generate_progress.json",
                {
                    "phase": "index_candidates",
                    "frames": processed,
                    "updated": time.time(),
                },
            )
    db.commit()
    available = {
        (r[0], r[1]): r[2]
        for r in db.execute(
            "SELECT split,subtask,count(*) FROM candidate_pool GROUP BY split,subtask"
        )
    }
    records = []
    perframe = Counter()
    pertask = set()
    existence = Counter()
    seenmask = {}
    factcache = {}
    for split in ["train", "val", "benchmark"]:
        for subtask in TASK_ORDER:
            goal = cfg["quota"][split][subtask]
            selected = 0
            positive_fraction = cfg["existence_positive_fraction"]
            existence_caps = {
                True: math.ceil(goal * positive_fraction),
                False: goal - math.floor(goal * positive_fraction),
            }
            for uid, raw in db.execute(
                "SELECT uid,record FROM candidate_pool WHERE split=? AND subtask=? ORDER BY rank",
                (split, subtask),
            ):
                if selected >= goal:
                    break
                if perframe[uid] >= cfg["max_per_frame"]:
                    continue
                c = json.loads(raw)
                if not segmentation_allowed(c, cfg):
                    continue
                semantic_key = (uid, c["template_id"], tuple(c["target_ids"]))
                if semantic_key in pertask:
                    continue
                if (
                    subtask == "existence"
                    and existence[(split, c["predicate"]["present"])]
                    >= existence_caps[c["predicate"]["present"]]
                ):
                    continue
                rec = candidate_record(cfg, uid, c)
                if rec is None:
                    continue
                records.append(rec)
                perframe[uid] += 1
                pertask.add(semantic_key)
                selected += 1
                if subtask == "existence":
                    existence[(split, c["predicate"]["present"])] += 1
            atomic_json(
                out / "reports/generate_progress.json",
                {
                    "phase": "select",
                    "split": split,
                    "subtask": subtask,
                    "selected": selected,
                    "goal": goal,
                    "total": len(records),
                    "updated": time.time(),
                },
            )
    for split in cfg["quota"]:
        selected = [r for r in records if r["split"] == split]
        if split == "train":
            for label, reason in [("base_train", False), ("reason_train", True)]:
                atomic_jsonl(
                    out / f"annotations/draft_{label}.jsonl",
                    (
                        r
                        for r in selected
                        if (r["task"] == "reasoning_segmentation") == reason
                    ),
                )
        else:
            atomic_jsonl(out / f"annotations/draft_{split}.jsonl", selected)
    for r in records:
        db.execute(
            "INSERT INTO samples(sample_id,frame_uid,split,subtask,template_id,sequence,scene,record) VALUES(?,?,?,?,?,?,?,?)",
            tuple(
                r[k]
                for k in [
                    "sample_id",
                    "frame_uid",
                    "split",
                    "subtask",
                    "template_id",
                    "sequence",
                    "scene",
                ]
            )
            + (json.dumps(r, ensure_ascii=False),),
        )
    db.commit()
    counts = Counter((r["split"], r["subtask"]) for r in records)
    if not records:
        raise ValueError(
            "No draft records generated. Check eligibility, quotas and input frames."
        )
    report = {
        "status": "generation_complete",
        "instructions": len(records),
        "independent_frames": len(perframe),
        "source_frames_prepared": processed,
        "template_counts": dict(Counter(r["template_id"] for r in records)),
        "quota": {
            s: {
                t: {
                    "target": n,
                    "available_candidates": available.get((s, t), 0),
                    "selected": counts[s, t],
                    "shortfall": max(0, n - counts[s, t]),
                }
                for t, n in q.items()
            }
            for s, q in cfg["quota"].items()
        },
        "formal_release_ready": False,
        "numeric_labels_are_provisional": True,
        "no_speed_tasks": True,
        "updated": time.time(),
    }
    atomic_json(out / "reports/generation.json", report)
    atomic_json(
        out / "reports/pipeline_status.json",
        {
            "phase": "generated_waiting_judge",
            "instructions": len(records),
            "updated": time.time(),
        },
    )
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["build", "prepare", "generate"])
    p.add_argument("--config", required=True)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    cfg = read(a.config)
    manifest = prepare(cfg)
    if a.command in ["build", "prepare"]:
        with ProcessPoolExecutor(max_workers=a.workers) as executor:
            jobs = [
                executor.submit(worker, cfg, str(manifest), i, a.workers)
                for i in range(a.workers)
            ]
            failed = 0
            for future in as_completed(jobs):
                counts = future.result()
                failed += counts.get("failed", 0)
                print("PREPARED", counts, flush=True)
            if failed:
                raise RuntimeError(
                    f"{failed} frame(s) failed preparation; see reports/frame_failures and rerun the build"
                )
    if a.command in ["build", "generate"]:
        generate(cfg, manifest)


if __name__ == "__main__":
    main()
