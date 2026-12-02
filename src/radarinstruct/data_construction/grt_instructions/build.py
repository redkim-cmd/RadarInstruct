"""Build three geographically disjoint instruction splits from frozen GRT quality scores."""

from collections import Counter, defaultdict, deque
from bisect import bisect_left, insort
from concurrent.futures import ProcessPoolExecutor
import argparse
import hashlib
import heapq
import io
import json
import os
from pathlib import Path
import sqlite3
import time

import h5py
import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq

from .tasks import TASKS, generate, multiple_choice, stable

SPLITS = ["train", "dev", "test", "benchmark"]
SHAPE = [64, 3, 4, 512]
FRAME_BYTES = 786432
ENCODING = "Q0,Q1,I0,I1 packed int16; complex=I+1j*Q; sample_swap=False"


def read(path):
    return json.loads(Path(path).read_text())


def dump(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def uid(sequence, index):
    return hashlib.sha256(f"{sequence}:{index}".encode()).hexdigest()[:20]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    tmp.replace(path)


def table(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    pq.write_table(pa.Table.from_pylist(records), tmp, compression="zstd")
    tmp.replace(path)


def frame_gap(cfg, split):
    value = float(
        cfg.get("minimum_frame_gap_s_by_split", {}).get(
            split, cfg["minimum_frame_gap_s"]
        )
    )
    if not np.isfinite(value) or value < 0:
        raise ValueError("Invalid temporal gap for " + split)
    return value


def active_splits(cfg):
    splits = cfg.get("active_splits", SPLITS)
    if not splits or len(set(splits)) != len(splits) or not set(splits) <= set(SPLITS):
        raise ValueError("Invalid active dataset splits")
    return list(splits)


def validate_sampling(cfg):
    if type(cfg.get("seed")) is not int:
        raise ValueError("Set seed to an integer in the build config")
    for key in (
        "max_semantic_combinations",
        "max_relation_instances",
        "max_instructions_per_frame",
    ):
        value = cfg.get(key)
        if type(value) is not int or value < 0:
            raise ValueError(f"Set {key} to a nonnegative integer (zero for no cap)")
    for key in ("minimum_frame_gap_s", "known_bad_frame_buffer_s"):
        value = cfg.get(key)
        if type(value) not in (int, float) or not np.isfinite(value) or value < 0:
            raise ValueError(f"Set {key} to a finite, nonnegative number of seconds")
    for split in active_splits(cfg):
        frame_gap(cfg, split)
        per_split = cfg.get("per_task_limit", {})
        value = per_split.get(split) if isinstance(per_split, dict) else None
        if type(value) is not int or value < 0:
            raise ValueError(f"Set per_task_limit.{split} to a nonnegative integer")
    if not isinstance(cfg.get("evaluation_test_places"), dict):
        raise ValueError(
            "Set evaluation_test_places to a mapping from scene to held-out places (or {})"
        )


def png(mask):
    b = io.BytesIO()
    Image.fromarray(mask.astype("uint8")).save(b, format="PNG")
    return b.getvalue()


def state(cfg, stage, **extra):
    save(
        Path(cfg["output"]) / "status.json",
        {"stage": stage, "pid": os.getpid(), "updated": time.time(), **extra},
    )


def freeze_sources(cfg):
    out = Path(cfg["output"])
    proof = out / "provenance"
    proof.mkdir(parents=True, exist_ok=True)
    target = proof / "source_frames.parquet"
    if target.exists():
        return pq.read_table(target).to_pylist(), read(proof / "exclusions.json")
    with sqlite3.connect(
        "file:" + cfg["source_distance_index"] + "?mode=ro", uri=True
    ) as db:
        source = []
        for u, seq, meta in db.execute(
            "SELECT uid,sequence,metadata FROM frames WHERE status='ready'"
        ):
            r = json.loads(meta)
            source.append(
                {
                    "frame_uid": u,
                    "sequence": seq,
                    "radar_index": r["radar_index"],
                    "camera_index": r["camera_index"],
                    "radar_time": r["sync"]["radar_time"],
                    "metadata_json": meta,
                }
            )
        exclusions = [
            {"frame_uid": u, "reason": "prior_whole_frame_exclusion:" + reason}
            for u, reason in db.execute("SELECT uid,reason FROM frame_exclusions")
        ]
    with sqlite3.connect(
        "file:" + cfg["source_rqa_index"] + "?mode=ro", uri=True
    ) as db:
        for u, decision in db.execute(
            "SELECT DISTINCT frame_uid,review_status FROM samples WHERE review_status IN ('rejected','modified')"
        ):
            exclusions.append({"frame_uid": u, "reason": "prior_human_" + decision})
        existing = [
            {"frame_uid": u, "split": s, "subtask": t, "sample_id": i}
            for u, s, t, i in db.execute(
                "SELECT frame_uid,split,subtask,sample_id FROM samples"
            )
        ]
    table(proof / "previous_instruction_samples.parquet", existing)
    if Path(cfg["grt_reviews"]).exists():
        inv = read(Path(cfg["pool"]) / "inventory.json")
        with sqlite3.connect("file:" + cfg["grt_reviews"] + "?mode=ro", uri=True) as db:
            for sid, decision in db.execute(
                "SELECT sid,decision FROM reviews WHERE experiment=? AND decision IN ('fail','unsure')",
                (inv["signature"],),
            ):
                seq, index = map(int, sid.split("-"))
                r = inv["sequences"][seq]
                exclusions.append(
                    {
                        "frame_uid": uid(r["sequence"], index),
                        "sequence": r["sequence"],
                        "radar_index": index,
                        "reason": "grt_human_" + decision,
                    }
                )
    table(target, source)
    save(proof / "exclusions.json", exclusions)
    save(
        proof / "source_freeze.json",
        {
            "source_frame_snapshot_sha256": sha(target),
            "previous_samples_sha256": sha(
                proof / "previous_instruction_samples.parquet"
            ),
            "exclusions_sha256": sha(proof / "exclusions.json"),
            "source_rqa_config_sha256": sha(
                Path(cfg["source_rqa"]) / "config/build.json"
            ),
            "source_databases_opened_read_only": True,
            "created": time.time(),
        },
    )
    return source, exclusions


def scan(cfg):
    out = Path(cfg["output"])
    config_path = out / "build_config.json"
    out.mkdir(parents=True, exist_ok=True)
    if config_path.exists() and read(config_path) != cfg:
        raise ValueError("Existing build configuration differs")
    save(config_path, cfg)
    if (out / "manifests/selected_frames.parquet").exists():
        return
    state(cfg, "scanning_sources")
    inv = read(Path(cfg["pool"]) / "inventory.json")
    sources, exclusions = freeze_sources(cfg)
    byuid = {r["frame_uid"]: r for r in sources}
    byseq = defaultdict(dict)
    for r in sources:
        byseq[r["sequence"]][r["radar_index"]] = r
    bad = defaultdict(list)
    for r in exclusions:
        s = byuid.get(r["frame_uid"], r)
        if s.get("sequence") is None:
            continue
        if "radar_time" in s:
            t = s["radar_time"]
        else:
            times = np.fromfile(Path(cfg["root"]) / s["sequence"] / "radar/ts", "<f8")
            if s["radar_index"] >= len(times):
                continue
            t = float(times[s["radar_index"]])
        bad[s["sequence"]].append(t)
    full = []
    selected = []
    removed = Counter()
    original = Counter()
    source_types = Counter()
    for row in inv["sequences"]:
        if not row["candidate_source_eligible"]:
            continue
        name = row["sequence"]
        base = Path(cfg["root"]) / name
        rt = np.fromfile(base / "radar/ts", "<f8")
        with h5py.File(
            Path(cfg["pool"]) / "sequences" / (name.replace("/", "__") + ".h5"), "r"
        ) as h:
            status = h["status"][:]
            whole = h["eligible_frame"][:]
            flags = h["eligible_classes"][:]
            bits = (flags.astype("u2") * (1 << np.arange(8))).sum(1).astype("u1")
            original[row["split"]] += int(whole.sum())
            supplement = flags[:, cfg["supplement_classes"]].any(1) & ~whole
            ids = np.flatnonzero((whole | supplement) & (status == 1))
            camera = h["camera_index"][:]
            miou = h["frame_miou"][:]
        if bad[name]:
            times = np.sort(bad[name])
            j = np.searchsorted(times, rt[ids]).clip(0, len(times) - 1)
            k = (j - 1).clip(0, len(times) - 1)
            close = (
                np.minimum(abs(times[j] - rt[ids]), abs(times[k] - rt[ids]))
                <= cfg["known_bad_frame_buffer_s"]
            )
            removed[name] += int(close.sum())
            ids = ids[~close]
        if not len(ids):
            continue
        records = []
        for index in ids:
            index = int(index)
            u = uid(name, index)
            existing = byseq[name].get(index)
            matched = bool(existing and existing["camera_index"] == int(camera[index]))
            r = {
                "frame_uid": u,
                "sequence": name,
                "scene": row["scene"],
                "place": row["place"],
                "split": (
                    "test"
                    if row["split"] == "benchmark"
                    and row["place"]
                    in cfg.get("evaluation_test_places", {}).get(row["scene"], [])
                    else cfg["split_mapping"][row["split"]]
                ),
                "source_split": row["split"],
                "radar_index": index,
                "camera_index": int(camera[index]),
                "radar_time": float(rt[index]),
                "whole": bool(whole[index]),
                "eligible_class_bits": int(bits[index]),
                "grt_frame_miou": float(miou[index]),
                "source_tier": "whole_core" if whole[index] else "class_supplement",
                "existing_facts": matched,
                "grt_pretraining_roles": row["grt_pretraining_roles"],
            }
            records.append(r)
            full.append(r)
        # Apply the split's source spacing; prefer exact-index frozen instance evidence
        # within a temporal window, then preserve the whole-frame core.
        gap = frame_gap(cfg, records[0]["split"])
        j = 0
        while j < len(records):
            end = j + 1
            while (
                end < len(records)
                and records[end]["radar_time"] < records[j]["radar_time"] + gap
            ):
                end += 1
            options = records[j:end]
            if cfg.get("annotate_new_candidates"):
                # Survey new frames rather than preferentially selecting old
                # annotations. Give rare pedestrians first access to a window.
                chosen = min(
                    options,
                    key=lambda r: (
                        not bool(r["eligible_class_bits"] & 16),
                        not r["whole"],
                        stable([cfg["seed"], r["frame_uid"]]),
                    ),
                )
            else:
                chosen = min(
                    options,
                    key=lambda r: (
                        not (r["existing_facts"] and r["eligible_class_bits"] & 144),
                        not r["whole"],
                        stable([cfg["seed"], r["frame_uid"]]),
                    ),
                )
            selected.append(chosen)
            source_types[chosen["source_tier"]] += 1
            t = chosen["radar_time"] + gap
            j = end
            # The chosen frame may lie near the end of its window.
            while j < len(records) and records[j]["radar_time"] < t:
                j += 1
    if not selected:
        raise ValueError("No eligible source frames found in the configured GRT pool")
    if (
        cfg.get("expected_whole_core_frames") is not None
        and sum(original.values()) != cfg["expected_whole_core_frames"]
    ):
        raise ValueError("GRT source pool differs from the expected frame count")
    places = defaultdict(set)
    for r in selected:
        places[r["split"]].add((r["scene"], r["place"]))
    assert all(
        not places[a] & places[b]
        for a, b in __import__("itertools").combinations(SPLITS, 2)
    )
    assert all(
        r["grt_pretraining_roles"] == ["test"]
        for r in selected
        if r["split"] in ["test", "benchmark"]
    )
    table(out / "manifests/source_frame_pool.parquet", full)
    table(out / "manifests/selected_frames.parquet", selected)
    save(
        out / "reports/source_selection.json",
        {
            "whole_core_original_by_source_split": dict(original),
            "original_whole_core_total": sum(original.values()),
            "source_candidate_frames_after_exclusions": len(full),
            "selected_temporally_thinned_frames": len(selected),
            "selected_by_split": dict(Counter(r["split"] for r in selected)),
            "selected_by_source_tier": dict(source_types),
            "excluded_near_known_bad_frames": dict(removed),
            "minimum_frame_gap_s": cfg["minimum_frame_gap_s"],
            "minimum_frame_gap_s_by_split": {s: frame_gap(cfg, s) for s in SPLITS},
            "geographic_groups_disjoint": True,
            "groups": {k: sorted(v) for k, v in places.items()},
            "benchmark_scope": cfg["benchmark_scope"],
            "teacher_selection_bias_present": True,
        },
    )
    save(
        out / "provenance/grt_identity.json",
        {
            "experiment_signature": inv["signature"],
            "weights_sha256": inv["weights_sha256"],
            "inventory_sha256": sha(Path(cfg["pool"]) / "inventory.json"),
            "quality": inv["configuration"]["quality"],
            "selection_source": "Large GRT scores only; labels remain independent camera/instance references",
        },
    )
    print(
        dump(
            {
                "stage": "scan_complete",
                "selected_frames": len(selected),
                "source_tiers": dict(source_types),
            }
        ),
        flush=True,
    )


def proposal_schema():
    return pa.schema(
        [
            ("sample_id", pa.string()),
            ("frame_uid", pa.string()),
            ("split", pa.string()),
            ("subtask", pa.string()),
            ("record_json", pa.string()),
            ("answer_mask_png", pa.binary()),
        ]
    )


def propose_sequence(args):
    cfg, name, frames = args
    out = Path(cfg["output"])
    stem = name.replace("/", "__")
    path = out / "candidates" / (stem + ".parquet")
    total_frames = len(frames)
    cached = []
    if path.exists():
        prior = read(out / "candidates" / (stem + ".json"))
        if prior["frames"] == total_frames:
            return prior
        # A task-specific source backfill only adds immutable frame UIDs.
        # Preserve completed survey work and annotate the missing frame evidence.
        cached = pq.read_table(path).to_pylist()
        frames = [
            f
            for f in frames
            if not (out / "evidence/frames" / (f["frame_uid"] + ".json")).exists()
        ]
    from radarinstruct.data_construction.rqa.common import SequenceReader

    reader = SequenceReader(cfg["root"], name)
    folder = Path(cfg["source_rqa"]) / "frames"
    counts = Counter(r["subtask"] for r in cached)
    errors = []
    values = cached
    evidence = []
    with h5py.File(Path(cfg["pool"]) / "sequences" / (stem + ".h5"), "r") as h:
        for f in frames:
            try:
                u = f["frame_uid"]
                idx = f["radar_index"]
                ci = f["camera_index"]
                semantic = reader.semantic(ci).copy()
                prediction = h["prediction"][idx]
                if semantic.shape != (160, 160) or semantic.max() > 7:
                    raise ValueError("Invalid semantic reference")
                fact_path = (
                    (Path(cfg["annotation_root"]) / "frames" / u[:2] / u / "facts.json")
                    if cfg.get("annotation_root")
                    else folder / u[:2] / u / "facts.json"
                )
                mask_path = fact_path.parent / "masks.npz"
                facts = None
                masks = {}
                has_facts = (
                    bool(cfg.get("annotation_root") and f["eligible_class_bits"] & 144)
                    or f["existing_facts"]
                )
                if has_facts and fact_path.exists() and mask_path.exists():
                    candidate = read(fact_path)
                    if candidate["camera_index"] != ci:
                        raise ValueError("Frozen camera index differs")
                    with np.load(mask_path, allow_pickle=False) as z:
                        if not np.array_equal(z["semantic"], semantic):
                            raise ValueError("Frozen semantic reference differs")
                        masks = {
                            key: z[key].copy() for key in z.files if key != "semantic"
                        }
                    facts = candidate
                elif cfg.get("annotation_root") and f["eligible_class_bits"] & 144:
                    raise ValueError(
                        "Required new instance annotation is incomplete: " + u
                    )
                eligible = h["eligible_classes"][idx]
                proposed = generate(semantic, prediction, eligible, facts, masks, cfg)
                if cfg.get("candidate_only"):
                    proposed = [c for c in proposed if c["subtask"] in cfg["tasks"]]
                frame_scores = {
                    k: h[k][idx].tolist()
                    for k in [
                        "iou",
                        "precision",
                        "recall",
                        "reference_pixels",
                        "predicted_pixels",
                        "intersection",
                    ]
                }
                frame_scores = {
                    k: [
                        None if isinstance(v, float) and not np.isfinite(v) else v
                        for v in vs
                    ]
                    for k, vs in frame_scores.items()
                }
                ev = {
                    **f,
                    "frame_scores": frame_scores,
                    "facts_ref": str(fact_path) if facts else None,
                    "facts_sha256": sha(fact_path) if facts else None,
                    "instance_masks_sha256": sha(mask_path) if facts else None,
                    "source_rgb": facts.get("source_rgb") if facts else None,
                    "camera_gap_ms": float(h["camera_gap_ms"][idx]),
                    "source_semantic_sha256": hashlib.sha256(
                        semantic.tobytes()
                    ).hexdigest(),
                    "source_prediction_sha256": hashlib.sha256(
                        prediction.tobytes()
                    ).hexdigest(),
                    "distance_at_radar_time_valid": bool(
                        facts and facts.get("distance_at_radar_time_valid")
                    ),
                    "numeric_rqa_export_enabled": bool(
                        facts and facts.get("numeric_rqa_export_enabled")
                    ),
                    "lidar_index": facts.get("lidar_index") if facts else None,
                    "sync": facts.get("sync") if facts else None,
                    "calibration_sha256": facts.get("calibration_sha256")
                    if facts
                    else None,
                }
                if cfg.get("candidate_only"):
                    from .distance_candidates import task_audit

                    ev["distance_task_audit"] = task_audit(
                        semantic, eligible, facts, masks, cfg, proposed
                    )
                evidence.append(ev)
                seen = set()
                for c in proposed:
                    sid = stable([cfg["version"], u, c["subtask"], c["predicate"]])[:24]
                    if sid in seen:
                        continue
                    seen.add(sid)
                    mask = c.pop("_mask")
                    encoded = png(mask.astype("u1") * 255) if mask is not None else None
                    c.update(
                        sample_id=sid,
                        frame_uid=u,
                        split=f["split"],
                        sequence=name,
                        scene=f["scene"],
                        place=f["place"],
                        radar_index=idx,
                        camera_index=ci,
                        source_tier=f["source_tier"],
                        evidence_ref=f"evidence/frames/{u}.json",
                        mask_ref=f"masks/{sid}.png" if encoded else None,
                        mask_sha256=hashlib.sha256(encoded).hexdigest()
                        if encoded
                        else None,
                        label_tier="auto_checked_lidar_proxy"
                        if c["requires_distance"]
                        else "auto_checked_independent_reference",
                        formal_release_ready=False,
                        distance_at_radar_time_valid=ev["distance_at_radar_time_valid"]
                        if c["requires_distance"]
                        else None,
                        numeric_rqa_export_enabled=ev["numeric_rqa_export_enabled"]
                        if c["requires_distance"]
                        else None,
                        distance_label_policy=cfg["distance_label_policy"]
                        if c["requires_distance"]
                        else None,
                    )
                    values.append(
                        {
                            "sample_id": sid,
                            "frame_uid": u,
                            "split": f["split"],
                            "subtask": c["subtask"],
                            "record_json": dump(c),
                            "answer_mask_png": encoded,
                        }
                    )
                    counts[c["subtask"]] += 1
            except Exception as error:
                errors.append({"frame_uid": f["frame_uid"], "error": repr(error)})
    reader.close()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    pq.write_table(
        pa.Table.from_pylist(values, schema=proposal_schema()), tmp, compression="zstd"
    )
    tmp.replace(path)
    for ev in evidence:
        save(out / "evidence/frames" / (ev["frame_uid"] + ".json"), ev)
    report = {
        "sequence": name,
        "frames": total_frames,
        "task_counts": dict(counts),
        "errors": errors,
    }
    save(out / "candidates" / (stem + ".json"), report)
    return report


def propose(cfg):
    out = Path(cfg["output"])
    selected = pq.read_table(out / "manifests/selected_frames.parquet").to_pylist()
    groups = defaultdict(list)
    for r in selected:
        groups[r["sequence"]].append(r)
    state(cfg, "generating_tasks", sequences=len(groups))
    reports = []
    jobs = [
        (cfg, name, rs) for name, rs in sorted(groups.items(), key=lambda x: -len(x[1]))
    ]
    with ProcessPoolExecutor(cfg["workers"]) as executor:
        for report in executor.map(propose_sequence, jobs):
            reports.append(report)
            print(
                dump(
                    {
                        "sequence": report["sequence"],
                        "tasks": report["task_counts"],
                        "errors": len(report["errors"]),
                    }
                ),
                flush=True,
            )
            state(
                cfg,
                "generating_tasks",
                completed_sequences=len(reports),
                sequences=len(groups),
            )
    save(
        out / "reports/proposals.json",
        {
            "sequences": reports,
            "errors": sum(len(r["errors"]) for r in reports),
            "task_counts": dict(
                sum((Counter(r["task_counts"]) for r in reports), Counter())
            ),
        },
    )
    if any(r["errors"] for r in reports):
        raise RuntimeError("Some reference frames failed; inspect proposals report")


def choose_balanced(
    pool,
    limit,
    usage,
    seed,
    *,
    max_instructions_per_frame,
    gap,
    frame_times=None,
    temporal=None,
):
    groups = defaultdict(list)
    for item in pool:
        r = item["record"]
        key = (
            str(r["answer_semantic"])
            if r["task"] == "radar_qa"
            else "+".join(map(str, sorted(set(r["class_ids"])))),
            r["stratum"],
            r["scene"],
        )
        if r.get("balance_sequences"):
            key = (*key, r["sequence"])
        groups[key].append(item)
    queues = {
        k: deque(
            sorted(
                v,
                key=lambda item: (
                    usage[item["frame_uid"]],
                    item["record"]["source_tier"] != "whole_core",
                    stable([seed, item["sample_id"]]),
                ),
            )
        )
        for k, v in groups.items()
    }
    heap = [(0, stable([seed, k]), k) for k in groups]
    heapq.heapify(heap)
    chosen = []
    used = set()
    while heap and len(chosen) < limit:
        n, tie, key = heapq.heappop(heap)
        queue = queues[key]
        while queue:
            item = queue.popleft()
            u = item["frame_uid"]
            if u in used or (
                max_instructions_per_frame and usage[u] >= max_instructions_per_frame
            ):
                continue
            if frame_times is not None and usage[u] == 0:
                seq, t = frame_times[u]
                times = temporal.setdefault(seq, [])
                j = bisect_left(times, t)
                if (j and t - times[j - 1] < gap - 1e-8) or (
                    j < len(times) and times[j] - t < gap - 1e-8
                ):
                    continue
                insort(times, t)
            chosen.append(item)
            used.add(u)
            usage[u] += 1
            break
        if queue:
            heapq.heappush(heap, (n + 1, tie, key))
    return chosen


def selection(cfg):
    out = Path(cfg["output"])
    state(cfg, "balancing_instructions")
    groups = defaultdict(list)
    frame_evidence = {}
    for path in sorted((out / "candidates").glob("*.parquet")):
        for item in pq.read_table(path).to_pylist():
            item["record"] = json.loads(item["record_json"])
            r = item["record"]
            if item["frame_uid"] not in frame_evidence:
                frame_evidence[item["frame_uid"]] = read(
                    out / "evidence/frames" / (item["frame_uid"] + ".json")
                )
            ev = frame_evidence[item["frame_uid"]]
            item["split"] = r["split"] = ev["split"]
            # Supplemental frames contribute their qualified rare categories,
            # rather than replacing the whole-frame core with common surfaces.
            if r["source_tier"] == "class_supplement":
                eligible_bits = ev["eligible_class_bits"]
                if not any(
                    c in cfg["supplement_classes"] and eligible_bits & (1 << c)
                    for c in r["class_ids"]
                ):
                    continue
            groups[item["split"], item["subtask"]].append(item)
    order = [
        "multi_target_reasoning",
        "multi_condition_referring",
        "spatial_reasoning",
        "distance_reasoning",
        "distance_qa",
        "distance_referring",
        "direction_referring",
        "semantic_single",
        "semantic_multi",
        "existence",
        "direction_qa",
    ]
    selected = []
    reports = {}
    frame_times = None
    if cfg.get("annotate_new_candidates"):
        frame_times = {
            r["frame_uid"]: (r["sequence"], r["radar_time"])
            for r in pq.read_table(
                out / "manifests/selected_frames.parquet"
            ).to_pylist()
        }
    for split in active_splits(cfg):
        usage = Counter()
        temporal = {}
        task_order = order
        if frame_times is not None:
            advanced = [
                t
                for t in order
                if t
                not in [
                    "existence",
                    "direction_qa",
                    "semantic_single",
                    "semantic_multi",
                ]
            ]
            task_order = sorted(
                advanced,
                key=lambda t: (
                    len({i["frame_uid"] for i in groups[split, t]}),
                    order.index(t),
                ),
            ) + ["semantic_single", "semantic_multi", "existence", "direction_qa"]
        for task in task_order:
            pool = groups[split, task]
            limit = cfg["per_task_limit"][split]
            chosen = choose_balanced(
                pool,
                limit,
                usage,
                cfg["seed"],
                max_instructions_per_frame=cfg["max_instructions_per_frame"],
                frame_times=frame_times,
                temporal=temporal,
                gap=frame_gap(cfg, split),
            )
            # Choices are assigned after selection, independently of the answer value.
            chosen.sort(
                key=lambda item: stable(
                    [cfg["seed"], "choice-order", item["sample_id"]]
                )
            )
            for i, item in enumerate(chosen):
                r = item["record"]
                if r["task"] == "radar_qa":
                    r = multiple_choice(r, i, cfg["seed"])
                item["record"] = r
                item["record_json"] = dump(r)
                selected.append(item)
            reports[split + "/" + task] = {
                "available_proposals": len(pool),
                "requested_cap": limit,
                "selected": len(chosen),
                "shortfall": max(0, limit - len(chosen)),
                "unique_frames": len({i["frame_uid"] for i in chosen}),
            }
    selected.sort(
        key=lambda item: (
            SPLITS.index(item["split"]),
            item["record"]["sequence"],
            item["record"]["radar_index"],
            item["subtask"],
            item["sample_id"],
        )
    )
    save(out / "reports/selection.json", reports)
    table(
        out / "manifests/selected_instructions.parquet",
        [{k: v for k, v in item.items() if k != "record"} for item in selected],
    )
    return selected


def rgb_audit_job(args):
    cfg, sequence, frames = args
    import cv2

    cv2.setNumThreads(1)
    out = Path(cfg["output"])
    result = []
    cap = None
    for ev in frames:
        u = ev["frame_uid"]
        target = out / "review/rgb" / (u + ".jpg")
        hashfile = out / "review/hash" / (u + ".json")
        if hashfile.exists():
            cached = read(hashfile)
            cached["split"] = ev["split"]
            result.append(cached)
            continue
        source = ev.get("source_rgb")
        if source and Path(source).exists():
            image = np.asarray(Image.open(source).convert("RGB"))
        else:
            if cap is None:
                cap = cv2.VideoCapture(
                    str(Path(cfg["root"]) / sequence / "_camera/video.avi")
                )
            cap.set(cv2.CAP_PROP_POS_FRAMES, ev["camera_index"])
            ok, bgr = cap.read()
            if (
                not ok
                or int(round(cap.get(cv2.CAP_PROP_POS_FRAMES)))
                != ev["camera_index"] + 1
            ):
                raise ValueError("RGB index decode failed: " + u)
            image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        im = Image.fromarray(image)
        im.thumbnail((640, 360))
        target.parent.mkdir(parents=True, exist_ok=True)
        im.save(target, "JPEG", quality=88)
        gray = np.asarray(
            Image.fromarray(image).convert("L").resize((32, 32)), np.float32
        )
        dct = cv2.dct(gray)[:8, :8]
        pb = dct > np.median(dct.ravel()[1:])
        ph = int.from_bytes(np.packbits(pb.ravel()).tobytes(), "big")
        small = np.asarray(Image.fromarray(image).convert("L").resize((9, 8)))
        dh = int.from_bytes(np.packbits(small[:, 1:] > small[:, :-1]).tobytes(), "big")
        raw = Path(cfg["root"]) / sequence / "radar/iq"
        with raw.open("rb") as f:
            f.seek(ev["radar_index"] * FRAME_BYTES)
            iq = f.read(FRAME_BYTES)
        if len(iq) != FRAME_BYTES:
            raise ValueError("Raw IQ truncated")
        r = {
            "frame_uid": u,
            "split": ev["split"],
            "sequence": sequence,
            "radar_time": ev["radar_time"],
            "phash": str(ph),
            "dhash": str(dh),
            "gray_thumbnail": np.asarray(
                Image.fromarray(image).convert("L").resize((16, 16))
            )
            .ravel()
            .tolist(),
            "radar_sha256": hashlib.sha256(iq).hexdigest(),
            "rgb_sha256": sha(target),
        }
        save(hashfile, r)
        result.append(r)
    if cap:
        cap.release()
    return result


def duplicate_audit(cfg, selected):
    out = Path(cfg["output"])
    state(cfg, "auditing_duplicate_frames")
    uids = {item["frame_uid"] for item in selected}
    groups = defaultdict(list)
    for u in sorted(uids):
        ev = read(out / "evidence/frames" / (u + ".json"))
        groups[ev["sequence"]].append(ev)
    hashes = []
    jobs = [
        (cfg, seq, sorted(rs, key=lambda r: r["radar_index"]))
        for seq, rs in groups.items()
    ]
    with ProcessPoolExecutor(cfg["workers"]) as executor:
        for rs in executor.map(rgb_audit_job, jobs):
            hashes.extend(rs)
    hashes.sort(key=lambda r: (SPLITS.index(r["split"]), r["frame_uid"]))
    iq = {}
    bands = defaultdict(list)
    blocked = {}
    pairs = []
    for r in hashes:
        u = r["frame_uid"]
        ph = int(r["phash"])
        matches = set()
        if r["radar_sha256"] in iq:
            matches.update(iq[r["radar_sha256"]])
        for b in range(5):
            matches.update(bands[(b, (ph >> (b * 13)) & 8191)])
        for other_idx in matches:
            other = hashes[other_idx]
            if other["split"] == r["split"] or other["frame_uid"] in blocked:
                continue
            exact = other["radar_sha256"] == r["radar_sha256"]
            visual = (
                (ph ^ int(other["phash"])).bit_count() <= 2
                and (int(r["dhash"]) ^ int(other["dhash"])).bit_count() <= 2
                and float(
                    np.mean(
                        abs(
                            np.array(r["gray_thumbnail"], float)
                            - np.array(other["gray_thumbnail"], float)
                        )
                    )
                )
                <= 1.5
            )
            if exact or visual:
                blocked[u] = (
                    "cross_split_exact_iq"
                    if exact
                    else "cross_split_near_identical_rgb"
                )
                pairs.append(
                    {"removed": u, "kept": other["frame_uid"], "reason": blocked[u]}
                )
                break
        index = len(iq.get("_ordered", []))
        iq.setdefault("_ordered", []).append(u)
        iq.setdefault(r["radar_sha256"], []).append(index)
        for b in range(5):
            bands[(b, (ph >> (b * 13)) & 8191)].append(index)
    filtered = [item for item in selected if item["frame_uid"] not in blocked]
    table(out / "manifests/frame_hashes.parquet", hashes)
    save(
        out / "reports/duplicate_audit.json",
        {
            "unique_frames_checked": len(hashes),
            "removed_frames": len(blocked),
            "removed_pairs": pairs,
            "remaining_instructions": len(filtered),
            "method": "exact raw IQ SHA256; 64-bit pHash<=2 AND dHash<=2 AND 16x16 gray MAE<=1.5 across splits",
            "scope_limit": "automated duplicate checks and named-place isolation; not proof that all trajectories are spatially disjoint",
        },
    )
    return filtered, {r["frame_uid"]: r for r in hashes}


def export_schema(cfg):
    fields = [
        (n, pa.string())
        for n in [
            "sample_id",
            "frame_uid",
            "split",
            "task",
            "subtask",
            "question",
            "answer",
            "answer_value",
            "correct_option",
            "options_json",
            "sequence",
            "scene",
            "radar_dtype",
            "radar_encoding",
            "mask_space",
            "review_category",
            "record_json",
            "facts_json",
            "label_tier",
            "radar_sha256",
        ]
    ]
    fields += [
        ("radar_index", pa.int64()),
        ("camera_index", pa.int64()),
        ("lidar_index", pa.int64()),
        ("radar_iq", pa.binary()),
        ("answer_mask_png", pa.binary()),
        ("radar_shape", pa.list_(pa.int32())),
        ("mask_shape", pa.list_(pa.int32())),
        ("radar_valid", pa.bool_()),
        ("requires_distance", pa.bool_()),
        ("distance_at_radar_time_valid", pa.bool_()),
        ("numeric_rqa_export_enabled", pa.bool_()),
    ]
    meta = {
        "rqa_schema_version": cfg["version"],
        "label_status": "auto_checked",
        "input_modalities": ["radar_iq", "question"],
        "reference_only_fields": ["facts_json", "record_json"],
        "distance_label_policy": cfg["distance_label_policy"],
        "benchmark_scope": cfg["benchmark_scope"],
        "formal_release_ready": False,
        "tasks": TASKS,
    }
    return pa.schema(fields, metadata={b"rqa": dump(meta).encode()})


def export(cfg, selected, hashes):
    out = Path(cfg["output"])
    state(cfg, "exporting_arrow")
    schema = export_schema(cfg)
    allcounts = Counter()
    unique = defaultdict(set)
    choices = defaultdict(Counter)
    classes = defaultdict(Counter)
    sources = Counter()
    files = {}
    table(
        out / "manifests/final_instructions.parquet",
        [{k: v for k, v in item.items() if k != "record"} for item in selected],
    )
    splits = active_splits(cfg)
    assert all(item["split"] in splits for item in selected)
    for split in splits:
        chosen = [item for item in selected if item["split"] == split]
        target = out / (split + ".arrow")
        temp = target.with_suffix(".partial.arrow")
        batches = []
        raw_cache = {}
        lastseq = None
        rawhandle = None
        with (
            temp.open("wb") as f,
            pa.ipc.new_stream(
                f, schema, options=pa.ipc.IpcWriteOptions(compression="zstd")
            ) as writer,
        ):
            manifest = out / "annotations" / (split + ".jsonl")
            manifest.parent.mkdir(parents=True, exist_ok=True)
            with manifest.with_suffix(".jsonl.tmp").open("w") as text:
                for item in chosen:
                    r = item["record"]
                    u = r["frame_uid"]
                    ev = read(out / r.get("evidence_ref", f"evidence/frames/{u}.json"))
                    if u not in raw_cache:
                        if lastseq != r["sequence"]:
                            if rawhandle:
                                rawhandle.close()
                            rawhandle = (
                                Path(cfg["root"]) / r["sequence"] / "radar/iq"
                            ).open("rb")
                            lastseq = r["sequence"]
                            raw_cache = {}
                        rawhandle.seek(r["radar_index"] * FRAME_BYTES)
                        raw = rawhandle.read(FRAME_BYTES)
                        if (
                            len(raw) != FRAME_BYTES
                            or hashlib.sha256(raw).hexdigest()
                            != hashes[u]["radar_sha256"]
                        ):
                            raise ValueError("IQ source changed after audit")
                        raw_cache = {u: raw}
                    raw = raw_cache[u]
                    mask = item["answer_mask_png"]
                    if mask:
                        mp = out / r["mask_ref"]
                        mp.parent.mkdir(parents=True, exist_ok=True)
                        mp.write_bytes(mask)
                    facts = {
                        **ev,
                        "review_rgb": str(out / "review/rgb" / (u + ".jpg")),
                        "model_input_rgb": False,
                        "model_input_lidar": False,
                    }
                    output = {
                        k: r.get(k)
                        for k in [
                            "sample_id",
                            "frame_uid",
                            "split",
                            "task",
                            "subtask",
                            "question",
                            "answer",
                            "answer_value",
                            "correct_option",
                            "sequence",
                            "scene",
                            "radar_index",
                            "camera_index",
                            "requires_distance",
                            "label_tier",
                            "distance_at_radar_time_valid",
                            "numeric_rqa_export_enabled",
                        ]
                    }
                    output.update(
                        options_json=dump(r.get("options", [])),
                        lidar_index=ev.get("lidar_index"),
                        radar_iq=raw,
                        radar_dtype="<i2",
                        radar_encoding=ENCODING,
                        radar_shape=SHAPE,
                        radar_sha256=hashes[u]["radar_sha256"],
                        radar_valid=True,
                        review_category="auto_checked",
                        answer_mask_png=mask,
                        mask_shape=[160, 160] if mask else None,
                        mask_space="camera_aligned_160x160" if mask else None,
                        record_json=dump(r),
                        facts_json=dump(facts),
                    )
                    batches.append(output)
                    text.write(dump(r) + "\n")
                    allcounts[split + "/" + r["subtask"]] += 1
                    unique[split].add(u)
                    if r["task"] == "radar_qa":
                        choices[split + "/" + r["subtask"]][r["answer"]] += 1
                    classes[split + "/" + r["subtask"]].update(
                        map(str, set(r["class_ids"]))
                    )
                    sources[r["source_tier"]] += 1
                    if len(batches) >= 32:
                        writer.write_batch(
                            pa.RecordBatch.from_pylist(batches, schema=schema)
                        )
                        batches = []
                if batches:
                    writer.write_batch(
                        pa.RecordBatch.from_pylist(batches, schema=schema)
                    )
            manifest.with_suffix(".jsonl.tmp").replace(manifest)
        if rawhandle:
            rawhandle.close()
        temp.replace(target)
        files[split] = {
            "path": str(target),
            "bytes": target.stat().st_size,
            "sha256": sha(target),
            "instructions": len(chosen),
            "unique_frames": len(unique[split]),
        }
    report = {
        "status": "constructed_auto_checked",
        "formal_release_ready": False,
        "files": files,
        "tasks": TASKS,
        "task_counts": dict(allcounts),
        "unique_frames": {k: len(v) for k, v in unique.items()},
        "source_tier_counts": dict(sources),
        "choice_answer_counts": {k: dict(v) for k, v in choices.items()},
        "target_class_counts": {k: dict(v) for k, v in classes.items()},
        "missing_tasks": [
            split + "/" + task
            for split in splits
            for task in TASKS
            if not allcounts[split + "/" + task]
        ],
        "notes": [
            "All QA answers are option letters; all segmentation answers have exactly one <SEG>.",
            "Labels are independent reference masks; Large GRT only selected frames/classes.",
            cfg["distance_label_policy"],
            cfg["benchmark_scope"],
            "Test and benchmark have automatic checks; independent human sign-off remains outstanding.",
        ],
        "updated": time.time(),
    }
    save(out / "dataset_report.json", report)
    state(
        cfg,
        "constructed_auto_checked",
        files=files,
        missing_tasks=report["missing_tasks"],
    )
    return report


def main():
    import fcntl

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = read(args.config)
    validate_sampling(cfg)
    out = Path(cfg["output"])
    out.mkdir(parents=True, exist_ok=True)
    if out.resolve() == Path(cfg["root"]).resolve() or out.resolve().is_relative_to(
        Path(cfg["root"]).resolve()
    ):
        raise ValueError("Output must be outside raw data")
    with (out / ".build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            scan(cfg)
            propose(cfg)
            chosen = selection(cfg)
            chosen, hashes = duplicate_audit(cfg, chosen)
            # Restore exact option balance after any cross-split duplicate removals.
            for split in SPLITS:
                for task in TASKS[:3]:
                    group = [
                        i
                        for i in chosen
                        if i["split"] == split and i["subtask"] == task
                    ]
                    group.sort(
                        key=lambda i: stable(
                            [cfg["seed"], "choice-order", i["sample_id"]]
                        )
                    )
                    for j, item in enumerate(group):
                        r = json.loads(item["record_json"])
                        r["question"] = r["question"].split("\n")[0]
                        r = multiple_choice(r, j, cfg["seed"])
                        item["record"] = r
                        item["record_json"] = dump(r)
            export(cfg, chosen, hashes)
        except BaseException as error:
            state(cfg, "failed", error=repr(error))
            raise


if __name__ == "__main__":
    main()
