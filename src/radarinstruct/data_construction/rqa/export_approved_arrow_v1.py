"""Snapshot effective approvals, balance without replacement, and embed IQ in Arrow.

Writes two IPC streams, with no dependency on the source dataset for training.
Review decisions, original split assignments and measurement validity are immutable.
An undersupplied approved pool is exported in full and reported as a shortfall.
"""

import argparse
import hashlib
import io
import json
import math
import os
import re
import shutil
import sqlite3
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pyarrow as pa
from PIL import Image

from .common import atomic_json, atomic_jsonl, sha256
from .review_annotations_v2 import REVIEW_CATEGORY_SQL, apply_review, review_category
from .sampling import integer

TASKS = [
    "existence",
    "direction_qa",
    "distance_qa",
    "semantic_single",
    "semantic_multi",
    "direction_referring",
    "distance_referring",
    "distance_reasoning",
    "spatial_reasoning",
    "multi_target_reasoning",
]
SHAPE = [64, 3, 4, 512]
FRAME_BYTES = int(np.prod(SHAPE)) * 2
ENCODING = "Q0,Q1,I0,I1 packed int16; complex=I+1j*Q; sample_swap=False"
LAYERS = {
    "existence": ["answer_semantic", "class", "template", "region"],
    "direction_qa": ["answer_semantic", "class", "region"],
    "distance_qa": [
        "answer_format",
        "answer_semantic",
        "class",
        "condition",
        "distance_bin",
    ],
    "semantic_single": ["class"],
    "semantic_multi": ["class_count", "class"],
    "direction_referring": ["class", "direction", "target_count"],
    "distance_referring": ["class", "target_count", "condition", "distance_bin"],
    "distance_reasoning": ["extreme", "class", "template", "distance_bin", "direction"],
    "spatial_reasoning": ["class", "relation", "reference_classes"],
    "multi_target_reasoning": [
        "template",
        "class",
        "relation",
        "target_count",
        "reference_classes",
    ],
}


def dump(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def digest(value):
    return hashlib.sha256(dump(value).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def load_rows(snapshot):
    with sqlite3.connect("file:" + str(snapshot) + "?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        counts = [
            dict(r)
            for r in db.execute(f"""SELECT split,subtask,
            {REVIEW_CATEGORY_SQL} AS category,count(*) AS n FROM samples
            GROUP BY split,subtask,category ORDER BY split,subtask,category""")
        ]
        result = []
        for row in db.execute(
            f"SELECT * FROM samples WHERE ({REVIEW_CATEGORY_SQL})='passed' ORDER BY sample_id"
        ):
            item = dict(row)
            item["review"] = json.loads(item["review_json"] or "{}")
            item["r"] = apply_review(json.loads(item["record"]), item["review"])
            assert all(
                item[k] == item["r"][k]
                for k in ["sample_id", "frame_uid", "split", "subtask"]
            )
            result.append(item)
    return result, counts


@lru_cache(maxsize=1024)
def facts(path):
    return read(path)


def validate_stratification(cfg):
    policy = cfg.get("export_stratification")
    if not isinstance(policy, dict):
        raise ValueError(
            "Set export_stratification.distance_edges_m and export_stratification.target_count_overflow"
        )
    edges = policy.get("distance_edges_m")
    if (
        not isinstance(edges, list)
        or not edges
        or any(
            type(edge) not in (int, float) or not math.isfinite(edge) or edge < 0
            for edge in edges
        )
        or any(low >= high for low, high in zip(edges, edges[1:]))
    ):
        raise ValueError(
            "Set export_stratification.distance_edges_m to strictly increasing, finite nonnegative metre values"
        )
    integer(
        policy.get("target_count_overflow"),
        "export_stratification.target_count_overflow",
        1,
    )


def distance_bin(distance, edges):
    if distance is None or not math.isfinite(distance):
        return "not_available"
    if distance < edges[0]:
        return f"<{edges[0]}m"
    for lower, upper in zip(edges, edges[1:]):
        if distance < upper:
            return f"[{lower},{upper})m"
    return f">={edges[-1]}m"


def features(item, cfg):
    edges = cfg["export_stratification"]["distance_edges_m"]
    overflow = cfg["export_stratification"]["target_count_overflow"]
    r = item["r"]
    p = r["predicate"]
    base = p.get("base", p)
    text = r["answer"].strip().rstrip("。.!！ ")
    edited = item["review"].get("changes", {})
    classes = p.get("class_ids", [base["class_id"]] if "class_id" in base else [])
    # Answer edits are authoritative. Match Chinese class names in the effective text.
    if "answer" in edited:
        named = [i for i, name in enumerate(cfg["class_names"]) if name in text]
        if named:
            classes = named
    cls = "+".join(map(str, sorted(classes))) or "unspecified"
    condition = p.get("condition", base.get("distance_m"))
    relation = p.get("relation") or "+".join(p.get("relations", []))
    if not relation:
        relation = ":".join(
            str(p[k])
            for k in ["op", "field", "axis", "which", "rank", "near_class", "far_class"]
            if k in p
        )
    dirs = p.get("direction", base.get("direction"))
    distances = []
    if r["subtask"].startswith("distance") or r.get("numeric_facts", {}).get(
        "requires_lidar"
    ):
        f = facts(r["provenance"]["facts_ref"])
        targets = [
            o for o in f["instances"] if o["instance_id"] in r.get("target_ids", [])
        ]
        distances = [
            float(o["distance_m"]) for o in targets if o.get("distance_m") is not None
        ]
        if dirs is None:
            dirs = (
                "+".join(
                    map(
                        str,
                        sorted(
                            set(
                                o["direction"]
                                for o in targets
                                if o.get("direction") is not None
                            )
                        ),
                    )
                )
                or None
            )
    fmt = "segmentation" if r["task"] != "radar_qa" else "categorical"
    answer_semantic = text
    if r["subtask"] == "existence":
        answer_semantic = (
            "negative"
            if text in ["不存在", "没有", "否", "无"]
            else "positive"
            if text in ["存在", "有", "是"]
            else "edited:" + text
        )
    elif r["subtask"] == "direction_qa":
        answer_semantic = r["template_id"] + ":" + text
    elif r["subtask"] == "distance_qa":
        if r["template_id"] == "Q06":
            fmt = "boolean"
            answer_semantic = (
                "yes"
                if text in ["是", "满足", "是的"]
                else "no"
                if text in ["否", "不满足", "不是"]
                else "edited:" + text
            )
        else:
            fmt = "numeric"
            m = re.search(r"(-?\d+(?:\.\d+)?)\s*(?:m|米)", text)
            value = (
                float(m.group(1)) if m else r.get("numeric_facts", {}).get("distance_m")
            )
            answer_semantic = distance_bin(value, edges)
    elif r["task"] != "radar_qa":
        answer_semantic = cls
    refs = r.get("reference_ids", [])
    ref_classes = "+".join(sorted(set(i.split("_")[0] for i in refs))) or "none"
    n = len(r.get("target_ids", []))
    return {
        "answer_semantic": answer_semantic,
        "answer_format": fmt,
        "class": cls,
        "class_count": str(len(classes)),
        "template": r["template_id"],
        "region": str(p.get("region", "not_applicable")),
        "direction": str(dirs),
        "target_count": "semantic"
        if n == 0 and r["task"] != "radar_qa"
        else str(n)
        if n < overflow
        else f"{overflow}+",
        "condition": dump(condition) if condition else "none",
        "distance_bin": distance_bin(float(np.median(distances)), edges)
        if distances
        else "not_applicable",
        "extreme": str(p.get("which", "none")),
        "relation": relation,
        "reference_classes": ref_classes,
        "scene": r["scene"],
        "sequence": r["sequence"],
        "frame_uid": r["frame_uid"],
        "effective_answer_text": text,
        "has_human_edit": str(bool(edited)),
    }


def fair_quotas(groups, total, tie_key):
    """Equal, capacity-constrained water filling; never oversample a stratum."""
    sizes = {k: len(v) for k, v in groups.items()}
    if total == sum(sizes.values()):
        return sizes
    low, high = 0, max(sizes.values()) + 1
    while high - low > 1:
        middle = (low + high) // 2
        if sum(min(n, middle) for n in sizes.values()) <= total:
            low = middle
        else:
            high = middle
    quotas = {k: min(n, low) for k, n in sizes.items()}
    remaining = total - sum(quotas.values())
    keys = sorted((k for k in sizes if quotas[k] < sizes[k]), key=tie_key)
    for k in keys[:remaining]:
        quotas[k] += 1
    assert sum(quotas.values()) == total
    return quotas


def select_balanced(pool, total, layers, seed, frame_usage, prefix=()):
    if total == len(pool):
        return list(pool)
    if not layers:
        return sorted(
            pool,
            key=lambda i: (frame_usage[i["frame_uid"]], digest([seed, i["sample_id"]])),
        )[:total]
    layer, *tail = layers
    groups = defaultdict(list)
    for item in pool:
        groups[item["features"][layer]].append(item)
    tie = lambda k: (
        (frame_usage[k] if layer == "frame_uid" else 0),
        digest([seed, prefix, layer, k]),
    )
    quotas = fair_quotas(groups, total, tie)
    chosen = []
    for k in sorted(groups):
        if quotas[k]:
            chosen.extend(
                select_balanced(
                    groups[k], quotas[k], tail, seed, frame_usage, prefix + (layer, k)
                )
            )
    return chosen


def distribution(pool):
    dimensions = set().union(*(item["features"] for item in pool)) if pool else set()
    return {
        key: dict(sorted(Counter(i["features"][key] for i in pool).items()))
        for key in sorted(dimensions)
        if key != "frame_uid"
    }


def plan(cfg, destination, seed, train_quota, benchmark_quota, reuse_snapshot=False):
    integer(seed, "--seed")
    integer(train_quota, "--train-quota")
    integer(benchmark_quota, "--benchmark-quota")
    validate_stratification(cfg)
    provenance = destination / "provenance"
    snapshot = provenance / "review_snapshot.sqlite3"
    if reuse_snapshot:
        if not snapshot.is_file():
            raise FileNotFoundError(snapshot)
        previous = read(provenance / "build_config.json")
        source_cfg = {
            key: value for key, value in cfg.items() if key != "export_stratification"
        }
        if {
            key: value
            for key, value in previous.items()
            if key != "export_stratification"
        } != source_cfg:
            raise ValueError(
                "Source configuration differs from the frozen review snapshot"
            )
        assert not list(destination.glob("*.arrow")), (
            "Reselection must precede completed Arrow files"
        )
        assert not list(destination.glob("*.partial")), (
            "Stop the writer and remove its incomplete files first"
        )
    else:
        destination.mkdir(parents=True, exist_ok=False)
        provenance.mkdir()
        with (
            sqlite3.connect(
                "file:" + cfg["index_path"] + "?mode=ro", uri=True
            ) as source,
            sqlite3.connect(snapshot) as target,
        ):
            source.backup(target)
        atomic_json(provenance / "build_config.json", cfg)
    items, counts = load_rows(snapshot)
    groups = defaultdict(list)
    for item in items:
        item["features"] = features(item, cfg)
        groups[item["split"], item["subtask"]].append(item)
    selected = []
    audits = {}
    usage = Counter()
    shortfalls = []
    for split in ["train", "val", "benchmark"]:
        for task in TASKS:
            pool = groups[split, task]
            requested = (
                len(pool)
                if split == "val"
                else train_quota
                if split == "train"
                else benchmark_quota
            )
            n = min(requested, len(pool))
            chosen = (
                pool
                if split == "val"
                else select_balanced(
                    pool,
                    n,
                    LAYERS[task] + ["scene", "sequence", "frame_uid"],
                    seed,
                    usage,
                )
            )
            assert len(chosen) == n and len({i["sample_id"] for i in chosen}) == n
            usage.update(i["frame_uid"] for i in chosen)
            selected.extend(chosen)
            audits[split + "/" + task] = {
                "approved_available": len(pool),
                "requested": requested,
                "selected": n,
                "shortfall": requested - n,
                "hierarchy": LAYERS[task] + ["scene", "sequence", "frame_uid"],
                "available_distribution": distribution(pool),
                "selected_distribution": distribution(chosen),
                "retained_fraction": n / len(pool) if pool else 0,
                "unique_frames": len({i["frame_uid"] for i in chosen}),
                "balancing_capacity_limited": split != "val" and n >= 0.9 * len(pool),
            }
            if n < requested:
                shortfalls.append(
                    {
                        "split": split,
                        "subtask": task,
                        "requested": requested,
                        "available": len(pool),
                        "shortfall": requested - n,
                    }
                )
            print(
                dump(
                    {
                        "phase": "selection",
                        "split": split,
                        "task": task,
                        "available": len(pool),
                        "selected": n,
                    }
                ),
                flush=True,
            )
    selected.sort(
        key=lambda i: (
            ["train", "val", "benchmark"].index(i["split"]),
            i["r"]["sequence"],
            i["r"]["radar_index"],
            i["subtask"],
            i["sample_id"],
        )
    )
    atomic_jsonl(
        destination / "selection.jsonl",
        (
            {
                "sample_id": i["sample_id"],
                "split": i["split"],
                "subtask": i["subtask"],
                "frame_uid": i["frame_uid"],
                "revision": i["revision"],
                "source_sample_sha256": i["r"]["sample_sha256"],
                "effective_record_sha256": digest(i["r"]),
                "features": i["features"],
            }
            for i in selected
        ),
    )
    atomic_json(destination / "balance_report.json", audits)
    report = {
        "snapshot_created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": seed,
        "export_stratification": cfg["export_stratification"],
        "train_quota_per_subtask": train_quota,
        "benchmark_quota_per_subtask": benchmark_quota,
        "eligibility": "effective review_category=passed; human rejections override automatic passes",
        "counts": dict(Counter(i["split"] for i in selected)),
        "source_counts": counts,
        "shortfalls": shortfalls,
        "split_assignments_changed": False,
        "sampling_with_replacement": False,
        "validation": "all approved validation samples; no balancing or downsampling",
        "snapshot_sha256": sha256(snapshot),
        "selection_sha256": sha256(destination / "selection.jsonl"),
        "balance_method": "hierarchical equal-capacity water filling, deterministic SHA256 tie breaks, then scene/sequence/frame coverage",
    }
    if reuse_snapshot:
        atomic_json(provenance / "build_config.json", cfg)
    atomic_json(destination / "selection_report.json", report)
    return report


def schema(destination):
    strings = [
        "sample_id",
        "frame_uid",
        "split",
        "task",
        "subtask",
        "template_id",
        "question",
        "answer",
        "sequence",
        "scene",
        "place",
        "radar_spec_id",
        "radar_ref",
        "radar_dtype",
        "radar_encoding",
        "radar_sha256",
        "radar_spec_json",
        "radar_meta_json",
        "mask_type",
        "mask_space",
        "mask_sha256",
        "target_support_mask_sha256",
        "source_semantic_sha256",
        "review_category",
        "auto_status",
        "review_status",
        "record_json",
        "facts_json",
        "review_json",
        "judge_json",
        "balance_features_json",
    ]
    fields = [(name, pa.string()) for name in strings]
    fields += [
        (name, pa.int64())
        for name in ["radar_index", "camera_index", "lidar_index", "review_revision"]
    ]
    fields += [
        (name, pa.binary())
        for name in [
            "radar_iq",
            "answer_mask_png",
            "target_support_mask_png",
            "source_semantic_png",
        ]
    ]
    fields += [(name, pa.list_(pa.int32())) for name in ["radar_shape", "mask_shape"]]
    fields += [
        (name, pa.list_(pa.string())) for name in ["target_ids", "reference_ids"]
    ]
    fields += [
        ("radar_valid", pa.bool_()),
        ("distance_at_radar_time_valid", pa.bool_()),
        ("numeric_rqa_export_enabled", pa.bool_()),
        ("requires_distance", pa.bool_()),
    ]
    metadata = {
        "rqa_schema_version": "approved-arrow-v1",
        "format": "Arrow IPC stream; zstd",
        "selection": read(destination / "selection_report.json"),
        "iq": {
            "dtype": "<i2",
            "raw_shape": SHAPE,
            "complex_shape": [64, 3, 4, 256],
            "encoding": ENCODING,
        },
        "mask": {
            "shape": [160, 160],
            "encoding": "PNG uint8 0/255",
            "coordinates": "camera-aligned image plane; not radar BEV",
        },
        "reference_only_fields": [
            "source_semantic_png",
            "target_support_mask_png",
            "facts_json",
        ],
        "status": "approved review snapshot; existing measurement flags preserved",
    }
    return pa.schema(fields, metadata={b"rqa": dump(metadata).encode()})


@lru_cache(maxsize=32)
def radar_source(ref):
    directory = Path(ref).parent
    meta = read(directory / "meta.json")
    spec = read(directory / "radar.json")
    assert (
        meta["iq"]["shape"] == SHAPE
        and meta["iq"]["format"] == "raw"
        and np.dtype(meta["iq"]["type"]) == np.dtype("i2")
    )
    assert spec["shape"] == [64, 3, 4, 256]
    n = (directory / "valid").stat().st_size
    assert (directory / "ts").stat().st_size == n * 8
    assert Path(ref).stat().st_size == n * FRAME_BYTES
    return (
        (directory / "valid").read_bytes(),
        np.fromfile(directory / "ts", "<f8"),
        meta,
        spec,
    )


@lru_cache(maxsize=96)
def radar_payload(ref, index):
    valid, ts, meta, spec = radar_source(ref)
    assert 0 <= index < len(valid) and valid[index] == 1, (ref, index, "invalid radar")
    # Close each source promptly; the dataset contains more sequences than the
    # server's per-process descriptor limit. Cached payloads still reuse frames.
    with Path(ref).open("rb") as source:
        source.seek(index * FRAME_BYTES)
        data = source.read(FRAME_BYTES)
    assert len(data) == FRAME_BYTES
    return (
        data,
        hashlib.sha256(data).hexdigest(),
        float(ts[index]),
        dump(meta),
        dump(spec),
    )


def png(array):
    output = io.BytesIO()
    Image.fromarray(array).save(output, format="PNG")
    return output.getvalue()


def checked_mask(blob, binary=True):
    with Image.open(io.BytesIO(blob)) as im:
        array = np.asarray(im)
    assert array.shape == (160, 160) and array.dtype == np.uint8
    if binary:
        assert set(np.unique(array)) <= {0, 255} and array.any()
    else:
        assert array.max() <= 7
    return array


@lru_cache(maxsize=128)
def frame_arrays(path):
    with np.load(Path(path).parent / "masks.npz", allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def asset_row(item):
    r = item["r"]
    f = facts(r["provenance"]["facts_ref"])
    assert f["frame_uid"] == r["frame_uid"] and f["split"] == r["split"]
    assert f["automatic_context_id"] == r["provenance"]["source_context_id"]
    data, iq_hash, timestamp, meta, spec = radar_payload(
        r["radar_ref"], r["radar_index"]
    )
    assert abs(timestamp - r["sync"]["radar_time"]) < 1e-6
    mask = None
    if r.get("mask_ref"):
        mask = (Path(item["source_output"]) / r["mask_ref"]).read_bytes()
        checked_mask(mask)
        if r.get("mask_sha256"):
            assert hashlib.sha256(mask).hexdigest() == r["mask_sha256"]
    assert (mask is not None) == (r["task"] != "radar_qa")
    support = None
    if r.get("target_support_mask_ref"):
        support = (
            Path(item["source_output"]) / r["target_support_mask_ref"]
        ).read_bytes()
        checked_mask(support)
        edited = r.get("reviewed_mask", {})
        if edited.get("scope") == "target_support":
            assert hashlib.sha256(support).hexdigest() == edited["sha256"]
    elif r.get("target_ids"):
        arrays = frame_arrays(r["provenance"]["facts_ref"])
        support_array = np.zeros((160, 160), bool)
        for iid in r["target_ids"]:
            support_array |= arrays[iid].astype(bool)
        support = png(support_array.astype("uint8") * 255)
        checked_mask(support)
    semantic = Path(f["source_semantic"]).read_bytes()
    checked_mask(semantic, False)
    assert (
        hashlib.sha256(semantic).hexdigest() == f["source_hashes"][f["source_semantic"]]
    )
    requires_distance = r["subtask"].startswith("distance") or bool(
        r.get("numeric_facts", {}).get("requires_lidar")
    )
    output = {
        key: r.get(key)
        for key in [
            "sample_id",
            "frame_uid",
            "split",
            "task",
            "subtask",
            "template_id",
            "question",
            "answer",
            "sequence",
            "scene",
            "place",
            "radar_spec_id",
            "radar_ref",
            "mask_type",
            "mask_space",
            "radar_index",
            "camera_index",
            "lidar_index",
            "target_ids",
            "reference_ids",
        ]
    }
    output.update(
        radar_iq=data,
        radar_sha256=iq_hash,
        radar_shape=SHAPE,
        radar_dtype="<i2",
        radar_encoding=ENCODING,
        radar_spec_json=spec,
        radar_meta_json=meta,
        radar_valid=True,
        answer_mask_png=mask,
        mask_sha256=hashlib.sha256(mask).hexdigest() if mask else None,
        mask_shape=[160, 160] if mask else None,
        target_support_mask_png=support,
        target_support_mask_sha256=hashlib.sha256(support).hexdigest()
        if support
        else None,
        source_semantic_png=semantic,
        source_semantic_sha256=hashlib.sha256(semantic).hexdigest(),
        record_json=dump(r),
        facts_json=dump(f),
        review_json=item["review_json"],
        judge_json=item["judge_json"],
        review_category=review_category(
            item["auto_status"], item["review_status"], item["revision"]
        ),
        auto_status=item["auto_status"],
        review_status=item["review_status"],
        review_revision=item["revision"],
        balance_features_json=dump(item["features"]),
        requires_distance=requires_distance,
        distance_at_radar_time_valid=f.get("distance_at_radar_time_valid")
        if requires_distance
        else None,
        numeric_rqa_export_enabled=f.get("numeric_rqa_export_enabled")
        if requires_distance
        else None,
    )
    assert output["review_category"] == "passed"
    return output


def selected_items(destination, cfg):
    items, _ = load_rows(destination / "provenance/review_snapshot.sqlite3")
    lookup = {i["sample_id"]: i for i in items}
    result = []
    with (destination / "selection.jsonl").open() as f:
        for line in f:
            s = json.loads(line)
            item = lookup[s["sample_id"]]
            assert digest(item["r"]) == s["effective_record_sha256"]
            assert item["revision"] == s["revision"]
            item.update(features=s["features"], source_output=cfg["output"])
            result.append(item)
    assert len({i["sample_id"] for i in result}) == len(result)
    return result


EOS = b"\xff\xff\xff\xff\x00\x00\x00\x00"


def batch_stream_parts(batch, arrow_schema, options):
    """Serialize one compressed batch, separating its schema and record message.

    The schema has no dictionary fields. Each continuation is a complete IPC
    record-batch message with its own compression metadata and 8-byte alignment.
    """
    buffer = pa.BufferOutputStream()
    with pa.ipc.new_stream(buffer, arrow_schema, options=options) as writer:
        writer.write_batch(batch)
    encoded = buffer.getvalue()
    stream = pa.BufferReader(encoded)
    assert pa.ipc.read_message(stream).type == "schema"
    header_end = stream.tell()
    assert pa.ipc.read_message(stream).type == "record batch"
    record_end = stream.tell()
    assert encoded.slice(record_end).to_pybytes() == EOS
    return encoded.slice(0, header_end), encoded.slice(
        header_end, record_end - header_end
    )


def resumable_prefix(path, arrow_schema, selected):
    """Accept only a complete IPC prefix with the exact frozen sample order."""
    if not path.exists():
        return 0
    with path.open("rb") as handle:
        handle.seek(-8, os.SEEK_END)
        assert handle.read() == EOS, (
            "Incomplete IPC message: preserve file for recovery"
        )
    completed = 0
    with pa.memory_map(str(path), "r") as source:
        reader = pa.ipc.open_stream(source)
        assert reader.schema.equals(arrow_schema, check_metadata=True)
        for batch in reader:
            batch.validate(full=True)
            ids = batch.column("sample_id").to_pylist()
            assert ids == [
                i["sample_id"] for i in selected[completed : completed + len(ids)]
            ]
            completed += len(ids)
    assert completed <= len(selected)
    return completed


def build(destination, cfg, workers):
    report = read(destination / "selection_report.json")
    assert sha256(destination / "selection.jsonl") == report["selection_sha256"]
    assert (
        sha256(destination / "provenance/review_snapshot.sqlite3")
        == report["snapshot_sha256"]
    )
    items = selected_items(destination, cfg)
    files = [
        (
            "train_validation.arrow",
            [i for i in items if i["split"] in ["train", "val"]],
        ),
        ("benchmark.arrow", [i for i in items if i["split"] == "benchmark"]),
    ]
    arrow_schema = schema(destination)
    options = pa.ipc.IpcWriteOptions(
        compression=pa.Codec("zstd", compression_level=3), use_threads=True
    )
    pa.set_cpu_count(4)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for name, selected in files:
            path = destination / name
            if path.exists():
                continue
            temporary = path.with_suffix(".arrow.partial")
            start = time.time()
            resumed = resumable_prefix(temporary, arrow_schema, selected)
            print(
                dump(
                    {"phase": "resuming", "file": name, "verified_prefix_rows": resumed}
                ),
                flush=True,
            )
            with temporary.open("r+b" if temporary.exists() else "w+b") as sink:
                sink.seek(0, os.SEEK_END)
                valid_end = max(0, sink.tell() - 8)
                sink.seek(valid_end)
                sink.truncate()
                try:
                    for index in range(resumed, len(selected), 64):
                        values = list(pool.map(asset_row, selected[index : index + 64]))
                        batch = pa.RecordBatch.from_pylist(values, schema=arrow_schema)
                        batch.validate(full=True)
                        header, body = batch_stream_parts(batch, arrow_schema, options)
                        if sink.tell() == 0:
                            sink.write(header)
                        sink.write(body)
                        valid_end = sink.tell()
                        completed = min(index + 64, len(selected))
                        state = {
                            "phase": "writing",
                            "file": name,
                            "rows_written": completed,
                            "rows_total": len(selected),
                            "resumed_prefix_rows": resumed,
                            "elapsed_s": time.time() - start,
                        }
                        if (index - resumed) % 512 == 0 or completed == len(selected):
                            atomic_json(destination / "progress.json", state)
                            print(dump(state), flush=True)
                finally:
                    # Keep a readable prefix if asset validation fails before a
                    # batch is committed, so a corrected reader can resume it.
                    sink.seek(valid_end)
                    sink.truncate()
                    sink.write(EOS)
                    sink.flush()
                    os.fsync(sink.fileno())
            temporary.replace(path)
    return files


def verify(destination, cfg):
    selected = selected_items(destination, cfg)
    lookup = {i["sample_id"]: i for i in selected}
    seen = set()
    counts = Counter()
    frames = defaultdict(set)
    locations = defaultdict(set)
    sequences = defaultdict(set)
    iq_splits = defaultdict(set)
    distributions = defaultdict(lambda: defaultdict(Counter))
    masks = Counter()
    review_edits = Counter()
    measurements = Counter()
    expected_masks = {}
    summaries = []
    payload_rows = 0
    for name in ["train_validation.arrow", "benchmark.arrow"]:
        path = destination / name
        rows = 0
        h = hashlib.sha256()
        # A full sequential read checks IPC decompression and every embedded payload.
        with pa.memory_map(str(path), "r") as source:
            reader = pa.ipc.open_stream(source)
            for batch in reader:
                batch.validate(full=True)
                for out in batch.to_pylist():
                    sid = out["sample_id"]
                    assert sid not in seen
                    seen.add(sid)
                    item = lookup[sid]
                    r = item["r"]
                    split = out["split"]
                    assert split == r["split"] and out["review_category"] == "passed"
                    assert (split == "benchmark") == (name == "benchmark.arrow")
                    assert (
                        out["question"] == r["question"]
                        and out["answer"] == r["answer"]
                    )
                    assert (
                        json.loads(out["record_json"]) == r
                        and out["review_revision"] == item["revision"]
                    )
                    assert (
                        out["radar_shape"] == SHAPE
                        and out["radar_dtype"] == "<i2"
                        and out["radar_valid"]
                    )
                    iq = out["radar_iq"]
                    assert len(iq) == FRAME_BYTES
                    assert hashlib.sha256(iq).hexdigest() == out["radar_sha256"]
                    assert np.any(np.frombuffer(iq, "<i2"))
                    iq_splits[out["radar_sha256"]].add(split)
                    for field, hashfield, is_binary in [
                        ("answer_mask_png", "mask_sha256", True),
                        ("target_support_mask_png", "target_support_mask_sha256", True),
                        ("source_semantic_png", "source_semantic_sha256", False),
                    ]:
                        blob = out[field]
                        if blob is None:
                            assert out[hashfield] is None
                            continue
                        assert hashlib.sha256(blob).hexdigest() == out[hashfield]
                        array = checked_mask(blob, is_binary)
                        if field == "answer_mask_png":
                            # Match the exact selected effective source, including human paint edits.
                            ref = r["mask_ref"]
                            if ref not in expected_masks:
                                expected_masks[ref] = hashlib.sha256(
                                    (Path(cfg["output"]) / ref).read_bytes()
                                ).hexdigest()
                            assert out[hashfield] == expected_masks[ref]
                            area = float(np.mean(array > 0))
                            area_bin = (
                                "<1%"
                                if area < 0.01
                                else "1-10%"
                                if area < 0.1
                                else "10-50%"
                                if area < 0.5
                                else "50-90%"
                                if area < 0.9
                                else ">=90%"
                            )
                            distributions[split + "/" + out["subtask"]][
                                "answer_mask_area"
                            ][area_bin] += 1
                            masks[split] += 1
                    assert bool(out["answer_mask_png"]) == (r["task"] != "radar_qa")
                    p = r["predicate"]
                    b = p.get("base", p)
                    if r["task"] != "radar_qa":
                        assert 3 not in p.get(
                            "class_ids", [b["class_id"]] if "class_id" in b else []
                        )
                    f = json.loads(out["facts_json"])
                    if out["requires_distance"]:
                        assert out["distance_at_radar_time_valid"] == f.get(
                            "distance_at_radar_time_valid"
                        )
                        assert out["numeric_rqa_export_enabled"] == f.get(
                            "numeric_rqa_export_enabled"
                        )
                        measurements[str(out["distance_at_radar_time_valid"])] += 1
                    if item["review"].get("changes"):
                        review_edits[split] += 1
                    counts[split + "/" + out["subtask"]] += 1
                    frames[split].add(out["frame_uid"])
                    locations[split].add(out["scene"] + "/" + out["place"])
                    sequences[split].add(out["sequence"])
                    for key, value in item["features"].items():
                        if key != "frame_uid":
                            distributions[split + "/" + out["subtask"]][key][value] += 1
                    rows += 1
                    payload_rows += 1
                if rows % 1024 == 0:
                    state = {"phase": "verifying", "file": name, "rows_checked": rows}
                    atomic_json(destination / "progress.json", state)
                    print(dump(state), flush=True)
        summaries.append(
            {
                "name": name,
                "rows": rows,
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
    assert seen == set(lookup)
    all_approved, _ = load_rows(destination / "provenance/review_snapshot.sqlite3")
    assert {i["sample_id"] for i in all_approved if i["split"] == "val"} == {
        i["sample_id"] for i in selected if i["split"] == "val"
    }
    overlap = {}
    for a, b in [("train", "val"), ("train", "benchmark"), ("val", "benchmark")]:
        pair = a + "/" + b
        overlap[pair] = {
            "frame_uid": len(frames[a] & frames[b]),
            "sequence": len(sequences[a] & sequences[b]),
            "place": len(locations[a] & locations[b]),
        }
        assert not any(overlap[pair].values()), overlap
    duplicate_iq_cross_split = sum(len(v) > 1 for v in iq_splits.values())
    assert duplicate_iq_cross_split == 0
    selection = read(destination / "selection_report.json")
    for split in ["train", "benchmark"]:
        for task in TASKS:
            approved = sum(
                i["split"] == split and i["subtask"] == task for i in all_approved
            )
            requested = (
                selection["train_quota_per_subtask"]
                if split == "train"
                else selection["benchmark_quota_per_subtask"]
            )
            assert counts[split + "/" + task] == min(approved, requested)
    # Read the live index without changing it; catch approvals revoked during export.
    with sqlite3.connect("file:" + cfg["index_path"] + "?mode=ro", uri=True) as live:
        live.row_factory = sqlite3.Row
        for row in live.execute(
            "SELECT sample_id,auto_status,review_status,revision,record,review_json FROM samples"
        ):
            if row["sample_id"] not in lookup:
                continue
            assert (
                review_category(
                    row["auto_status"], row["review_status"], row["revision"]
                )
                == "passed"
            )
            effective = apply_review(
                json.loads(row["record"]), json.loads(row["review_json"] or "{}")
            )
            assert digest(effective) == digest(lookup[row["sample_id"]]["r"]), (
                "Source changed during export"
            )
    report = {
        "status": "verified_with_quota_shortfall"
        if selection["shortfalls"]
        else "verified",
        "verified_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "files": summaries,
        "counts": dict(sorted(counts.items())),
        "rows": payload_rows,
        "shortfalls": selection["shortfalls"],
        "unique_frames": {k: len(v) for k, v in frames.items()},
        "cross_split_overlap": overlap,
        "identical_iq_across_splits": duplicate_iq_cross_split,
        "effective_review_edits_retained": dict(review_edits),
        "segmentation_mask_counts": dict(masks),
        "distance_radar_time_validity_preserved": dict(measurements),
        "checks": [
            "all rows effectively approved in snapshot and live index",
            "all approved validation retained",
            "no sample duplication or split reassignment",
            "all payload hashes, IQ shapes, radar-valid flags, source timestamps, masks and human edits checked",
            "no frame, sequence, place, or identical IQ bytes shared across splits",
            "no class 3 segmentation targets",
        ],
        "format": "Arrow IPC stream, zstd compression level 3",
        "self_contained_model_inputs_and_labels": True,
        "reference_evidence": "original semantic PNG, target support PNG and complete frozen frame facts embedded; RGB and LiDAR streams referenced only",
        "seed": selection["seed"],
        "eligibility_snapshot_sha256": selection["snapshot_sha256"],
        "selection_sha256": selection["selection_sha256"],
    }
    atomic_json(destination / "validation_report.json", report)
    atomic_json(
        destination / "embedded_distribution_report.json",
        {k: {d: dict(c) for d, c in v.items()} for k, v in distributions.items()},
    )
    atomic_json(destination / "progress.json", {"phase": "complete", **report})
    print(dump(report), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--destination", required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--train-quota", type=int)
    parser.add_argument("--benchmark-quota", type=int)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument(
        "--stage", choices=["plan", "reselect", "build", "verify", "all"], default="all"
    )
    args = parser.parse_args()
    cfg = read(args.config)
    destination = Path(args.destination)
    if args.stage in ["plan", "reselect", "all"]:
        missing = [
            flag
            for flag in ("seed", "train_quota", "benchmark_quota")
            if getattr(args, flag) is None
        ]
        if missing:
            parser.error(
                "Selection requires "
                + ", ".join("--" + flag.replace("_", "-") for flag in missing)
            )
        plan(
            cfg,
            destination,
            args.seed,
            args.train_quota,
            args.benchmark_quota,
            reuse_snapshot=args.stage == "reselect",
        )
        shutil.copyfile(
            __file__, destination / "provenance/export_approved_arrow_v1.py"
        )
        shutil.copyfile(
            Path(__file__).with_name("review_annotations_v2.py"),
            destination / "provenance/review_annotations_v2.py",
        )
    else:
        frozen = read(destination / "provenance/build_config.json")
        assert frozen == cfg
    if args.stage in ["build", "all"]:
        build(destination, cfg, args.workers)
    if args.stage in ["verify", "all"]:
        verify(destination, cfg)


if __name__ == "__main__":
    main()
