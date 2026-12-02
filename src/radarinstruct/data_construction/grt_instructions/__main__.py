"""Generate per-frame GRT instruction candidates and their reference masks."""

import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from .farthest import farthest_query
from .instance_quality import nested_quality
from .tasks import TASKS, binary_quality, generate, multiple_choice, passes, stable

DEFAULTS = {
    "version": "grt-instruction-v4",
    "min_class_pixels": 25,
    "min_instance_pixels": 12,
    "dominant_share": 0.5,
    "dominant_margin": 0.15,
    "direction_buffer": 0.025,
    "relation_buffer": 0.04,
    "between_max_distance": 0.08,
    "distance_boundary_margin_m": 0.3,
    "distance_min_separation_m": 0.6,
    "max_distance_sync_ms": 25,
    "separate_instance_distance_eligibility": True,
    "annotation": {"sam_score_min": 0.8, "semantic_agreement_min": 0.55},
}
FRAME_KEYS = ("frame_uid", "sequence", "radar_index", "camera_index", "split")


def class_map(values, source):
    if (
        values.shape != (160, 160)
        or values.dtype.kind not in "ui"
        or values.min() < 0
        or values.max() > 7
    ):
        raise ValueError(
            f"{source} must contain a 160 × 160 integer class map with IDs 0–7"
        )
    return values.astype(np.uint8, copy=False)


def load_frame(row, base, cfg, prediction_pool):
    masks_path = base / row["masks"]
    with np.load(masks_path, allow_pickle=False) as data:
        semantic = class_map(data["semantic"], "semantic")
        masks = {key: data[key] for key in data.files if key != "semantic"}
    pool_eligible = np.ones(8, dtype=bool)
    if row.get("prediction"):
        raw_prediction = np.load(base / row["prediction"], allow_pickle=False)
    elif prediction_pool is not None:
        import h5py

        stem = row["sequence"].replace("/", "__")
        with h5py.File(prediction_pool / "sequences" / (stem + ".h5"), "r") as h:
            index = row["radar_index"]
            if (
                h["status"][index] != 1
                or h["camera_index"][index] != row["camera_index"]
            ):
                raise ValueError("GRT pool has no aligned prediction for this frame")
            raw_prediction = h["prediction"][index]
            pool_eligible = np.asarray(h["eligible_classes"][index], dtype=bool)
            if pool_eligible.shape != (8,):
                raise ValueError("Invalid GRT class flags")
    else:
        raise ValueError("Provide prediction in the manifest or pass --prediction-pool")
    prediction = class_map(raw_prediction, "prediction")
    facts = None
    if row.get("facts"):
        facts = json.loads((base / row["facts"]).read_text(encoding="utf-8"))
        for key in FRAME_KEYS[:-1]:
            if facts[key] != row[key]:
                raise ValueError(f"Instance facts and manifest disagree on {key}")
        objects = facts["instances"]
        if len({o["instance_id"] for o in objects}) != len(objects):
            raise ValueError("Duplicate instance identifier")
        for obj in objects:
            mask = masks[obj["instance_id"]]
            if mask.shape != semantic.shape or not np.isin(mask, [0, 1, 255]).all():
                raise ValueError(f"Invalid binary mask for {obj['instance_id']}")
        sync = facts.get("sync", {})
        if sync.get("lidar_time") is not None and sync.get("camera_time") is not None:
            sync["camera_lidar_gap_ms"] = (
                sync["camera_time"] - sync["lidar_time"]
            ) * 1000
        nested_quality(facts, masks, cfg)
    return semantic, prediction, masks, facts, pool_eligible


def annotate(row, base, folder, cfg, counts, prediction_pool):
    frame = {key: row[key] for key in FRAME_KEYS}
    uid = frame["frame_uid"]
    if not isinstance(uid, str) or not re.fullmatch(r"[\w-]+", uid, flags=re.ASCII):
        raise ValueError(
            "frame_uid must contain letters, digits, underscores or hyphens"
        )
    if any(
        type(frame[k]) is not int or frame[k] < 0
        for k in ("radar_index", "camera_index")
    ):
        raise ValueError("radar_index and camera_index must be nonnegative integers")
    if not frame["sequence"] or not isinstance(frame["sequence"], str):
        raise ValueError("sequence must be a nonempty string")
    roles = row.get("grt_pretraining_roles", [])
    if frame["split"] in ("test", "benchmark") and roles != ["test"]:
        raise ValueError(
            'Evaluation frames require the held-out GRT pretraining role ["test"]'
        )

    semantic, prediction, masks, facts, pool_eligible = load_frame(
        row, base, cfg, prediction_pool
    )
    scores = [binary_quality(prediction == c, semantic == c) for c in range(8)]
    eligible = [
        cid != 3
        and pool_eligible[cid]
        and passes(score)
        and (semantic == cid).sum() >= cfg["min_class_pixels"]
        for cid, score in enumerate(scores)
    ]
    frame_scores = {
        key: [s[key] for s in scores] for key in ("iou", "precision", "recall")
    }
    for name, raster in [
        ("reference_pixels", semantic),
        ("predicted_pixels", prediction),
    ]:
        frame_scores[name] = np.bincount(raster.ravel(), minlength=8).tolist()
    present = [
        c
        for c, pixels in enumerate(frame_scores["reference_pixels"])
        if c != 3 and pixels >= cfg["min_class_pixels"]
    ]
    whole = bool(present) and all(eligible[c] for c in present)
    source_tier = (
        "whole_core"
        if whole
        else "class_supplement"
        if eligible[4] or eligible[7]
        else "ineligible"
    )
    evidence = {
        **frame,
        "grt_pretraining_roles": roles,
        "source_tier": source_tier,
        "frame_scores": frame_scores,
        "eligible_class_bits": sum(1 << c for c, valid in enumerate(eligible) if valid),
        "source_semantic_sha256": hashlib.sha256(semantic.tobytes()).hexdigest(),
        "source_prediction_sha256": hashlib.sha256(prediction.tobytes()).hexdigest(),
        "instance_masks_sha256": hashlib.sha256(
            (base / row["masks"]).read_bytes()
        ).hexdigest(),
        "facts_sha256": hashlib.sha256((base / row["facts"]).read_bytes()).hexdigest()
        if facts
        else None,
    }
    evidence_ref = f"evidence/{uid}.json"
    (folder / evidence_ref).write_text(
        json.dumps(evidence, ensure_ascii=False), encoding="utf-8"
    )
    if source_tier == "ineligible":
        return
    seen = set()
    for candidate in generate(semantic, prediction, eligible, facts, masks, cfg):
        if candidate["subtask"] not in TASKS[:8]:
            continue
        sample_id = stable(
            [cfg["version"], uid, candidate["subtask"], candidate["predicate"]]
        )[:24]
        if sample_id in seen:
            continue
        seen.add(sample_id)
        mask = candidate.pop("_mask")
        record = {
            **frame,
            **candidate,
            "sample_id": sample_id,
            "source_tier": source_tier,
            "evidence_ref": evidence_ref,
            "mask_ref": None,
            "mask_sha256": None,
            "formal_release_ready": False,
        }
        if candidate["requires_distance"]:
            record.update(
                label_tier="auto_checked_lidar_proxy",
                distance_at_radar_time_valid=False,
                numeric_rqa_export_enabled=False,
                distance_label_policy="near_sync_lidar_visible_surface_range_proxy",
            )
        else:
            record["label_tier"] = "auto_checked_independent_reference"
        if mask is None:
            key = (frame["split"], candidate["subtask"])
            record = multiple_choice(record, counts[key], cfg["seed"])
        else:
            buffer = io.BytesIO()
            Image.fromarray(mask.astype("uint8") * 255).save(buffer, format="PNG")
            data = buffer.getvalue()
            record.update(
                mask_ref=f"masks/{sample_id}.png",
                mask_sha256=hashlib.sha256(data).hexdigest(),
            )
            (folder / record["mask_ref"]).write_bytes(data)
        if candidate["predicate"]["op"] == "nearest":
            pair, _ = farthest_query(record, facts, masks, evidence, cfg, prediction)
            if pair is not None:
                farthest, data, audit = pair
                record["paired_farthest_sample_id"] = farthest["sample_id"]
                (folder / farthest["mask_ref"]).write_bytes(data)
                farthest["farthest_audit"] = audit
                yield farthest
        yield record


def run(manifest, output, prediction_pool=None, *, seed, max_semantic_combinations):
    cfg = dict(
        DEFAULTS,
        seed=seed,
        max_semantic_combinations=max_semantic_combinations,
        extended_relations=False,
    )
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    if type(max_semantic_combinations) is not int or max_semantic_combinations < 0:
        raise ValueError("max_semantic_combinations must be a nonnegative integer")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    counts = Counter()
    with TemporaryDirectory(dir=output.parent) as temp:
        work = Path(temp) / "labels"
        for name in ("masks", "farthest_masks", "evidence"):
            (work / name).mkdir(parents=True)
        with (
            manifest.open(encoding="utf-8") as source,
            (work / "instructions.jsonl").open("w", encoding="utf-8") as dest,
        ):
            for line_number, line in enumerate(source, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    uid = row["frame_uid"]
                    if uid in seen:
                        raise ValueError(f"Duplicate frame_uid {uid}")
                    seen.add(uid)
                    for record in annotate(
                        row, manifest.parent, work, cfg, counts, prediction_pool
                    ):
                        dest.write(
                            json.dumps(record, ensure_ascii=False, allow_nan=False)
                            + "\n"
                        )
                        counts[record["split"], record["subtask"]] += 1
                except (
                    OSError,
                    ValueError,
                    TypeError,
                    KeyError,
                    AssertionError,
                ) as exc:
                    raise ValueError(f"{manifest}, line {line_number}: {exc}") from exc
        if not seen:
            raise ValueError("The manifest contains no frames")
        summary = {
            "seed": seed,
            "max_semantic_combinations": max_semantic_combinations,
            "frames": len(seen),
            "instructions": sum(counts.values()),
            "counts": [
                {"split": split, "subtask": task, "count": count}
                for (split, task), count in sorted(counts.items())
            ],
        }
        (work / "summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        work.rename(output)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", required=True, type=Path, help="Input frame manifest (JSONL)"
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="New directory for labels and masks"
    )
    parser.add_argument(
        "--prediction-pool",
        type=Path,
        help="Optional GRT pool containing sequences/*.h5",
    )
    parser.add_argument(
        "--seed", type=int, required=True, help="Seed for candidate and choice ordering"
    )
    parser.add_argument(
        "--max-semantic-combinations",
        type=int,
        required=True,
        help="Maximum multi-class combinations considered per frame (0 for all)",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                args.manifest,
                args.output,
                args.prediction_pool,
                seed=args.seed,
                max_semantic_combinations=args.max_semantic_combinations,
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
