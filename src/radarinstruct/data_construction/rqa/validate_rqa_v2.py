"""Release-independent checks on generated draft annotations and target masks."""

import argparse
import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from .build_rqa_v2 import dest, digest
from .common import atomic_json, rows, sha256
from .rqa_templates_v2 import execute, relation_issues, segmentation_allowed
from .sampling import manifest_path


def run(cfg):
    out = Path(cfg["output"])
    started = time.time()
    records = []
    for name in ["base_train", "reason_train", "val", "benchmark"]:
        records.extend(rows(out / f"annotations/draft_{name}.jsonl"))
    by = defaultdict(list)
    errors = []
    counts = Counter()
    places = defaultdict(set)
    frame_splits = defaultdict(set)
    for r in records:
        by[r["frame_uid"]].append(r)
        counts[r["split"], r["subtask"]] += 1
        places[r["scene"], r["place"]].add(r["split"])
        frame_splits[r["frame_uid"]].add(r["split"])
    allowed = {
        r["frame_uid"]
        for r in rows(
            manifest_path(out / "inputs/manifests", "candidates_eligible.jsonl")
        )
    }
    excluded = {
        r["frame_uid"]
        for r in rows(out / "inputs/manifests/frame_exclusions_current.jsonl")
    }
    source_cfg = json.loads((out / "inputs/config/build.json").read_text())
    point_context_errors = 0
    for j, (uid, rs) in enumerate(by.items()):
        folder = dest(cfg, uid)
        f = json.loads((folder / "facts.json").read_text())
        lookup = {o["instance_id"]: o for o in f["instances"]}
        if uid not in allowed or uid in excluded:
            errors.append([uid, "ineligible_frame"])
        if len(rs) > cfg["max_per_frame"]:
            errors.append([uid, "too_many_instructions"])
        identities = [
            (o["instance_id"], o["source_mask_sha256"]) for o in f["instances"]
        ]
        context = hashlib.sha256(
            json.dumps(
                [
                    "any_projected_point_principal_branch_v3",
                    f["calibration_sha256"],
                    source_cfg["radar_centre_in_os_sensor_m"],
                    identities,
                ],
                sort_keys=True,
            ).encode()
        ).hexdigest()
        if context != f["automatic_context_id"]:
            errors.append([uid, "distance_mask_context_mismatch"])
            point_context_errors += 1
        with np.load(folder / "masks.npz") as z:
            semantic = z["semantic"]
            for r in rs:
                sid = r["sample_id"]
                p = r["predicate"]
                tid = r["template_id"]
                if tid not in cfg["allowed_templates"]:
                    errors.append([sid, "forbidden_template"])
                if not segmentation_allowed(r, cfg):
                    errors.append([sid, "excluded_segmentation_class"])
                if (
                    digest({k: v for k, v in r.items() if k != "sample_sha256"})
                    != r["sample_sha256"]
                ):
                    errors.append([sid, "sample_hash"])
                if r["split"] != f["split"]:
                    errors.append([sid, "split_mismatch"])
                if r["quality"]["formal_release_ready"]:
                    errors.append([sid, "premature_formal_release"])
                if any(
                    not lookup[i]["eligible_target"]
                    for i in r["target_ids"] + r["reference_ids"]
                ):
                    errors.append([sid, "ineligible_target_or_reference"])
                if p["op"] not in [
                    "semantic_existence",
                    "semantic_classes",
                    "dominant_class",
                ]:
                    selected = [o["instance_id"] for o in execute(p, f, cfg)]
                    if selected != r["target_ids"]:
                        errors.append([sid, "predicate_target_mismatch"])
                    if tid in ["R05", "R07", "R08"] and relation_issues(p, f, cfg):
                        errors.append([sid, "relational_predicate"])
                    if p.get("version") == "multi-target-diversity-v1":
                        from .multi_target_templates_v3 import check

                        if check(p, f, cfg, semantic):
                            errors.append([sid, "multi_target_predicate"])
                if r["mask_ref"]:
                    observed = np.asarray(Image.open(out / r["mask_ref"]))
                    expected = np.zeros((160, 160), bool)
                    if p.get("version") == "multi-target-diversity-v1":
                        from .multi_target_templates_v3 import answer_mask

                        expected = answer_mask(p, f, z, cfg)
                    elif p["op"] == "semantic_classes":
                        expected = np.isin(semantic, p["class_ids"])
                    else:
                        for iid in r["target_ids"]:
                            expected |= z[iid].astype(bool)
                    if (
                        observed.shape != (160, 160)
                        or not set(np.unique(observed)) <= {0, 255}
                        or not np.array_equal(observed > 0, expected)
                        or not expected.any()
                    ):
                        errors.append([sid, "mask_mismatch"])
                if r["answer"].count("[SEG]") != (1 if r["mask_ref"] else 0):
                    errors.append([sid, "seg_token"])
                if (
                    r["subtask"].startswith("distance")
                    or r.get("numeric_facts", {}).get("requires_lidar", False)
                ) and "distance_at_radar_time_unvalidated" not in r["quality"][
                    "automatic_gate_issues"
                ]:
                    errors.append([sid, "missing_measurement_gate"])
        if j % 500 == 0:
            atomic_json(
                out / "reports/validation_progress.json",
                {
                    "checked_frames": j,
                    "total_frames": len(by),
                    "errors": len(errors),
                    "updated": time.time(),
                },
            )
    if len({r["sample_id"] for r in records}) != len(records):
        errors.append(["dataset", "duplicate_sample_ids"])
    if any(len(s) > 1 for s in places.values()):
        errors.append(["dataset", "place_name_overlap"])
    if any(len(s) > 1 for s in frame_splits.values()):
        errors.append(["dataset", "frame_overlap"])
    input_sources = json.loads((out / "reports/source_snapshot.json").read_text())[
        "files"
    ]
    preservation = {p: sha256(p) == h for p, h in input_sources.items()}
    if not all(preservation.values()):
        errors.append(["dataset", "source_manifests_or_calibration_changed"])
    report = {
        "status": "passed" if not errors else "failed",
        "checked_samples": len(records),
        "checked_frames": len(by),
        "errors": errors,
        "error_count": len(errors),
        "mask_distance_context_errors": point_context_errors,
        "place_name_disjoint": not any(len(s) > 1 for s in places.values()),
        "geographical_overlap_audit": "pending_not_certified_by_place_names",
        "numeric_time_certification": "pending",
        "source_preservation": preservation,
        "quota": {
            s: {
                t: {
                    "target": n,
                    "actual": counts[s, t],
                    "shortfall": max(0, n - counts[s, t]),
                }
                for t, n in q.items()
            }
            for s, q in cfg["quota"].items()
        },
        "formal_release_ready": False,
        "elapsed_s": time.time() - started,
        "updated": time.time(),
    }
    atomic_json(out / "reports/validation.json", report)
    print(
        json.dumps(
            {k: v for k, v in report.items() if k not in ["quota", "errors"]},
            ensure_ascii=False,
        ),
        flush=True,
    )
    if errors:
        raise RuntimeError(
            "Draft validation failed; do not promote to automatic acceptance"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    a = p.parse_args()
    run(json.loads(Path(a.config).read_text()))
