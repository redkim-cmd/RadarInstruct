"""Validate complete screening evidence and publish a reversible effective set.

The source manifest, sensor assets, masks, and human records are immutable.
Only the current release symlink and derived exclusion index are updated.
"""

import argparse
import hashlib
import json
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

from .filter_indirect_observations import atomic_json, rows, sha
from .sampling import MANIFESTS, fraction, integer, manifest_path

POLICY = "exclude_indirect_observation_frames_v1"
REASONS = {
    "GLASS": "目标隔着建筑玻璃或展示柜玻璃",
    "DEPICTION": "目标来自照片、海报、绘画或屏幕",
    "REFLECTION": "目标属于镜面或玻璃反射",
    "UNCERTAIN": "疑似非直接观测，暂从有效帧中排除",
}


def load_unique(paths):
    result = {}
    for path in paths:
        for r in rows(path):
            uid = r["frame_uid"]
            if uid in result:
                raise ValueError("Duplicate frame result: " + uid)
            result[uid] = r
    return result


def complete_screen(output):
    frames = list(rows(output / "screen_manifest.jsonl"))
    screen = load_unique(sorted((output / "screen").glob("screen_worker_*.jsonl")))
    expected = json.loads((output / "policy.json").read_text())["total_frames"]
    if (
        not frames
        or len(frames) != expected
        or len({f["frame_uid"] for f in frames}) != expected
    ):
        raise ValueError(
            "Frozen screen manifest is incomplete or contains duplicate frame IDs"
        )
    if set(screen) != {f["frame_uid"] for f in frames}:
        raise ValueError("Incomplete screening coverage")
    return frames, screen


def prepare_verify(output, cfg):
    full_scenes = cfg.get("verification_full_scenes")
    if not isinstance(full_scenes, list) or not all(
        isinstance(scene, str) for scene in full_scenes
    ):
        raise ValueError("Set verification_full_scenes to a list of scenes or []")
    control_fraction = fraction(
        cfg.get("verification_control_fraction"), "verification_control_fraction"
    )
    seed = integer(cfg.get("verification_seed"), "verification_seed")
    neighbors = integer(
        cfg.get("verification_neighbor_frames"), "verification_neighbor_frames"
    )
    frames, screen = complete_screen(output)
    reasons = defaultdict(set)
    groups = defaultdict(list)
    for f in frames:
        uid = f["frame_uid"]
        groups[f["sequence"]].append(f)
        if f["scene"] in full_scenes:
            reasons[uid].add("full_scene_verification")
        if screen[uid]["label"] != "CLEAR" or not screen[uid]["parse_valid"]:
            reasons[uid].add("screen_candidate")
        # Deterministic holdout sample independent of first-pass label. Includes
        # all configurations and does not alter the original dataset split.
        draw = int.from_bytes(
            hashlib.sha256(f"{seed}:{uid}".encode()).digest()[:8], "big"
        )
        if draw < control_fraction * (1 << 64):
            reasons[uid].add("random_control")
    for group in groups.values():
        group.sort(key=lambda f: f["ordinal"])
        for n, f in enumerate(group):
            if screen[f["frame_uid"]]["label"] != "CLEAR":
                for near in group[max(0, n - neighbors) : n + neighbors + 1]:
                    reasons[near["frame_uid"]].add("candidate_neighbor")
    selected = [
        {**f, "verification_selection": sorted(reasons[f["frame_uid"]])}
        for f in frames
        if f["frame_uid"] in reasons
    ]
    path = output / "verify_manifest.jsonl"
    payload = "".join(json.dumps(f, ensure_ascii=False) + "\n" for f in selected)
    if path.exists() and path.read_text() != payload:
        raise ValueError(
            "Verification manifest already frozen with different selection"
        )
    path.write_text(payload)
    atomic_json(
        output / "verification_selection.json",
        {
            "total": len(selected),
            "verification_full_scenes": full_scenes,
            "verification_seed": seed,
            "verification_control_fraction": control_fraction,
            "verification_neighbor_frames": neighbors,
            "by_scene": dict(Counter(f["scene"] for f in selected)),
            "selection_reasons": dict(
                Counter(k for f in selected for k in f["verification_selection"])
            ),
            "manifest_sha256": sha(payload.encode()),
        },
    )
    return len(selected)


def prepare_check(output, verify_dir):
    selected = list(rows(output / "verify_manifest.jsonl"))
    verify = load_unique(sorted(verify_dir.glob("verify_worker_*.jsonl")))
    if set(verify) != {f["frame_uid"] for f in selected}:
        raise ValueError("Incomplete verification coverage")
    candidates = [
        verify[f["frame_uid"]]
        for f in selected
        if verify[f["frame_uid"]]["label"] != "CLEAR"
    ]
    path = output / "check_manifest.jsonl"
    payload = "".join(json.dumps(f, ensure_ascii=False) + "\n" for f in candidates)
    if path.exists() and path.read_text() != payload:
        raise ValueError("Check manifest already frozen")
    path.write_text(payload)
    return len(candidates)


def build_release(cfg, output, verify_dir, check_dir, audit_path):
    frames, screen = complete_screen(output)
    selected = list(rows(output / "verify_manifest.jsonl"))
    verify = load_unique(sorted(verify_dir.glob("verify_worker_*.jsonl")))
    if set(verify) != {f["frame_uid"] for f in selected}:
        raise ValueError("Incomplete second-pass verification coverage")
    if any(s["label"] != "CLEAR" and uid not in verify for uid, s in screen.items()):
        raise ValueError("Unverified screen candidates")
    checks = load_unique(sorted(check_dir.glob("check_worker_*.jsonl")))
    if set(checks) != {uid for uid, v in verify.items() if v["label"] != "CLEAR"}:
        raise ValueError("Incomplete localized evidence checks")
    audit = load_unique([audit_path]) if audit_path else {}
    if not set(audit) <= set(screen):
        raise ValueError("Unknown audit frame")
    if any(
        r.get("label") not in {*REASONS, "CLEAR"} or not r.get("evidence")
        for r in audit.values()
    ):
        raise ValueError("Invalid visual audit decisions")
    excluded = []
    decisions = []
    now = time.time()
    for f in frames:
        uid = f["frame_uid"]
        s = screen[uid]
        v = verify.get(uid)
        c = checks.get(uid)
        a = audit.get(uid)
        if v and v.get("rgb_sha256") != s.get("rgb_sha256"):
            raise ValueError("Image changed between inference passes: " + uid)
        if c and c.get("rgb_sha256") != s.get("rgb_sha256"):
            raise ValueError("Image changed during evidence checks: " + uid)
        result = a or c or v or s
        label = result["label"]
        if label not in {*REASONS, "CLEAR"}:
            raise ValueError("Unknown final label")
        if not a and not result.get("parse_valid"):
            label = "UNCERTAIN"
        # Two localized examinations disagree: do not pretend either result is
        # established ground truth. Keep the frame out pending a visual decision.
        disagreement = bool(c and v and c["label"] != v["label"])
        if not a and disagreement:
            label = "UNCERTAIN"
        if label not in {"CLEAR", "UNCERTAIN"} and not a:
            if result.get("target") not in {"person", "vehicle"} or not result.get(
                "box"
            ):
                raise ValueError("Exclusion lacks a localized person/vehicle: " + uid)
        source = (
            "visual_audit"
            if a
            else "localized_evidence_check"
            if c
            else "target_grounded_verifier"
            if v
            else "screen_clear"
        )
        d = {
            **f,
            "final_label": label,
            "decision_source": source,
            "evidence": result.get("evidence"),
            "box": result.get("box"),
            "rgb_sha256": s.get("rgb_sha256"),
            "localized_checks_disagree": disagreement,
            "screen_label": s["label"],
            "screen_context_id": s["context_id"],
            "verification_label": v["label"] if v else None,
            "verification_context_id": v["context_id"] if v else None,
            "check_label": c["label"] if c else None,
            "check_context_id": c["context_id"] if c else None,
        }
        decisions.append(d)
        if label != "CLEAR":
            excluded.append(
                {
                    **d,
                    "scope": "whole_frame",
                    "policy": POLICY,
                    "reason": label,
                    "reason_text": REASONS[label],
                    "status": "quarantined" if label == "UNCERTAIN" else "excluded",
                    "model_judgment_is_ground_truth": False,
                    "published_at": now,
                }
            )
    excluded_ids = {r["frame_uid"] for r in excluded}
    root = Path(cfg["output"])
    source = manifest_path(root / "manifests", "selected_frames.jsonl")
    source_rows = list(rows(source))
    if {f["frame_uid"] for f in source_rows} != set(screen):
        raise ValueError("Source candidate pool changed")
    policy = json.loads((output / "policy.json").read_text())
    if sha(source.read_bytes()) != policy["source_manifest_sha256"]:
        raise ValueError("Source manifest changed")
    counts = dict(Counter(r["reason"] for r in excluded))
    version_hash = sha(
        json.dumps(decisions, ensure_ascii=False, sort_keys=True).encode()
    )[:16]
    release = root / "manifests/indirect_filter_releases" / version_hash
    release.mkdir(parents=True, exist_ok=True)

    def save(name, values):
        payload = "".join(
            json.dumps(v, ensure_ascii=False, allow_nan=False) + "\n" for v in values
        )
        path = release / name
        if path.exists() and path.read_text() != payload:
            # Publication time is descriptive, not part of decision identity.
            if name == "frame_exclusions_current.jsonl":
                return
            raise ValueError("Refusing to overwrite a different release")
        path.write_text(payload)

    save("frame_exclusions_current.jsonl", excluded)
    save(
        "candidates_eligible.jsonl",
        [f for f in source_rows if f["frame_uid"] not in excluded_ids],
    )
    save("frame_filter_decisions.jsonl", decisions)
    summary = {
        "policy": POLICY,
        "scope": "whole_frame",
        "release": str(release),
        "input_frames": len(frames),
        "screened_frames": len(screen),
        "verified_frames": len(verify),
        "evidence_checked_frames": len(checks),
        "excluded_frames": len(excluded),
        "eligible_frames": len(frames) - len(excluded),
        "exclusions_by_reason": counts,
        "exclusions_by_scene": dict(Counter(r["scene"] for r in excluded)),
        "exclusions_by_split": dict(Counter(r["split"] for r in excluded)),
        "eligible_by_split": dict(
            Counter(
                f["split"] for f in source_rows if f["frame_uid"] not in excluded_ids
            )
        ),
        "visual_audit_frames": len(audit),
        "source_manifest_sha256": sha(source.read_bytes()),
        "verification_manifest_sha256": sha(
            (output / "verify_manifest.jsonl").read_bytes()
        ),
        "screen_contexts": sorted({s["context_id"] for s in screen.values()}),
        "verification_contexts": sorted({v["context_id"] for v in verify.values()}),
        "check_contexts": sorted({c["context_id"] for c in checks.values()}),
        "automated_filter_is_not_exhaustive_human_ground_truth": True,
        "raw_assets_modified": False,
        "human_annotations_modified": False,
    }
    atomic_json(release / "summary.json", summary)
    return release, summary


def activate(cfg, release):
    from .distance_review_common import connect, schema
    from .frame_exclusions import restore_frame_exclusions

    manifest = Path(cfg["output"]) / "manifests"
    eligible = manifest_path(release, "candidates_eligible.jsonl")
    names = {
        "frame_exclusions_current.jsonl": "frame_exclusions_current.jsonl",
        "frame_filter_decisions.jsonl": "frame_filter_decisions.jsonl",
        "candidates_eligible.jsonl": eligible.name,
    }
    # Preserve established reader paths when switching between frozen releases.
    for path in manifest.glob("candidates_eligible_*.jsonl"):
        if MANIFESTS["candidates_eligible.jsonl"].fullmatch(path.name):
            names[path.name] = eligible.name
    for name, target in names.items():
        if not (release / target).is_file():
            raise FileNotFoundError(release / target)
        path = manifest / name
        if path.is_symlink():
            old = Path(os.readlink(path))
            recognized = (
                name
                in ("frame_exclusions_current.jsonl", "frame_filter_decisions.jsonl")
                and old.name == name
            ) or (
                target == eligible.name
                and (
                    old.name == "candidates_eligible.jsonl"
                    or MANIFESTS["candidates_eligible.jsonl"].fullmatch(old.name)
                )
            )
            if old.parent != Path("indirect_filter_current") or not recognized:
                raise ValueError("Unexpected existing manifest link: " + str(path))
        elif path.exists():
            raise ValueError(
                "Existing manifest must be preserved before activation: " + str(path)
            )
    with connect(cfg) as db:
        schema(db)
        known = {r[0] for r in db.execute("SELECT uid FROM frames")}
    records = list(rows(release / "frame_exclusions_current.jsonl"))
    if not {r["frame_uid"] for r in records} <= known:
        raise ValueError("Release references unknown indexed frames")
    for name, target in names.items():
        path = manifest / name
        destination = "indirect_filter_current/" + target
        if not path.is_symlink() or os.readlink(path) != destination:
            temporary = path.with_suffix(".next")
            if temporary.is_symlink():
                temporary.unlink()
            temporary.symlink_to(destination)
            temporary.replace(path)
    temp = manifest / "indirect_filter_current.next"
    if temp.is_symlink():
        temp.unlink()
    temp.symlink_to(os.path.relpath(release, manifest), target_is_directory=True)
    temp.replace(manifest / "indirect_filter_current")
    return restore_frame_exclusions(cfg)


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "action", choices=["prepare-verify", "prepare-check", "build", "activate"]
    )
    p.add_argument("--config", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--verify-dir")
    p.add_argument("--check-dir")
    p.add_argument("--audit")
    p.add_argument("--release")
    a = p.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    output = Path(a.output)
    if a.action == "prepare-verify":
        print(json.dumps({"verification_frames": prepare_verify(output, cfg)}))
    elif a.action == "prepare-check":
        print(
            json.dumps(
                {"evidence_check_frames": prepare_check(output, Path(a.verify_dir))}
            )
        )
    elif a.action == "build":
        _, summary = build_release(
            cfg,
            output,
            Path(a.verify_dir),
            Path(a.check_dir),
            Path(a.audit) if a.audit else None,
        )
        print(json.dumps(summary, ensure_ascii=False))
    else:
        print(json.dumps({"activated_exclusions": activate(cfg, Path(a.release))}))


if __name__ == "__main__":
    main()
