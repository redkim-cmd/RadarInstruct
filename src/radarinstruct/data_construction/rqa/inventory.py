"""Audit complete streams, quarantine mismatches, and build synchronization manifests at the configured sampling frequency."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from .common import SequenceReader, atomic_json, atomic_jsonl, config, nearest, uid


def run(cfg):
    from .sampling import frequency, integer

    hz = frequency(cfg.get("sample_hz"))
    seed = integer(cfg.get("seed"), "seed")
    checks = integer(
        cfg.get("semantic_checks_per_sequence"), "semantic_checks_per_sequence", 1
    )
    budgets = cfg.get("pilot_frames_by_scene")
    if not isinstance(budgets, dict):
        raise ValueError(
            "Set pilot_frames_by_scene to a scene-to-count object ({} disables the pilot)"
        )
    for scene, count in budgets.items():
        integer(count, f"pilot_frames_by_scene.{scene}")
    assigned = set()
    splits = cfg.get("splits")
    if not isinstance(splits, dict):
        raise ValueError("Set splits to a split-to-scene-to-places mapping")
    for name, group in splits.items():
        if name not in ("train", "val", "benchmark") or not isinstance(group, dict):
            raise ValueError(
                "Use train, val, or benchmark with scene-to-place lists in splits"
            )
        for scene, places in group.items():
            if not isinstance(places, list) or any(
                not isinstance(place, str) or not place for place in places
            ):
                raise ValueError(f"Set splits.{name}.{scene} to a list of place names")
            for place in places:
                if (scene, place) in assigned:
                    raise ValueError(f"Duplicate assignment in splits: {scene}/{place}")
                assigned.add((scene, place))
    if not assigned:
        raise ValueError("Set splits with at least one source scene and place")
    root = Path(cfg["root"])
    out = Path(cfg["output"])
    sequence_rows = []
    candidates = []
    nominal = Counter()
    good = Counter()
    failures = []
    sequences = sorted(root.rglob("radar/radar.json"))
    if not sequences:
        raise FileNotFoundError(f"No IQ-1M sequences with radar/radar.json in {root}")
    for radar_cfg in sequences:
        b = radar_cfg.parent.parent
        s = str(b.relative_to(root))
        parts = s.split("/")
        scene = parts[0]
        place = (
            parts[1]
            if scene == "indoor"
            else parts[1].removesuffix(".out").removesuffix(".back")
            if scene == "bike"
            else parts[1]
        )
        split = next(
            (k for k, v in cfg["splits"].items() if place in v.get(scene, [])), None
        )
        record = {
            "sequence": s,
            "scene": scene,
            "place": place,
            "split": split,
            "issues": [],
            "radar_spec": json.loads(radar_cfg.read_text()),
        }
        if split:
            nominal[split] += 1
        try:
            rt = np.fromfile(b / "radar/ts", "<f8")
            ct = np.fromfile(b / "_camera/ts", "<f8")
            lt = np.fromfile(b / "lidar/ts", "<f8")
            valid = np.fromfile(b / "radar/valid", "u1")
            shape = json.loads((b / "radar/meta.json").read_text())["iq"]["shape"]
            nbytes = int(np.prod(shape)) * 2
            iqsize = (b / "radar/iq").stat().st_size
            rec_counts = {
                "iq": iqsize // nbytes,
                "radar_ts": len(rt),
                "radar_valid": len(valid),
                "camera_ts": len(ct),
                "lidar_ts": len(lt),
            }
            record["counts"] = rec_counts
            record["radar_bytes_per_frame"] = nbytes
            if (
                len(set([iqsize // nbytes, len(rt), len(valid)])) != 1
                or iqsize % nbytes
            ):
                record["issues"].append("radar_stream_length_mismatch")
            for name, t in [("radar", rt), ("camera", ct), ("lidar", lt)]:
                if (
                    len(t) < 2
                    or not np.all(np.isfinite(t))
                    or not np.all(np.diff(t) > 0)
                ):
                    record["issues"].append(name + "_timestamps_not_strictly_monotonic")
            for directory, name, n in [
                ("_camera", "segment", len(ct)),
                ("lidar", "rng", len(lt)),
            ]:
                ix = np.fromfile(b / directory / (name + "_i"), "<i8")
                if (
                    len(ix) != n + 1
                    or not np.all(np.diff(ix) > 0)
                    or ix[0] != 0
                    or ix[-1] != (b / directory / name).stat().st_size
                ):
                    record["issues"].append(directory + "_" + name + "_offset_mismatch")
            pose = np.load(b / "_radar/pose.npz")
            pm = np.asarray(pose["mask"], bool)
            if len(pm) != len(rt) or len(pose["t"]) != int(pm.sum()):
                record["issues"].append("radar_pose_index_mismatch")
            lp = np.load(b / "_lidar/pose.npz")
            lm = np.asarray(lp["mask"], bool)
            if len(lm) != len(lt) or len(lp["t"]) != int(lm.sum()):
                record["issues"].append("lidar_pose_index_mismatch")
            if s in cfg["quarantine"]:
                record["issues"].append("plan_quarantine")
            if split is None:
                record["issues"].append("unassigned_place")
            if record["issues"]:
                raise ValueError(",".join(record["issues"]))
            ri_valid = np.flatnonzero(valid.astype(bool) & pm)
            li_valid = np.flatnonzero(lm)
            start = float(max(rt[ri_valid[0]], lt[li_valid[0]], ct[0]))
            stop = float(min(rt[ri_valid[-1]], lt[li_valid[-1]], ct[-1]))
            record["window_origin_s"] = start
            centers = start + (np.arange(math.floor((stop - start) * hz)) + 0.5) / hz
            li = li_valid[nearest(lt[li_valid], centers)]
            ri = ri_valid[nearest(rt[ri_valid], lt[li])]
            ci = nearest(ct, rt[ri])
            rgap = ct[ci] - rt[ri]
            lgap = lt[li] - rt[ri]
            keep = (abs(rgap) <= cfg["max_camera_gap_s"]) & (
                abs(lgap) <= cfg["max_lidar_gap_s"]
            )
            raw_pose_ids = np.flatnonzero(pm)
            seen = set()
            local = []
            reader = SequenceReader(root, s)
            for q in np.linspace(0, len(ct) - 1, min(len(ct), checks), dtype=int):
                sem = reader.semantic(int(q))
                if sem.min() < 0 or sem.max() > 7:
                    raise ValueError("illegal_semantic_class")
            reader.close()
            for k in np.flatnonzero(keep):
                r = int(ri[k])
                if r in seen:
                    continue
                seen.add(r)
                pi = int(np.searchsorted(raw_pose_ids, r))
                ego = np.linalg.solve(pose["rot"][pi], pose["vel"][pi])
                local.append(
                    {
                        "frame_uid": uid(s, r),
                        "sequence": s,
                        "scene": scene,
                        "place": place,
                        "split": split,
                        "radar_index": r,
                        "camera_index": int(ci[k]),
                        "lidar_index": int(li[k]),
                        "radar_ref": str(b / "radar/iq"),
                        "radar_spec_id": scene
                        + "_"
                        + str(record["radar_spec"]["doppler_resolution"]),
                        "sync": {
                            "radar_time": float(rt[r]),
                            "camera_time": float(ct[ci[k]]),
                            "lidar_time": float(lt[li[k]]),
                            "camera_gap_ms": float(rgap[k] * 1000),
                            "lidar_gap_ms": float(lgap[k] * 1000),
                        },
                        "pose_index": pi,
                        "ego_flu": ego.tolist(),
                        "sync_verification": "shared_timestamp_basis_nearest_match_pending_motion_audit",
                    }
                )
            record["status"] = "eligible"
            record["candidate_frames"] = len(local)
            good[split] += 1
            candidates.extend(local)
        except Exception as e:
            record["status"] = "quarantined"
            record["error"] = str(e)
            failures.append({"sequence": s, "error": str(e)})
        sequence_rows.append(record)
        print(
            json.dumps(
                {
                    "sequence": s,
                    "status": record["status"],
                    "candidates": record.get("candidate_frames", 0),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    atomic_jsonl(out / "manifests/sequences.jsonl", sequence_rows)
    atomic_jsonl(out / "manifests/candidates.jsonl", candidates)
    atomic_json(
        out / "reports/inventory.json",
        {
            "sample_hz": hz,
            "pilot_frames_by_scene": budgets,
            "seed": seed,
            "semantic_checks_per_sequence": checks,
            "nominal_sequences": dict(nominal),
            "eligible_sequences": dict(good),
            "raw_radar_frames": sum(
                r.get("counts", {}).get("iq", 0) for r in sequence_rows
            ),
            "candidate_frames": dict(Counter(r["split"] for r in candidates)),
            "quarantined": failures,
            "split_status": "provisional_pending_cross_location_overlap_audit",
        },
    )
    # Pilot thresholds must be fitted on train observations only.
    rng = np.random.default_rng(seed)
    pilot = []
    for scene, budget in sorted(budgets.items()):
        groups = {}
        for r in candidates:
            if r["split"] == "train" and r["scene"] == scene:
                groups.setdefault(r["sequence"], []).append(r)
        active = sorted(groups)
        rng.shuffle(active)
        counts = Counter()
        remaining = budget
        while remaining and active:
            for seq in active[:remaining]:
                counts[seq] += 1
                remaining -= 1
            active = [seq for seq in active if counts[seq] < len(groups[seq])]
        for seq, count in counts.items():
            indices = rng.choice(len(groups[seq]), size=count, replace=False)
            pilot.extend(groups[seq][i] for i in indices)
    pilot.sort(key=lambda r: (r["sequence"], r["radar_index"]))
    atomic_jsonl(out / "manifests/pilot_frames.jsonl", pilot)
    print(
        "FINISHED",
        json.dumps({"pilot_frames": len(pilot), "candidates": len(candidates)}),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    a = p.parse_args()
    run(config(a.config))
