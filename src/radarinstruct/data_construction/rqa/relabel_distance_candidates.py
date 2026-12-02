"""Resume automatic-distance migration while preserving all human records."""

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

from .calibrate_camera_lidar import destagger, ouster_xyz
from .common import SequenceReader, atomic_json, rows, sha256
from .distance_review_auto import ensure_automatic_labels
from .distance_review_common import (
    DISTANCE_POLICY,
    frame_dir,
    load_calibration,
    read_frame,
)


def run(cfg, worker):
    output = Path(cfg["output"])
    manifest = output / f"manifests/worker_{worker}.jsonl"
    data = list(rows(manifest))
    cfg["calibration_sha256"] = sha256(output / "config/calibration.json")
    cal = load_calibration(cfg)
    started = time.time()
    counts = Counter()
    reader = None
    meta = None
    sequence = None
    report = output / f"reports/automatic_relabel_worker_{worker}.json"

    def progress(state):
        result = {
            "worker": worker,
            "pid": os.getpid(),
            "state": state,
            "distance_policy": DISTANCE_POLICY,
            "assigned": len(data),
            **dict(counts),
            "elapsed_s": time.time() - started,
            "updated": time.time(),
        }
        atomic_json(report, result)
        return result

    progress("running")
    try:
        # One reader per sequence avoids re-reading large offset arrays per frame.
        for f in data:
            if not (frame_dir(cfg, f["frame_uid"]) / "frame.json").exists():
                counts["not_ready"] += 1
                continue
            try:
                frame = read_frame(cfg, f["frame_uid"])

                def geometry():
                    nonlocal reader, meta, sequence
                    if frame["sequence"] != sequence:
                        if reader:
                            reader.close()
                        reader = SequenceReader(cfg["root"], frame["sequence"])
                        meta = json.loads(
                            (reader.base / "lidar/lidar.json").read_text()
                        )
                        sequence = frame["sequence"]
                    raw = reader.block(
                        "lidar", "rng", frame["lidar_index"], "<u2", (128, 2048)
                    )
                    return destagger(ouster_xyz(raw, meta), meta).reshape(
                        -1, 3
                    ), destagger(raw, meta)

                automatic, _, computed = ensure_automatic_labels(
                    cfg, frame, cal, geometry
                )
                counts["completed"] += 1
                counts["recomputed" if computed else "cached"] += 1
                counts["instances"] += len(automatic)
                counts["automatic_distances"] += sum(
                    a["available"] for a in automatic.values()
                )
            except Exception as e:
                counts["failed"] += 1
                atomic_json(
                    output
                    / f"reports/automatic_relabel_failures/{f['frame_uid']}.json",
                    {"frame_uid": f["frame_uid"], "worker": worker, "error": str(e)},
                )
                print("RELABEL_FAILED", f["frame_uid"], str(e), flush=True)
            if sum(counts[k] for k in ["completed", "not_ready", "failed"]) % 25 == 0:
                progress("running")
    finally:
        if reader:
            reader.close()
    result = progress("completed")
    print(json.dumps(result), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--worker", type=int, required=True)
    args = parser.parse_args()
    run(json.loads(Path(args.config).read_text()), args.worker)
