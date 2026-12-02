"""Loopback-only IQ-1M review service; JSON annotations are durable evidence.

SQLite is on server-local disk for concurrent workers. The index is recoverable
from the immutable manifest, frame assets, and shared annotation event files.
"""

import argparse
import gzip
import json
import mimetypes
import re
import threading
import time
import traceback
import uuid
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from .calibrate_camera_lidar import fisheye_domain, project
from .common import atomic_json, rows, sha256
from .distance_review_auto import ensure_automatic_labels, frame_write_lock
from .distance_review_common import (
    DISTANCE_POLICY,
    NO_POINT_POLICY,
    POINT_DISCARD_POLICY,
    POINT_REVIEW_POLICY,
    annotate_distance,
    annotate_surface,
    auto_accept_allowed,
    auto_accept_sql,
    automatic_accept_record,
    automatic_discard_message,
    automatic_discard_record,
    cloud,
    connect,
    contour,
    estimate_surface,
    frame_dir,
    load_calibration,
    membership,
    parameters,
    read_frame,
    record_completed,
    requires_projection_recheck,
    reviewed_distance,
    schema,
)
from .frame_exclusions import REASONS as FRAME_EXCLUSION_REASONS
from .frame_exclusions import (
    assert_frame_eligible,
    frame_exclusion,
    restore_frame_exclusions,
)
from .sampling import manifest_path


class Conflict(ValueError):
    pass


class ReviewApp:
    def __init__(self, cfg, web):
        self.cfg = cfg
        self.web = Path(web)
        self.output = Path(cfg["output"])
        self.lock = threading.RLock()
        self.sam_lock = threading.Lock()
        self.sam = None
        self.cal = load_calibration(cfg)
        self.cfg["calibration_sha256"] = sha256(self.output / "config/calibration.json")
        with connect(cfg) as db:
            schema(db)
        with connect(cfg) as db:
            has_frames = db.execute("SELECT count(*) FROM frames").fetchone()[0] > 0
        if has_frames:
            restore_frame_exclusions(cfg)
        with connect(cfg) as db:
            for path in (self.output / "annotations/current").glob("*.json"):
                record = json.loads(path.read_text())
                db.execute(
                    "UPDATE instances SET projection_recheck=? WHERE uid=? AND instance_id=?",
                    (
                        int(requires_projection_recheck(record)),
                        record["frame_uid"],
                        record["instance_id"],
                    ),
                )

    def edits(self, uid):
        path = frame_dir(self.cfg, uid) / "mask_edits.json"
        return json.loads(path.read_text()) if path.exists() else {}

    def current(self, uid, iid):
        path = self.output / f"annotations/current/{uid}_{iid}.json"
        return json.loads(path.read_text()) if path.exists() else None

    def frame(self, uid):
        f = read_frame(self.cfg, uid)
        exclusion = frame_exclusion(self.cfg, uid)
        f["frame_exclusion"] = exclusion
        f["dataset_eligible"] = exclusion is None
        automatic, edits, _ = ensure_automatic_labels(self.cfg, f, self.cal)
        f["distance_policy"] = DISTANCE_POLICY
        for i in f["instances"]:
            iid = i["instance_id"]
            i["current_contours"] = i["initial_contours"]
            if iid in edits:
                i.update(edits[iid])
            proposal = automatic[iid]
            i["candidate"] = proposal["candidate"]
            i["candidate_point_ids"] = proposal["point_ids"]
            i["automatic_distance_m"] = proposal["candidate"].get(
                "candidate_distance_m"
            )
            i["automatic_label_id"] = proposal["automatic_label_id"]
            i["review"] = self.current(uid, iid)
            i["reviewed_distance_m"] = reviewed_distance(i["review"])
            i["auto_discarded"] = proposal["auto_discarded"]
            i["automatic_discard"] = (
                automatic_discard_record(
                    uid,
                    iid,
                    points=len(proposal["point_ids"]),
                    distance=i["automatic_distance_m"],
                    iqr=proposal["candidate"].get("iqr_m"),
                    context=proposal.get("context_id"),
                )
                if i["auto_discarded"]
                else None
            )
            i["auto_accepted"] = auto_accept_allowed(
                len(proposal["point_ids"]), i["review"]
            )
            i["automatic_review"] = (
                automatic_accept_record(
                    uid,
                    iid,
                    len(proposal["point_ids"]),
                    i["automatic_distance_m"],
                    proposal["candidate"].get("iqr_m"),
                    proposal.get("context_id"),
                )
                if i["auto_accepted"]
                else None
            )
            i["review_requires_projection_recheck"] = not (
                i["auto_discarded"] or i["auto_accepted"]
            ) and requires_projection_recheck(i["review"])
            i["distance_m"] = (
                i["reviewed_distance_m"]
                if i["reviewed_distance_m"] is not None
                else i["automatic_distance_m"]
            )
            if i["review_requires_projection_recheck"] or i["auto_accepted"]:
                i["distance_m"] = i["automatic_distance_m"]
            if i["review"] and i["review"]["decision"] in ["discarded", "no_return"]:
                i["distance_m"] = None
            if i["auto_discarded"]:
                i["distance_m"] = None
            if exclusion:
                i.update(
                    frame_excluded=True,
                    frame_exclusion_reason=FRAME_EXCLUSION_REASONS[exclusion["reason"]],
                    auto_discarded=True,
                    auto_accepted=False,
                    automatic_review=None,
                    review_requires_projection_recheck=False,
                    distance_m=None,
                )
            i["mask_url"] = f"/assets/{uid}/{i['mask_file']}"
        f["rgb_url"] = f"/assets/{uid}/rgb.jpg"
        xyz, rng, _, _, meta = cloud(self.cfg["root"], f["sequence"], f["lidar_index"])
        f["lidar_pixel_shift_by_row"] = meta["lidar_data_format"]["pixel_shift_by_row"]
        f["lidar_grid_size"] = [rng.shape[1], rng.shape[0]]
        uv, _ = project(
            xyz, parameters(self.cal), self.cal["camera_intrinsics"], scale=1.0
        )
        valid = (
            (rng.ravel() > 0)
            & np.isfinite(uv).all(1)
            & (uv[:, 0] >= 0)
            & (uv[:, 0] < 1920)
            & (uv[:, 1] >= 0)
            & (uv[:, 1] < 1080)
        )
        columns = np.flatnonzero(valid) % rng.shape[1]
        f["lidar_camera_columns"] = (
            [int(columns.min()), int(columns.max()) + 1]
            if len(columns)
            else [512, 1536]
        )
        f["projection_domain"] = fisheye_domain(self.cal["camera_intrinsics"])
        return f

    @lru_cache(maxsize=3)
    def lidar_binary(self, uid):
        f = read_frame(self.cfg, uid)
        xyz, rng, rfl, nir, _ = cloud(self.cfg["root"], f["sequence"], f["lidar_index"])
        uv, z = project(
            xyz, parameters(self.cal), self.cal["camera_intrinsics"], scale=1.0
        )
        uv[(z <= 0.1) | (rng.ravel() == 0)] = np.nan
        radar = np.linalg.norm(xyz - self.cfg["radar_centre_in_os_sensor_m"], axis=1)
        radar[rng.ravel() == 0] = np.nan
        data = np.column_stack(
            [rng.ravel() * 0.001, radar, rfl.ravel(), nir.ravel(), uv]
        ).astype("<f4")
        return gzip.compress(data.tobytes(), compresslevel=1)

    def stats(self):
        with connect(self.cfg) as db:
            frames = {
                r[0]: r[1]
                for r in db.execute(
                    "SELECT status,count(*) FROM frames GROUP BY status"
                )
            }
            eligible = (
                "NOT EXISTS(SELECT 1 FROM frame_exclusions e WHERE e.uid=instances.uid)"
            )
            reviews = {
                r[0]: r[1]
                for r in db.execute(
                    f"SELECT CASE WHEN auto_discarded=1 THEN 'auto_discarded' WHEN {auto_accept_sql()} THEN 'auto_accepted' ELSE review_status END AS effective_status,count(*) FROM instances WHERE {eligible} GROUP BY effective_status"
                )
            }
            instances = db.execute(
                "SELECT count(*),sum(supported) FROM instances WHERE " + eligible
            ).fetchone()
            recheck = db.execute(
                f"SELECT count(*) FROM instances WHERE {eligible} AND projection_recheck=1 AND auto_discarded=0 AND NOT {auto_accept_sql()}"
            ).fetchone()[0]
            exclusions = {
                r[0]: r[1]
                for r in db.execute(
                    "SELECT reason,count(*) FROM frame_exclusions GROUP BY reason"
                )
            }
            original_instances = db.execute(
                "SELECT count(*) FROM instances"
            ).fetchone()[0]
            split = {
                r[0]: r[1]
                for r in db.execute(
                    "SELECT split,count(*) FROM frames f WHERE NOT EXISTS(SELECT 1 FROM frame_exclusions e WHERE e.uid=f.uid) GROUP BY split"
                )
            }
        workers = []
        for p in sorted((self.output / "reports").glob("worker_*.json")):
            r = json.loads(p.read_text())
            r["heartbeat_age_s"] = time.time() - r["updated"]
            workers.append(r)
        relabel = [
            json.loads(p.read_text())
            for p in sorted(
                (self.output / "reports").glob("automatic_relabel_worker_*.json")
            )
        ]
        return {
            "frames": frames,
            "total_frames": sum(frames.values()),
            "eligible_frames": sum(frames.values()) - sum(exclusions.values()),
            "excluded_frames": sum(exclusions.values()),
            "quarantined_frames": exclusions.get("UNCERTAIN", 0),
            "frame_exclusion_reasons": exclusions,
            "original_instances": original_instances,
            "excluded_instances": original_instances - instances[0],
            "instances": instances[0],
            "supported_instances": instances[1] or 0,
            "automatic_distances": instances[1] or 0,
            "distance_policy": DISTANCE_POLICY,
            "automatic_relabel": relabel,
            "reviews": reviews,
            "automatic_discarded_instances": reviews.get("auto_discarded", 0),
            "no_point_policy": NO_POINT_POLICY,
            "automatic_accepted_instances": reviews.get("auto_accepted", 0),
            "point_review_policy": POINT_REVIEW_POLICY,
            "point_discard_policy": POINT_DISCARD_POLICY,
            "projection_recheck_instances": recheck,
            "splits": split,
            "workers": workers,
            "numeric_rqa_export_enabled": False,
            "calibration_sha256": sha256(self.output / "config/calibration.json"),
        }

    def listing(self, q):
        where = []
        args = []
        eligibility = q.get("eligibility", ["eligible"])[0]
        if eligibility == "excluded":
            where.append("EXISTS(SELECT 1 FROM frame_exclusions e WHERE e.uid=f.uid)")
        elif eligibility != "all":
            where.append(
                "NOT EXISTS(SELECT 1 FROM frame_exclusions e WHERE e.uid=f.uid)"
            )
        for key in ["scene", "split", "status"]:
            value = q.get(key, [""])[0]
            if value:
                where.append("f." + key + "=?")
                args.append(value)
        search = q.get("search", [""])[0].strip()
        if search:
            where.append("(f.uid LIKE ? OR f.sequence LIKE ?)")
            args.extend(["%" + search + "%"] * 2)
        review = q.get("review", [""])[0]
        if review in ["unsupported", "auto_discarded"]:
            where.append(
                "EXISTS(SELECT 1 FROM instances i WHERE i.uid=f.uid AND i.auto_discarded=1)"
            )
        elif review == "pending":
            where.append(
                f"EXISTS(SELECT 1 FROM instances i WHERE i.uid=f.uid AND i.auto_discarded=0 AND NOT {auto_accept_sql('i')} AND (i.review_status='pending' OR i.projection_recheck=1))"
            )
        elif review == "auto_accepted":
            where.append(
                f"EXISTS(SELECT 1 FROM instances i WHERE i.uid=f.uid AND {auto_accept_sql('i')})"
            )
        elif review == "reviewed":
            where.append(
                f"EXISTS(SELECT 1 FROM instances i WHERE i.uid=f.uid AND i.auto_discarded=0 AND (i.review_status!='pending' OR {auto_accept_sql('i')}))"
            )
        elif review == "discarded":
            where.append(
                "EXISTS(SELECT 1 FROM instances i WHERE i.uid=f.uid AND (i.review_status='discarded' OR i.auto_discarded=1))"
            )
        elif review == "projection_recheck":
            where.append(
                f"EXISTS(SELECT 1 FROM instances i WHERE i.uid=f.uid AND i.auto_discarded=0 AND NOT {auto_accept_sql('i')} AND i.projection_recheck=1)"
            )
        limit = max(1, min(100, int(q.get("limit", ["30"])[0])))
        offset = max(0, int(q.get("offset", ["0"])[0]))
        sql = " FROM frames f" + (" WHERE " + " AND ".join(where) if where else "")
        with connect(self.cfg) as db:
            total = db.execute("SELECT count(*)" + sql, args).fetchone()[0]
            result = [
                dict(r)
                for r in db.execute(
                    f"SELECT uid,sequence,scene,split,ordinal,status,instance_count,supported_count,reviewed_count,error,(SELECT reason FROM frame_exclusions e WHERE e.uid=f.uid) AS frame_exclusion_reason,(SELECT count(*) FROM instances i WHERE i.uid=f.uid AND i.auto_discarded=1) AS auto_discarded_count,(SELECT count(*) FROM instances i WHERE i.uid=f.uid AND {auto_accept_sql('i')}) AS auto_accepted_count"
                    + sql
                    + " ORDER BY f.ordinal LIMIT ? OFFSET ?",
                    args + [limit, offset],
                )
            ]
        for item in result:
            if item["frame_exclusion_reason"]:
                item["auto_accepted_count"] = 0
                item["frame_exclusion_reason_text"] = FRAME_EXCLUSION_REASONS[
                    item["frame_exclusion_reason"]
                ]
        return {"total": total, "offset": offset, "frames": result}

    def export_records(self):
        records = {
            (r["frame_uid"], r["instance_id"]): r
            for r in (
                json.loads(p.read_text())
                for p in (self.output / "annotations/current").glob("*.json")
            )
        }
        with connect(self.cfg) as db:
            discarded = db.execute(
                "SELECT uid,instance_id,projected_points,automatic_distance_m,automatic_iqr_m,automatic_context_id FROM instances WHERE auto_discarded=1"
            ).fetchall()
            accepted = db.execute(
                f"SELECT uid,instance_id,projected_points,automatic_distance_m,automatic_iqr_m,automatic_context_id FROM instances WHERE {auto_accept_sql()}"
            ).fetchall()
        for uid, iid, n, d, iqr, context in discarded:
            records[uid, iid] = automatic_discard_record(
                uid,
                iid,
                records.get((uid, iid)),
                points=n,
                distance=d,
                iqr=iqr,
                context=context,
            )
        for uid, iid, n, d, iqr, context in accepted:
            records[uid, iid] = automatic_accept_record(
                uid, iid, n, d, iqr, context, records.get((uid, iid))
            )
        with connect(self.cfg) as db:
            excluded = {r[0] for r in db.execute("SELECT uid FROM frame_exclusions")}
        return [records[key] for key in sorted(records) if key[0] not in excluded]

    def save_review(self, uid, iid, payload, batch_id=None):
        with self.lock, frame_write_lock(self.cfg, uid):
            assert_frame_eligible(self.cfg, uid)
            with connect(self.cfg) as db:
                indexed = db.execute(
                    "SELECT auto_discarded,projected_points FROM instances WHERE uid=? AND instance_id=?",
                    (uid, iid),
                ).fetchone()
            if indexed and indexed[0]:
                raise ValueError(automatic_discard_message(indexed[1]))
            previous = self.current(uid, iid)
            revision = previous["revision"] if previous else 0
            if (
                type(payload.get("revision")) is not int
                or payload["revision"] != revision
            ):
                raise Conflict("标注版本已变化，请重新载入实例。")
            edits = self.edits(uid)
            mask = edits.get(iid)
            mask_revision = mask["mask_revision"] if mask else 0
            if payload.get("mask_revision", 0) != mask_revision:
                raise Conflict("mask已变化，请重新载入后审核。")
            if "action" in payload:
                f = read_frame(self.cfg, uid)
                inst = next(
                    (i for i in f["instances"] if i["instance_id"] == iid), None
                )
                if inst is None:
                    raise ValueError("unknown instance")
                if mask:
                    inst = {**inst, **mask}
                proposals, _, _ = ensure_automatic_labels(
                    self.cfg, f, self.cal, locked=True
                )
                record = annotate_distance(
                    self.cfg, f, inst, payload, proposals[iid], previous
                )
            else:
                record = annotate_surface(self.cfg, uid, iid, payload)
            if mask:
                record["mask_identity"] = mask["mask_sha256"]
            record.update({"revision": revision + 1, "saved_at": time.time()})
            if batch_id:
                record["batch_id"] = batch_id
            event = (
                self.output
                / f"annotations/events/{uid}_{iid}_{record['revision']:06d}.json"
            )
            if event.exists():
                raise Conflict("已存在该审核版本，请重新载入。")
            atomic_json(event, record)
            atomic_json(self.output / f"annotations/current/{uid}_{iid}.json", record)
            with connect(self.cfg) as db:
                db.execute(
                    "UPDATE instances SET review_status=?,revision=?,projection_recheck=0 WHERE uid=? AND instance_id=?",
                    (record["decision"], record["revision"], uid, iid),
                )
                db.execute(
                    "UPDATE frames SET reviewed_count=(SELECT count(*) FROM instances WHERE uid=? AND review_status!='pending') WHERE uid=?",
                    (uid, uid),
                )
            return record

    def save_batch(self, uid, payload):
        """Keep per-instance versions and report partial failures explicitly."""
        action = payload.get("action")
        items = payload.get("instances")
        if action not in ["confirm", "discard"]:
            raise ValueError("批量操作仅支持确定或舍弃。")
        reviewer = str(payload.get("reviewer", "")).strip()
        if not reviewer or len(reviewer) > 100:
            raise ValueError("请输入审核员姓名。")
        if not isinstance(items, list) or not 1 <= len(items) <= 512:
            raise ValueError("请选择1至512个实例。")
        ids = []
        for item in items:
            if not isinstance(item, dict) or not re.fullmatch(
                r"(person|vehicle)_\d+", str(item.get("instance_id", ""))
            ):
                raise ValueError("无效的实例列表。")
            ids.append(item["instance_id"])
        if len(set(ids)) != len(ids):
            raise ValueError("实例列表包含重复目标。")
        batch_id = uuid.uuid4().hex
        records = []
        errors = []
        with self.lock:
            for iid, item in zip(ids, items):
                request = {**item, "action": action, "reviewer": reviewer}
                try:
                    records.append(self.save_review(uid, iid, request, batch_id))
                except (ValueError, TypeError, KeyError) as e:
                    errors.append(
                        {
                            "instance_id": iid,
                            "error": str(e),
                            "status": 409 if isinstance(e, Conflict) else 400,
                        }
                    )
                except Exception:
                    traceback.print_exc()
                    errors.append(
                        {
                            "instance_id": iid,
                            "error": "保存未完成，请重新载入检查该目标的当前记录。",
                            "status": 500,
                        }
                    )
        return {
            "frame_uid": uid,
            "batch_id": batch_id,
            "action": action,
            "records": records,
            "errors": errors,
        }

    def refine_mask(self, uid, iid, payload):
        assert_frame_eligible(self.cfg, uid)
        reviewer = str(payload.get("reviewer", "")).strip()
        if not reviewer:
            raise ValueError("请输入审核员姓名。")
        pts = np.array(payload.get("points", []), dtype=float)
        labels = np.array(payload.get("labels", []), dtype=int)
        if (
            pts.ndim != 2
            or pts.shape[1] != 2
            or not 1 <= len(pts) <= 64
            or len(labels) != len(pts)
            or not np.isfinite(pts).all()
        ):
            raise ValueError("invalid SAM2 prompts")
        if (
            np.any(pts < 0)
            or np.any(pts[:, 0] >= 1920)
            or np.any(pts[:, 1] >= 1080)
            or np.any((labels != 0) & (labels != 1))
        ):
            raise ValueError("invalid prompt coordinates")
        f = read_frame(self.cfg, uid)
        i = next((i for i in f["instances"] if i["instance_id"] == iid), None)
        if i is None:
            raise ValueError("unknown instance")
        with self.sam_lock:
            import torch

            if self.sam is None:
                from sam2.build_sam import build_sam2
                from sam2.sam2_image_predictor import SAM2ImagePredictor

                torch.set_num_threads(2)
                models = Path(
                    self.cfg.get(
                        "models_root", Path(self.cfg["existing_output"]) / "models"
                    )
                )
                self.sam = SAM2ImagePredictor(
                    build_sam2(
                        "configs/sam2.1/sam2.1_hiera_s.yaml",
                        str(models / "sam2.1_hiera_small.pt"),
                        device=self.cfg.get("review_device", "cuda:0"),
                        apply_postprocessing=False,
                    )
                )
            rgb = cv2.cvtColor(
                cv2.imread(str(frame_dir(self.cfg, uid) / "rgb.jpg")), cv2.COLOR_BGR2RGB
            )
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                self.sam.set_image(rgb)
                mm, scores, _ = self.sam.predict(
                    point_coords=pts,
                    point_labels=labels,
                    box=np.array(i["box_xyxy"]),
                    multimask_output=True,
                )
            mask = mm[int(np.argmax(scores))].astype(np.uint8) > 0
        if not mask.any():
            raise ValueError("SAM2生成空mask，请调整提示点。")
        with self.lock, frame_write_lock(self.cfg, uid):
            edits = self.edits(uid)
            old = edits.get(iid)
            rev = old["mask_revision"] if old else 0
            if payload.get("mask_revision", 0) != rev:
                raise Conflict("mask版本已变化，请重新载入。")
            folder = frame_dir(self.cfg, uid)
            rev += 1
            name = f"{iid}_mask_v{rev}.png"
            cv2.imwrite(str(folder / name), mask.astype(np.uint8) * 255)
            masks = []
            for inst in f["instances"]:
                path = folder / (
                    edits.get(inst["instance_id"], {}).get(
                        "mask_file", inst["mask_file"]
                    )
                )
                m = mask if inst["instance_id"] == iid else cv2.imread(str(path), 0) > 0
                masks.append(m)
            xyz, rng, _, _, _ = cloud(self.cfg["root"], f["sequence"], f["lidar_index"])
            selections, _ = membership(
                xyz, rng, masks, self.cal, f["radar_max_range_m"], self.cfg
            )
            ids = selections[
                next(j for j, v in enumerate(f["instances"]) if v["instance_id"] == iid)
            ]
            candidate, local = estimate_surface(xyz[ids], self.cfg)
            points_file = f"{iid}_points_v{rev}.npy"
            np.save(folder / points_file, ids[local].astype(np.int32))
            edit = {
                "mask_revision": rev,
                "mask_file": name,
                "mask_sha256": sha256(folder / name),
                "points_file": points_file,
                "current_contours": contour(mask),
                "candidate": candidate,
                "reviewer": reviewer,
                "saved_at": time.time(),
                "sam_prompts": {"points": pts.tolist(), "labels": labels.tolist()},
            }
            # A changed boundary can alter overlap exclusion for other masks.
            # Refresh their automatic proposals while preserving human point sets.
            for other, other_ids in zip(f["instances"], selections):
                oid = other["instance_id"]
                if oid == iid:
                    continue
                proposal, local_ids = estimate_surface(xyz[other_ids], self.cfg)
                existing = edits.get(oid, {})
                other_file = f"{oid}_context_{iid}_v{rev}.npy"
                np.save(folder / other_file, other_ids[local_ids].astype(np.int32))
                edits[oid] = {
                    **existing,
                    "mask_revision": existing.get("mask_revision", 0),
                    "mask_file": existing.get("mask_file", other["mask_file"]),
                    "mask_sha256": existing.get("mask_sha256", other["mask_sha256"]),
                    "current_contours": existing.get(
                        "current_contours", other["initial_contours"]
                    ),
                    "points_file": other_file,
                    "candidate": proposal,
                    "candidate_context_change": {
                        "instance_id": iid,
                        "mask_revision": rev,
                    },
                }
            atomic_json(folder / f"{iid}_mask_v{rev}.json", edit)
            edits[iid] = edit
            atomic_json(folder / "mask_edits.json", edits)
            current = self.current(uid, iid)
            if current:
                current.update(
                    {
                        "revision": current["revision"] + 1,
                        "decision": "pending",
                        "mask_revision": rev,
                        "mask_identity": edit["mask_sha256"],
                        "previous_distance_m": reviewed_distance(current),
                        "distance_m": None,
                        "distance_at_lidar_scan_time_reviewed": False,
                        "distance_at_radar_time_valid": False,
                        "note": current.get("note", "")
                        + "\nmask更新后需重新审核对应表面。",
                        "saved_at": time.time(),
                    }
                )
                atomic_json(
                    self.output
                    / f"annotations/events/{uid}_{iid}_{current['revision']:06d}.json",
                    current,
                )
                atomic_json(
                    self.output / f"annotations/current/{uid}_{iid}.json", current
                )
            with connect(self.cfg) as db:
                for oid, value in edits.items():
                    db.execute(
                        "UPDATE instances SET supported=? WHERE uid=? AND instance_id=?",
                        (int(value["candidate"]["valid_support"]), uid, oid),
                    )
                db.execute(
                    "UPDATE instances SET supported=?,review_status='pending',revision=?,projection_recheck=0 WHERE uid=? AND instance_id=?",
                    (
                        int(candidate["valid_support"]),
                        current["revision"] if current else 0,
                        uid,
                        iid,
                    ),
                )
                db.execute(
                    "UPDATE frames SET supported_count=(SELECT sum(supported) FROM instances WHERE uid=?),reviewed_count=(SELECT count(*) FROM instances WHERE uid=? AND review_status!='pending') WHERE uid=?",
                    (uid, uid, uid),
                )
            ensure_automatic_labels(self.cfg, f, self.cal, locked=True)
            return edit

    def recover(self):
        """Explicit recovery command; normal startup never scans all assets."""
        with connect(self.cfg) as db:
            for r in rows(
                manifest_path(self.output / "manifests", "selected_frames.jsonl")
            ):
                db.execute(
                    "INSERT OR IGNORE INTO frames(uid,sequence,scene,split,ordinal,worker,metadata,updated) VALUES(?,?,?,?,?,?,?,?)",
                    (
                        r["frame_uid"],
                        r["sequence"],
                        r["scene"],
                        r["split"],
                        r["ordinal"],
                        r["worker"],
                        json.dumps(r),
                        time.time(),
                    ),
                )
        for p in (self.output / "frames").glob("*/*/frame.json"):
            f = json.loads(p.read_text())
            record_completed(self.cfg, f)
            ensure_automatic_labels(self.cfg, f, self.cal)
        with connect(self.cfg) as db:
            for p in (self.output / "annotations/current").glob("*.json"):
                r = json.loads(p.read_text())
                db.execute(
                    "UPDATE instances SET review_status=?,revision=?,projection_recheck=? WHERE uid=? AND instance_id=?",
                    (
                        r["decision"],
                        r["revision"],
                        int(requires_projection_recheck(r)),
                        r["frame_uid"],
                        r["instance_id"],
                    ),
                )
            db.execute(
                "UPDATE frames SET reviewed_count=(SELECT count(*) FROM instances i WHERE i.uid=frames.uid AND i.review_status!='pending')"
            )
            db.execute(
                "UPDATE frames SET supported_count=(SELECT sum(supported) FROM instances i WHERE i.uid=frames.uid) WHERE status='ready'"
            )
        restore_frame_exclusions(self.cfg)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def send(
        self,
        data,
        ctype="application/json; charset=utf-8",
        status=200,
        compressed=False,
    ):
        if not isinstance(data, bytes):
            data = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if compressed:
            self.send_header("Content-Encoding", "gzip")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        app = self.server.app
        u = urlparse(self.path)
        q = parse_qs(u.query)
        try:
            if u.path == "/api/stats":
                self.send(app.stats())
                return
            if u.path == "/api/frames":
                self.send(app.listing(q))
                return
            if u.path == "/api/export":
                records = app.export_records()
                self.send(
                    (
                        "\n".join(json.dumps(r, ensure_ascii=False) for r in records)
                        + "\n"
                    ).encode(),
                    "application/x-ndjson",
                )
                return
            m = re.fullmatch(r"/api/frame/([0-9a-f]{20})(/lidar.bin)?", u.path)
            if m:
                if m[2]:
                    self.send(
                        app.lidar_binary(m[1]),
                        "application/octet-stream",
                        compressed=True,
                    )
                else:
                    self.send(app.frame(m[1]))
                return
            m = re.fullmatch(
                r"/assets/([0-9a-f]{20})/([a-zA-Z0-9_]+\.(?:png|jpg))", u.path
            )
            if m:
                path = frame_dir(app.cfg, m[1]) / m[2]
                self.send(path.read_bytes(), mimetypes.guess_type(path.name)[0])
                return
            name = {
                "/": "index.html",
                "/app.js": "app.js",
                "/selection.js": "selection.js",
                "/style.css": "style.css",
            }.get(u.path)
            if name:
                path = app.web / name
                self.send(
                    path.read_bytes(), mimetypes.guess_type(name)[0] + "; charset=utf-8"
                )
                return
            self.send({"error": "not found"}, status=404)
        except FileNotFoundError:
            self.send({"error": "当前帧尚未生成或文件不存在。"}, status=404)
        except ValueError as e:
            self.send({"error": str(e)}, status=400)
        except Exception:
            traceback.print_exc()
            self.send({"error": "服务器处理失败，请查看服务日志。"}, status=500)

    def do_POST(self):
        try:
            origin = self.headers.get("Origin")
            if origin and urlparse(origin).netloc != self.headers.get("Host"):
                raise ValueError("cross-origin writes denied")
            if "application/json" not in self.headers.get("Content-Type", ""):
                raise ValueError("JSON required")
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 4 * 1024 * 1024:
                raise ValueError("invalid request size")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("JSON object required")
            batch = re.fullmatch(
                r"/api/frame/([0-9a-f]{20})/reviews", urlparse(self.path).path
            )
            if batch:
                self.send(self.server.app.save_batch(batch[1], payload))
                return
            m = re.fullmatch(
                r"/api/frame/([0-9a-f]{20})/instance/(person_\d+|vehicle_\d+)/(review|mask)",
                urlparse(self.path).path,
            )
            if not m:
                self.send({"error": "not found"}, status=404)
                return
            app = self.server.app
            self.send(
                app.save_review(m[1], m[2], payload)
                if m[3] == "review"
                else app.refine_mask(m[1], m[2], payload)
            )
        except Conflict as e:
            self.send({"error": str(e)}, status=409)
        except (ValueError, TypeError, KeyError) as e:
            self.send({"error": str(e)}, status=400)
        except Exception:
            traceback.print_exc()
            self.send({"error": "标注未保存，请查看服务日志。"}, status=500)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--web")
    p.add_argument("--recover-index", action="store_true")
    a = p.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    app = ReviewApp(cfg, a.web or str(Path(__file__).parent / "distance_review_web"))
    if a.recover_index:
        app.recover()
    server = ThreadingHTTPServer((cfg["host"], cfg["port"]), Handler)
    server.app = app
    print(f"IQ-1M review listening on http://{cfg['host']}:{cfg['port']}", flush=True)
    server.serve_forever()
