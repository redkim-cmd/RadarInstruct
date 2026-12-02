"""Loopback review application with durable, versioned per-QA decisions."""

import argparse
import io
import json
import mimetypes
import re
import secrets
import sqlite3
import threading
import time
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .common import atomic_json
from .review_annotations_v2 import (
    REVIEW_CATEGORY_SQL,
    apply_review,
    mask_path,
    review_category,
    save_mask,
)
from .review_policy_v2 import gate_assessment


def read(p):
    return json.loads(Path(p).read_text())


DISTANCE_TASKS = ("distance_qa", "distance_referring", "distance_reasoning")
CONTENT_STATUS_SQL = "CASE WHEN auto_status='needs_rejudge' THEN 'needs_rejudge' ELSE COALESCE(json_extract(judge_json,'$.verdict'),'pending') END"
MEASUREMENT_STATUS_SQL = "CASE WHEN instr(COALESCE(json_extract(record,'$.quality.automatic_gate_issues'),''),'distance_at_radar_time_unvalidated')>0 THEN 'pending' ELSE COALESCE(json_extract(record,'$.quality.measurement_checks'),'not_applicable') END"


def audit_state(record, judge, auto_status, cfg=None):
    # Display the two checks independently without changing stored decisions.
    quality = record.get("quality", {})
    blockers = quality.get("automatic_gate_issues", [])
    return {
        "content_status": "needs_rejudge"
        if auto_status == "needs_rejudge"
        else (judge or {}).get("verdict", "pending"),
        "measurement_status": "pending"
        if "distance_at_radar_time_unvalidated" in blockers
        else quality.get("measurement_checks", "not_applicable"),
        **gate_assessment(cfg or {}, record, judge),
    }


class App:
    def __init__(self, cfg, web):
        self.cfg = cfg
        self.out = Path(cfg["output"])
        self.web = Path(web)
        self.lock = threading.RLock()
        self.csrf = secrets.token_urlsafe(32)
        revision = self.out / "reports/segmentation_policy_revision.json"
        self.replacements = (
            {
                r["source_sample_id"]: r["sample_id"]
                for r in read(revision).get("between_revisions", [])
                if r.get("sample_id")
            }
            if revision.exists()
            else {}
        )
        if Path(cfg["index_path"]).exists():
            with self.db() as db:
                if db.execute(
                    "SELECT count(*) FROM sqlite_master WHERE type='table' AND name='samples'"
                ).fetchone()[0]:
                    latest = {}
                    for directory in ["current", "events"]:
                        for path in (self.out / "review" / directory).glob("*.json"):
                            review = read(path)
                            sid = review["sample_id"]
                            if (
                                sid not in latest
                                or review["revision"] > latest[sid]["revision"]
                            ):
                                latest[sid] = review
                    for review in latest.values():
                        row = db.execute(
                            "SELECT record,revision,auto_status FROM samples WHERE sample_id=?",
                            (review["sample_id"],),
                        ).fetchone()
                        if (
                            row
                            and review["source_sample_sha256"]
                            == json.loads(row["record"])["sample_sha256"]
                            and review["revision"] > row["revision"]
                        ):
                            atomic_json(
                                self.out
                                / "review/current"
                                / f"{review['sample_id']}.json",
                                review,
                            )
                            db.execute(
                                "UPDATE samples SET review_status=?,review_json=?,revision=?,auto_status=? WHERE sample_id=?",
                                (
                                    review["decision"],
                                    json.dumps(review, ensure_ascii=False),
                                    review["revision"],
                                    "needs_rejudge"
                                    if review.get("changes")
                                    else row["auto_status"],
                                    review["sample_id"],
                                ),
                            )

    def db(self):
        if not Path(self.cfg["index_path"]).exists():
            raise FileNotFoundError("QA生成尚未完成")
        db = sqlite3.connect(self.cfg["index_path"], timeout=60)
        db.row_factory = sqlite3.Row
        return db

    def stats(self):
        status = {
            "quota": self.cfg["quota"],
            "model": self.cfg["judge_model"],
            "csrf": self.csrf,
            "total": 0,
            "review_categories": dict.fromkeys(["passed", "pending", "rejected"], 0),
            "auto": {},
            "human": {},
            "splits": {},
            "templates": {},
            "pipeline": {},
            "workers": [],
            "formal_release_ready": False,
        }
        try:
            with self.db() as db:
                status["total"] = db.execute("SELECT count(*) FROM samples").fetchone()[
                    0
                ]
                for key, field in [
                    ("auto", "auto_status"),
                    ("human", "review_status"),
                    ("splits", "split"),
                    ("templates", "subtask"),
                ]:
                    status[key] = {
                        r[0]: r[1]
                        for r in db.execute(
                            "SELECT "
                            + field
                            + ",count(*) FROM samples GROUP BY "
                            + field
                        )
                    }
                status["review_categories"].update(
                    {
                        r[0]: r[1]
                        for r in db.execute(
                            "SELECT ("
                            + REVIEW_CATEGORY_SQL
                            + ") AS category,count(*) FROM samples GROUP BY category"
                        )
                    }
                )
                distance = db.execute(
                    "SELECT count(*),sum(("
                    + CONTENT_STATUS_SQL
                    + ")='accept'),sum(("
                    + MEASUREMENT_STATUS_SQL
                    + ")='pending'),sum(auto_status='passed') FROM samples WHERE subtask IN (?,?,?)",
                    DISTANCE_TASKS,
                ).fetchone()
                status["distance_review"] = {
                    "total": distance[0],
                    "content_accepted": distance[1] or 0,
                    "measurement_pending": distance[2] or 0,
                    "auto_passed": distance[3] or 0,
                    "time_check_blocks_auto_review": self.cfg.get(
                        "quality_policy", {}
                    ).get("distance_time_check_blocks_auto_review", True),
                }
        except (FileNotFoundError, sqlite3.OperationalError):
            pass
        for name in [
            "pipeline_status",
            "generate_progress",
            "generation",
            "evidence_progress",
            "validation",
            "semantic_v3_pipeline_status",
            "semantic_v3_prepare",
            "multi_target_diversity_status",
        ]:
            p = self.out / "reports" / f"{name}.json"
            if p.exists():
                status["pipeline"][name] = read(p)
        process = self.out / "reports/pipeline_process.json"
        started = read(process).get("started", 0) if process.exists() else 0
        status["workers"] = [
            w
            for p in sorted((self.out / "judge").glob("worker_*.json"))
            if (w := read(p)).get("updated", 0) >= started
        ]
        prep = [read(p) for p in sorted((self.out / "reports").glob("prepare_*.json"))]
        status["prepare"] = {
            "done": sum(p["completed"] for p in prep),
            "total": sum(p["total"] for p in prep),
            "workers": len(prep),
        }
        return status

    def listing(self, q):
        where = []
        args = []
        category = q.get("review_category", [""])[0]
        if category:
            if category not in ["passed", "pending", "rejected"]:
                raise ValueError("无效审核分类")
            where.append("(" + REVIEW_CATEGORY_SQL + ")=?")
            args.append(category)
        for key in [
            "split",
            "subtask",
            "template_id",
            "scene",
            "auto_status",
            "review_status",
            "judge_status",
        ]:
            v = q.get(key, [""])[0]
            if v == "not_passed" and key == "auto_status":
                where.append("auto_status IN ('failed','needs_review','needs_rejudge')")
            elif v:
                where.append(key + "=?")
                args.append(v)
        for key, expression in [
            ("content_status", CONTENT_STATUS_SQL),
            ("measurement_status", MEASUREMENT_STATUS_SQL),
        ]:
            v = q.get(key, [""])[0]
            if v:
                where.append("(" + expression + ")=?")
                args.append(v)
        s = q.get("search", [""])[0].strip()
        if s:
            where.append("(sample_id LIKE ? OR frame_uid LIKE ? OR sequence LIKE ?)")
            args.extend(["%" + s + "%"] * 3)
        condition = " WHERE " + " AND ".join(where) if where else ""
        limit = min(100, max(1, int(q.get("limit", ["30"])[0])))
        offset = max(0, int(q.get("offset", ["0"])[0]))
        after = q.get("after_sample_id", [""])[0]
        if after and not re.fullmatch("[0-9a-f]{24}", after):
            raise ValueError("非法样本游标")
        next_sid = None
        try:
            with self.db() as db:
                db.execute("BEGIN")
                total = db.execute(
                    "SELECT count(*) FROM samples" + condition, args
                ).fetchone()[0]
                if after:
                    extra = " AND " if where else " WHERE "
                    following = db.execute(
                        "SELECT sample_id FROM samples"
                        + condition
                        + extra
                        + "sample_id>? ORDER BY sample_id LIMIT 1",
                        args + [after],
                    ).fetchone()
                    if following:
                        next_sid = following["sample_id"]
                        position = db.execute(
                            "SELECT count(*) FROM samples"
                            + condition
                            + extra
                            + "sample_id<?",
                            args + [next_sid],
                        ).fetchone()[0]
                        offset = position // limit * limit
                    else:
                        offset = min(offset, max(0, (total - 1) // limit * limit))
                values = []
                for r in db.execute(
                    "SELECT sample_id,frame_uid,split,subtask,template_id,sequence,scene,record,judge_json,judge_status,auto_status,review_status,review_json,revision FROM samples"
                    + condition
                    + " ORDER BY sample_id LIMIT ? OFFSET ?",
                    args + [limit, offset],
                ):
                    d = dict(r)
                    record = json.loads(d.pop("record"))
                    judge = d.pop("judge_json")
                    review = d.pop("review_json")
                    changes = json.loads(review).get("changes", {}) if review else {}
                    d.update(
                        question=changes.get("question", record["question"]),
                        answer=changes.get("answer", record["answer"]),
                        review_category=review_category(
                            d["auto_status"], d["review_status"], d["revision"]
                        ),
                        audit_state=audit_state(
                            record,
                            json.loads(judge) if judge else None,
                            d["auto_status"],
                            self.cfg,
                        ),
                    )
                    values.append(d)
            return {
                "total": total,
                "offset": offset,
                "samples": values,
                "next_sample_id": next_sid,
            }
        except (FileNotFoundError, sqlite3.OperationalError):
            if after:
                raise
            return {"total": 0, "offset": offset, "samples": [], "next_sample_id": None}

    def sample(self, sid):
        if not re.fullmatch("[0-9a-f]{24}", sid):
            raise ValueError("非法样本ID")
        old_sid = sid
        sid = self.replacements.get(sid, sid)
        with self.db() as db:
            row = db.execute(
                "SELECT * FROM samples WHERE sample_id=?", (sid,)
            ).fetchone()
        if not row:
            raise FileNotFoundError("样本不存在或已按当前题型规则移除")
        r = json.loads(row["record"])
        uid = r["frame_uid"]
        facts = read(self.out / "frames" / uid[:2] / uid / "facts.json")
        r.update(
            judge=json.loads(row["judge_json"]) if row["judge_json"] else None,
            auto_status=row["auto_status"],
            human_review=json.loads(row["review_json"]) if row["review_json"] else None,
            review_status=row["review_status"],
            revision=row["revision"],
            instances=facts["instances"],
            inventory_complete=facts["instance_inventory_complete"],
            radar_max_range_m=facts["radar_max_range_m"],
            source_facts_ref=str(self.out / "frames" / uid[:2] / uid / "facts.json"),
            rgb_url=f"/api/image/{sid}/rgb",
            mask_url=f"/api/image/{sid}/mask"
            if r.get("mask_ref") or r["target_ids"]
            else None,
            evidence_url=f"/api/image/{sid}/evidence"
            if (self.out / "judge/images" / uid[:2] / (uid + ".jpg")).exists()
            else None,
        )
        r["audit_state"] = audit_state(r, r["judge"], r["auto_status"], self.cfg)
        changes = (r["human_review"] or {}).get("changes", {})
        edited_mask = changes.get("mask")
        r["initial_mask_url"] = (
            f"/api/image/{sid}/initial_mask"
            if r.get("mask_ref") or r["target_ids"]
            else None
        )
        r["mask_url"] = (
            f"/api/image/{sid}/mask?revision={r['revision']}"
            if r["initial_mask_url"] or edited_mask
            else None
        )
        r["edited_mask"] = edited_mask
        r["mask_edit_scope"] = "answer" if r.get("mask_ref") else "target_support"
        r["annotation_modified"] = bool(changes)
        r["review_category"] = review_category(
            r["auto_status"], r["review_status"], r["revision"]
        )
        if (r["judge"] or {}).get("evidence_ref"):
            evidence = (self.out / r["judge"]["evidence_ref"]).resolve()
            if not evidence.is_relative_to(self.out.resolve()):
                raise ValueError("审核证据路径无效")
            r["evidence_url"] = (
                f"/api/image/{sid}/evidence" if evidence.exists() else None
            )
        _, original = self.original_mask(r["sequence"], r["camera_index"])
        r["original_mask"] = {**original, "url": f"/api/image/{sid}/original_mask"}
        if old_sid != sid:
            r["replaced_sample_id"] = old_sid
        if r["task"] == "semantic_segmentation":
            _, _, statistics = self.semantic_data(sid, r["revision"])
            r.update(
                semantic_statistics=statistics,
                classes_url=f"/api/image/{sid}/classes?revision={r['revision']}",
            )
        if r["judge"] and r["judge"].get("protocol_version", "").startswith(
            "semantic-v3"
        ):
            r["evidence_views"] = [
                {
                    "kind": v["kind"],
                    "url": f"/api/image/{sid}/semantic_"
                    + {
                        "rgb": "rgb",
                        "binary_mask": "binary",
                        "class_components": "components",
                    }[v["kind"]],
                }
                for v in r["judge"]["evidence_views"]
            ]
        return r

    @lru_cache(maxsize=64)
    def semantic_data(self, sid, revision):
        from .semantic_evidence_v3 import inputs

        with self.db() as db:
            row = db.execute(
                "SELECT record,review_json FROM samples WHERE sample_id=?", (sid,)
            ).fetchone()
        effective = apply_review(
            json.loads(row["record"]),
            json.loads(row["review_json"]) if row["review_json"] else None,
        )
        _, mask, semantic, statistics = inputs(self.cfg, effective)
        return mask, semantic, statistics

    @lru_cache(maxsize=64)
    def original_mask(self, sequence, camera_index):
        """Read the unfiltered IQ-1M class IDs, independently of any RQA mask."""
        import hashlib

        import numpy as np
        from PIL import Image

        from .common import SequenceReader
        from .semantic_evidence_v3 import PALETTE

        if not isinstance(camera_index, int) or camera_index < 0:
            raise ValueError("原始 mask 相机帧索引无效")
        reader = SequenceReader(self.cfg["root"], sequence)
        try:
            semantic = reader.semantic(camera_index).copy()
        finally:
            reader.close()
        if semantic.shape != (160, 160) or semantic.max() > 7:
            raise ValueError("原始 mask 类别或分辨率无效")
        counts = np.bincount(semantic.ravel(), minlength=8)
        # Palette PNG keeps the original 0..7 pixel IDs when downloaded.
        im = Image.frombytes("P", (160, 160), semantic.tobytes())
        im.putpalette([v for c in range(8) for v in PALETTE[c]] + [0] * (768 - 24))
        buffer = io.BytesIO()
        im.save(buffer, format="PNG", bits=8)
        metadata = {
            "width": 160,
            "height": 160,
            "camera_index": camera_index,
            "sequence": sequence,
            "source": str(Path(self.cfg["root"]) / sequence / "_camera/segment"),
            "source_index": str(
                Path(self.cfg["root"]) / sequence / "_camera/segment_i"
            ),
            "pixel_sha256": hashlib.sha256(semantic.tobytes()).hexdigest(),
            "label_type": "original_semantic_class_ids",
            "question_filtered": False,
            "classes": [
                {
                    "id": c,
                    "name": "独立物体" if c == 3 else self.cfg["class_names"][c],
                    "label": self.cfg["classes"][c],
                    "rgb": list(PALETTE[c]),
                    "pixels": int(counts[c]),
                    "fraction": float(counts[c] / semantic.size),
                }
                for c in range(8)
            ],
        }
        return buffer.getvalue(), metadata

    def image(self, sid, kind):
        r = self.sample(sid)
        uid = r["frame_uid"]
        facts = read(r["source_facts_ref"])
        if kind == "rgb":
            p = Path(facts["source_rgb"])
        elif kind == "original_mask":
            return self.original_mask(r["sequence"], r["camera_index"])[0], "image/png"
        elif kind == "mask" and r["edited_mask"]:
            p = mask_path(self.out, r["edited_mask"])
        elif kind in ["mask", "initial_mask"] and r.get("mask_ref"):
            p = self.out / r["mask_ref"]
        elif kind in ["mask", "initial_mask"] and r["target_ids"]:
            # QA answers have no segmentation output, but reviewers still need
            # the exact instance support used to select a numerical target.
            import numpy as np
            from PIL import Image

            with np.load(self.out / "frames" / uid[:2] / uid / "masks.npz") as masks:
                mask = np.logical_or.reduce(
                    [masks[i].astype(bool) for i in r["target_ids"]]
                )
            buffer = io.BytesIO()
            Image.fromarray(mask.astype("uint8") * 255).save(buffer, format="PNG")
            return buffer.getvalue(), "image/png"
        elif kind == "evidence":
            p = (
                self.out / r["judge"]["evidence_ref"]
                if (r["judge"] or {}).get("evidence_ref")
                else self.out / "judge/images" / uid[:2] / (uid + ".jpg")
            )
        elif kind == "classes" and r["task"] == "semantic_segmentation":
            from .semantic_evidence_v3 import components

            _, semantic, _ = self.semantic_data(r["sample_id"], r["revision"])
            buffer = io.BytesIO()
            components(semantic, r["predicate"]["class_ids"], size=(160, 160)).save(
                buffer, format="PNG"
            )
            return buffer.getvalue(), "image/png"
        elif (
            kind in ["semantic_rgb", "semantic_binary", "semantic_components"]
            and r["judge"]
            and r["judge"].get("protocol_version", "").startswith("semantic-v3")
        ):
            name = {
                "semantic_rgb": "rgb",
                "semantic_binary": "binary_mask",
                "semantic_components": "class_components",
            }[kind]
            p = self.out / next(
                v["image_ref"]
                for v in r["judge"]["evidence_views"]
                if v["kind"] == name
            )
        else:
            raise FileNotFoundError("图片不存在")
        return p.read_bytes(), mimetypes.guess_type(p.name)[
            0
        ] or "application/octet-stream"

    @lru_cache(maxsize=2)
    def lidar(self, sid):
        import numpy as np

        from .distance_review_common import cloud

        r = self.sample(sid)
        xyz, rng, *_ = cloud(self.cfg["root"], r["sequence"], r["lidar_index"])
        ranges = np.linalg.norm(xyz - np.array([0.06, 0, -0.132]), axis=1)
        valid = (rng.ravel() > 0) & np.isfinite(xyz).all(1)
        # Point IDs remain the original destaggered LiDAR grid IDs.
        ids = np.flatnonzero(valid)
        data = np.column_stack([ids, xyz[ids, :3], ranges[ids]]).astype("<f4")
        return data.tobytes()

    def save(self, sid, payload):
        if payload.get("csrf") != self.csrf:
            raise PermissionError("审核会话已变化，请刷新网页")
        who = str(payload.get("reviewer", "")).strip()
        if not who or len(who) > 100:
            raise ValueError("请填写审核人，最长100字符")
        decision = payload.get("decision")
        if decision not in ["accepted", "rejected", "modified", "pending"]:
            raise ValueError("无效审核动作")
        if type(payload.get("revision")) is not int:
            raise ValueError("缺少审核版本")
        note = str(payload.get("note", ""))[:4000]
        with self.lock, self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT record,revision,auto_status,review_json FROM samples WHERE sample_id=?",
                (sid,),
            ).fetchone()
            if not row:
                raise FileNotFoundError("样本不存在")
            if row["revision"] != payload["revision"]:
                raise RuntimeError("版本冲突，请重新载入后审核")
            original = json.loads(row["record"])
            previous = json.loads(row["review_json"]) if row["review_json"] else {}
            changes = dict(previous.get("changes", {}))
            revision = row["revision"] + 1
            path = self.out / "review/events" / f"{sid}_{revision:06d}.json"
            if path.exists():
                raise RuntimeError("审核事件已存在，请恢复索引后重试")
            if decision == "modified" or any(
                k in payload for k in ["question", "answer", "mask"]
            ):
                for k in ["question", "answer"]:
                    v = payload.get(k, changes.get(k, original[k]))
                    if not isinstance(v, str) or not v.strip() or len(v) > 2000:
                        raise ValueError("问题和答案不能为空且不得超过2000字符")
                    if v.strip() == original[k]:
                        changes.pop(k, None)
                    else:
                        changes[k] = v.strip()
                text = {k: changes.get(k, original[k]) for k in ["question", "answer"]}
                if original["task"] != "radar_qa" and any(
                    "其他物体" in text[k] for k in ["question", "answer"]
                ):
                    raise ValueError("当前数据集不设置“其他物体”分割题")
                expected = 1 if original["mask_ref"] else 0
                if text["answer"].count("[SEG]") != expected:
                    raise ValueError("分割答案必须有一个[SEG]，QA答案不能有[SEG]")
                if "mask" in payload:
                    if not original["mask_ref"] and not original["target_ids"]:
                        raise ValueError("该样本没有可编辑的目标 mask")
                    changes["mask"] = save_mask(
                        self.out,
                        sid,
                        revision,
                        payload["mask"],
                        "answer" if original["mask_ref"] else "target_support",
                    )
            blockers = original["quality"]["automatic_gate_issues"][:]
            if changes.get("mask") and (
                original["subtask"].startswith("distance")
                or original.get("numeric_facts", {}).get("requires_lidar", False)
            ):
                blockers.append("mask_distance_association_unvalidated")
            record = {
                "sample_id": sid,
                "dataset_version": self.cfg["version"],
                "source_sample_sha256": original["sample_sha256"],
                "decision": decision,
                "reviewer": who,
                "note": note,
                "revision": revision,
                "reviewed_at": time.time(),
                "changes": changes,
                "formal_release_ready": False,
                "measurement_blockers": blockers,
            }
            atomic_json(path, record)
            atomic_json(self.out / "review/current" / f"{sid}.json", record)
            db.execute(
                "UPDATE samples SET review_status=?,review_json=?,revision=?,auto_status=? WHERE sample_id=?",
                (
                    decision,
                    json.dumps(record, ensure_ascii=False),
                    record["revision"],
                    "needs_rejudge" if changes else row["auto_status"],
                    sid,
                ),
            )
        return {
            **record,
            "review_category": review_category(
                "needs_rejudge" if changes else row["auto_status"], decision, revision
            ),
        }

    def export(self):
        with self.db() as db:
            return "".join(
                r[0] + "\n"
                for r in db.execute(
                    "SELECT review_json FROM samples WHERE review_json IS NOT NULL ORDER BY sample_id"
                )
            ).encode()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def respond(self, data, status=200, mime="application/json; charset=utf-8"):
        if not isinstance(data, bytes):
            data = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Cache-Control",
            "no-store" if mime.startswith("application/json") else "private,max-age=60",
        )
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = urlparse(self.path)
        app = self.server.app
        try:
            if path.path == "/api/stats":
                return self.respond(app.stats())
            if path.path == "/api/samples":
                return self.respond(app.listing(parse_qs(path.query)))
            if path.path == "/api/export":
                return self.respond(
                    app.export(), mime="application/x-ndjson; charset=utf-8"
                )
            m = re.fullmatch(r"/api/sample/([0-9a-f]{24})", path.path)
            if m:
                return self.respond(app.sample(m[1]))
            m = re.fullmatch(
                r"/api/image/([0-9a-f]{24})/(rgb|mask|initial_mask|original_mask|evidence|classes|semantic_rgb|semantic_binary|semantic_components)",
                path.path,
            )
            if m:
                data, mime = app.image(*m.groups())
                return self.respond(data, mime=mime)
            m = re.fullmatch(r"/api/lidar/([0-9a-f]{24})", path.path)
            if m:
                return self.respond(app.lidar(m[1]), mime="application/octet-stream")
            name = {
                "/": "index.html",
                "/index.html": "index.html",
                "/app.js": "app.js",
                "/mask_editor.js": "mask_editor.js",
                "/style.css": "style.css",
            }.get(path.path)
            if name:
                return self.respond(
                    (app.web / name).read_bytes(),
                    mime=mimetypes.guess_type(name)[0] or "text/plain",
                )
            raise FileNotFoundError("页面不存在")
        except FileNotFoundError as e:
            self.respond({"error": str(e)}, 404)
        except (ValueError, sqlite3.OperationalError) as e:
            self.respond({"error": str(e)}, 400)
        except BrokenPipeError:
            pass
        except Exception as e:
            self.respond({"error": type(e).__name__ + ":" + str(e)}, 500)

    def do_POST(self):
        try:
            origin = self.headers.get("Origin")
            if origin and urlparse(origin).netloc != self.headers.get("Host"):
                raise PermissionError("跨来源请求被拒绝")
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length < 65536:
                raise ValueError("请求大小不合法")
            m = re.fullmatch(r"/api/review/([0-9a-f]{24})", urlparse(self.path).path)
            if not m:
                raise FileNotFoundError("接口不存在")
            data = json.loads(self.rfile.read(length))
            return self.respond(self.server.app.save(m[1], data))
        except PermissionError as e:
            self.respond({"error": str(e)}, 403)
        except RuntimeError as e:
            self.respond({"error": str(e)}, 409)
        except FileNotFoundError as e:
            self.respond({"error": str(e)}, 404)
        except (ValueError, TypeError, json.JSONDecodeError) as e:
            self.respond({"error": str(e)}, 400)
        except Exception as e:
            self.respond({"error": type(e).__name__ + ":" + str(e)}, 500)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--web", default=Path(__file__).with_name("rqa_review_web_v2"))
    a = p.parse_args()
    cfg = read(a.config)
    server = ThreadingHTTPServer(("127.0.0.1", cfg["port"]), Handler)
    server.app = App(cfg, a.web)
    print(f"REVIEW http://127.0.0.1:{cfg['port']}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
