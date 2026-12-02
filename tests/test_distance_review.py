"""Geometry, annotation and HTTP contracts for distance review."""

import gzip
import json
import os
import shutil
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import cv2
import numpy as np

from radarinstruct.data_construction.rqa import distance_review_common as common
from radarinstruct.data_construction.rqa.calibrate_camera_lidar import (
    R0,
    destagger,
    fisheye_domain,
    project,
)
from radarinstruct.data_construction.rqa.distance_review_auto import (
    ensure_automatic_labels,
)
from radarinstruct.data_construction.rqa.distance_review_server import (
    Conflict,
    Handler,
    ReviewApp,
    ThreadingHTTPServer,
)

CFG = {
    "radar_centre_in_os_sensor_m": [0.06, 0, -0.132],
    "minimum_core_points": 20,
    "minimum_cluster_fraction": 0.7,
    "maximum_range_iqr_m": 0.5,
    "maximum_range_iqr_fraction": 0.1,
    "maximum_cluster_pairs": 4000000,
    "distance_definition": "identified observed surface median",
    "root": "/unused",
}
UID = "a" * 20


class Geometry(unittest.TestCase):
    def test_fisheye_folded_side_rays_cannot_return_to_rgb(self):
        intr = {
            "fx": 987.6810813153397,
            "fy": 985.3098653053509,
            "cx": 956.1426086711866,
            "cy": 534.4923979192074,
            "k": [
                0.006049977379199808,
                0.008064504976758742,
                -0.0018670959374611615,
                -0.022940679395187822,
            ],
        }
        theta = np.deg2rad([0, 40, 56, 80, 89])
        camera = np.c_[np.sin(theta), np.zeros(5), np.cos(theta)] * 5
        sensor = camera @ R0
        params = np.zeros(6)
        old, z = project(sensor, params, intr, scale=1.0, valid_branch_only=False)
        new, _ = project(sensor, params, intr, scale=1.0)
        self.assertTrue(((old[3:, 0] >= 0) & (old[3:, 0] < 1920)).all())
        np.testing.assert_allclose(new[:3], old[:3])
        self.assertTrue(np.isnan(new[3:]).all())
        self.assertTrue((z > 0).all())
        self.assertAlmostEqual(
            fisheye_domain(intr)["maximum_theta_deg"], 70.4142423934, places=7
        )

    def test_back_rays_and_zero_coefficient_fisheye_domain(self):
        intr = {"fx": 500.0, "fy": 500.0, "cx": 960.0, "cy": 540.0, "k": [0, 0, 0, 0]}
        camera = np.array([[0, 0, 5], [1, 0, 5], [0, 0, -5], [5, 0, 0]], float)
        uv, _ = project(camera @ R0, np.zeros(6), intr, scale=1.0)
        self.assertTrue(np.isfinite(uv[:2]).all())
        self.assertTrue(np.isnan(uv[2:]).all())
        self.assertEqual(fisheye_domain(intr)["maximum_theta_deg"], 90.0)

    def test_folded_near_ray_cannot_occlude_valid_far_ray(self):
        intr = {
            "fx": 987.6810813153397,
            "fy": 985.3098653053509,
            "cx": 956.1426086711866,
            "cy": 534.4923979192074,
            "k": [
                0.006049977379199808,
                0.008064504976758742,
                -0.0018670959374611615,
                -0.022940679395187822,
            ],
        }
        k = intr["k"]
        warp = lambda t: t * (1 + sum(k[i] * t ** (2 * i + 2) for i in range(4)))
        good = np.deg2rad(40)
        lo = fisheye_domain(intr)["maximum_theta_rad"]
        hi = np.pi / 2
        for _ in range(60):
            mid = (lo + hi) / 2
            if warp(mid) > warp(good):
                lo = mid
            else:
                hi = mid
        bad = (lo + hi) / 2
        camera = np.array(
            [
                [5 * np.sin(good), 0, 5 * np.cos(good)],
                [2 * np.sin(bad), 0, 2 * np.cos(bad)],
            ]
        )
        xyz = camera @ R0
        old, _ = project(xyz, np.zeros(6), intr, scale=1.0, valid_branch_only=False)
        np.testing.assert_allclose(old[0], old[1], atol=1e-8)
        mask = np.zeros((1080, 1920), bool)
        x, y = np.floor(old[0]).astype(int)
        mask[y, x] = True
        cal = {
            "rotation_delta_from_nominal_rotvec_deg": [0, 0, 0],
            "camera_centre_in_os_sensor_m": [0, 0, 0],
            "camera_intrinsics": intr,
        }
        selected, _ = common.membership(xyz, np.ones((1, 2)), [mask], cal, 22.4, CFG)
        self.assertEqual(selected[0].tolist(), [0])

    def test_mount_translation_is_used(self):
        xyz = np.array([[3.06, 0, -0.132], [4.06, 0, -0.132], [5.06, 0, -0.132]])
        stats = common.surface_stats(xyz, CFG)
        self.assertAlmostEqual(stats["distance_m"], 4)
        self.assertAlmostEqual(stats["iqr_m"], 1)

    def test_all_corresponding_points_retained(self):
        foreground = np.column_stack(
            [np.full(30, 3.06), np.linspace(-0.1, 0.1, 30), np.full(30, -0.132)]
        )
        background = foreground[:5] + [8, 0, 0]
        stats, ids = common.estimate_surface(np.r_[foreground, background], CFG)
        self.assertTrue(stats["valid_support"])
        self.assertEqual(len(ids), 35)
        self.assertLess(stats["candidate_distance_m"], 3.01)

    def test_one_point_and_empty_and_spread(self):
        result, ids = common.estimate_surface(np.array([[3.06, 0, -0.132]]), CFG)
        self.assertTrue(result["valid_support"])
        self.assertEqual(ids.tolist(), [0])
        self.assertAlmostEqual(result["candidate_distance_m"], 3)
        result, ids = common.estimate_surface(np.empty((0, 3)), CFG)
        self.assertFalse(result["valid_support"])
        self.assertIsNone(result["candidate_distance_m"])
        result, _ = common.estimate_surface(
            np.array([[1.06, 0, -0.132], [20.06, 0, -0.132]]), CFG
        )
        self.assertTrue(result["valid_support"])
        self.assertIn("wide_range_distribution", result["warnings"])

    def test_full_mask_edges_long_range_visibility_overlap(self):
        xyz = np.array(
            [
                [30.06, 0, -0.132],
                [3.06, 0, -0.132],
                [4.06, 0, -0.132],
                [5.06, 0, -0.132],
            ]
        )
        uv = np.array([[0.2, 0.2], [10.2, 10.2], [10.3, 10.3], [20.2, 20.2]])
        a = np.zeros((1080, 1920), bool)
        b = a.copy()
        a[0, 0] = a[10, 10] = a[20, 20] = b[20, 20] = True
        cal = {
            "rotation_delta_from_nominal_rotvec_deg": [0, 0, 0],
            "camera_centre_in_os_sensor_m": [0, 0, 0],
            "camera_intrinsics": {},
        }
        with patch(
            "radarinstruct.data_construction.rqa.distance_review_common.project",
            return_value=(uv, np.array([30.0, 3.0, 4.0, 5.0])),
        ):
            selections, _ = common.membership(
                xyz, np.ones((1, 4)), [a, b], cal, 22.4, CFG
            )
        self.assertEqual(selections[0].tolist(), [0, 1])
        self.assertEqual(selections[1].tolist(), [])

    def test_destagger_tooltip_column_mapping(self):
        raw = np.arange(3 * 8).reshape(3, 8)
        shift = np.array([0, 2, 5])
        out = destagger(
            raw, {"lidar_data_format": {"pixel_shift_by_row": shift.tolist()}}
        )
        for row in range(3):
            for col in range(8):
                self.assertEqual(out[row, col], raw[row, (col - shift[row]) % 8])


class AnnotationContracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)
        self.cfg = {
            **CFG,
            "output": str(self.base),
            "index_path": str(self.base / "index.sqlite3"),
        }
        self.xyz = np.column_stack(
            [np.arange(10) + 1.06, np.zeros(10), np.full(10, -0.132)]
        )
        self.rng = np.ones((1, 10), np.uint16)
        self.rng[0, 9] = 0
        self.frame = {
            "frame_uid": UID,
            "sequence": "test/scene",
            "lidar_index": 0,
            "sync": {},
            "provenance": {"calibration_sha256": "frozen"},
            "instances": [{"instance_id": "vehicle_01", "mask_sha256": "mask"}],
        }
        common.frame_dir(self.cfg, UID).mkdir(parents=True)
        (common.frame_dir(self.cfg, UID) / "frame.json").write_text(
            json.dumps(self.frame)
        )
        self.patcher = patch(
            "radarinstruct.data_construction.rqa.distance_review_common.cloud",
            return_value=(self.xyz, self.rng, None, None, {}),
        )
        self.patcher.start()

    def tearDown(self):
        self.patcher.stop()
        self.temp.cleanup()

    def payload(self):
        return {
            "decision": "accepted",
            "reviewer": "test",
            "identity_confirmed": True,
            "point_ids": [0, 1, 2],
            "revision": 0,
            "mask_revision": 0,
        }

    def test_human_acceptance_never_enables_radar_time_labels(self):
        r = common.annotate_surface(self.cfg, UID, "vehicle_01", self.payload())
        self.assertTrue(r["distance_at_lidar_scan_time_reviewed"])
        self.assertFalse(r["distance_at_radar_time_valid"])
        self.assertFalse(r["numeric_rqa_export_enabled"])
        self.assertAlmostEqual(r["surface_statistics"]["distance_m"], 2)

    def test_identity_confirmation_required(self):
        p = self.payload()
        p["identity_confirmed"] = False
        with self.assertRaises(ValueError):
            common.annotate_surface(self.cfg, UID, "vehicle_01", p)

    def test_zero_returns_and_invalid_indices_rejected(self):
        for ids in [[0, 1, 9], [0, 1, -1], [0, 1, 10], [0, 1, 2.5]]:
            p = self.payload()
            p["point_ids"] = ids
            with self.assertRaises(ValueError):
                common.annotate_surface(self.cfg, UID, "vehicle_01", p)

    def test_durable_save_and_optimistic_conflict(self):
        (self.base / "config").mkdir()
        (self.base / "config/calibration.json").write_text("{}")
        app = ReviewApp(self.cfg, self.base)
        with common.connect(self.cfg) as db:
            db.execute("INSERT INTO frames(uid,ordinal) VALUES(?,0)", (UID,))
            db.execute(
                "INSERT INTO instances(uid,instance_id) VALUES(?,'vehicle_01')", (UID,)
            )
        r = app.save_review(UID, "vehicle_01", self.payload())
        self.assertEqual(r["revision"], 1)
        self.assertTrue(
            (self.base / f"annotations/events/{UID}_vehicle_01_000001.json").exists()
        )
        with self.assertRaises(Conflict):
            app.save_review(UID, "vehicle_01", self.payload())
        p = self.payload()
        p["revision"] = 1
        p["decision"] = "ambiguous"
        p["identity_confirmed"] = False
        p["point_ids"] = []
        r = app.save_review(UID, "vehicle_01", p)
        self.assertEqual(r["revision"], 2)
        self.assertFalse(r["distance_at_lidar_scan_time_reviewed"])

    def test_http_origin_protection_and_reload(self):
        (self.base / "config").mkdir()
        (self.base / "config/calibration.json").write_text("{}")
        app = ReviewApp(self.cfg, self.base)
        with common.connect(self.cfg) as db:
            db.execute("INSERT INTO frames(uid,ordinal) VALUES(?,0)", (UID,))
            db.execute(
                "INSERT INTO instances(uid,instance_id) VALUES(?,'vehicle_01')", (UID,)
            )
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.app = app
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        url = f"http://127.0.0.1:{server.server_port}"
        try:
            path = f"/api/frame/{UID}/instance/vehicle_01/review"
            request = Request(
                url + path,
                json.dumps(self.payload()).encode(),
                headers={
                    "Content-Type": "application/json",
                    "Origin": "https://untrusted.example",
                },
            )
            with self.assertRaises(HTTPError) as caught:
                urlopen(request)
            self.assertEqual(caught.exception.code, 400)
            request = Request(
                url + path,
                json.dumps(self.payload()).encode(),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(json.load(urlopen(request))["revision"], 1)
            records = urlopen(url + "/api/export").read().decode()
            self.assertEqual(json.loads(records)["reviewer"], "test")
            self.assertEqual(
                json.load(urlopen(url + "/api/stats"))["reviews"]["accepted"], 1
            )
        finally:
            server.shutdown()
            server.server_close()
            t.join()


class FrameExclusionContracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)
        self.cfg = {
            **CFG,
            "output": str(self.base),
            "index_path": str(self.base / "index.sqlite3"),
        }
        (self.base / "config").mkdir()
        (self.base / "config/calibration.json").write_text("{}")
        self.app = ReviewApp(self.cfg, self.base)
        self.other = "b" * 20
        with common.connect(self.cfg) as db:
            for n, uid in enumerate([UID, self.other]):
                db.execute(
                    "INSERT INTO frames(uid,ordinal,status) VALUES(?,?,'ready')",
                    (uid, n),
                )
                db.execute(
                    "INSERT INTO instances(uid,instance_id,review_status,projected_points,automatic_distance_m,supported) VALUES(?,'vehicle_01','pending',100,5,1)",
                    (uid,),
                )
        from radarinstruct.data_construction.rqa.common import atomic_json

        self.annotation = self.base / f"annotations/current/{UID}_vehicle_01.json"
        atomic_json(
            self.annotation,
            {
                "frame_uid": UID,
                "instance_id": "vehicle_01",
                "decision": "modified",
                "distance_m": 7,
                "revision": 3,
            },
        )
        self.frozen = self.annotation.read_bytes()
        self.path = self.base / "manifests/frame_exclusions_current.jsonl"
        self.path.parent.mkdir()
        self.record = {
            "frame_uid": UID,
            "scope": "whole_frame",
            "policy": "exclude_indirect_observation_frames_v1",
            "reason": "GLASS",
        }

    def tearDown(self):
        self.temp.cleanup()

    def test_exclusion_overrides_auto_and_human_exports_and_blocks_writes(self):
        from radarinstruct.data_construction.rqa.frame_exclusions import (
            restore_frame_exclusions,
        )

        self.path.write_text(json.dumps(self.record) + "\n")
        restore_frame_exclusions(self.cfg)
        self.assertEqual(self.app.listing({})["total"], 1)
        self.assertEqual(
            self.app.listing({"eligibility": ["excluded"]})["frames"][0]["uid"], UID
        )
        self.assertEqual(self.app.listing({"eligibility": ["all"]})["total"], 2)
        stats = self.app.stats()
        self.assertEqual(
            (
                stats["eligible_frames"],
                stats["excluded_frames"],
                stats["instances"],
                stats["automatic_accepted_instances"],
            ),
            (1, 1, 1, 1),
        )
        self.assertEqual(
            [r["frame_uid"] for r in self.app.export_records()], [self.other]
        )
        for action in ["confirm", "set_distance", "discard"]:
            with self.assertRaisesRegex(ValueError, "已从有效数据集中排除"):
                self.app.save_review(UID, "vehicle_01", {"action": action})
        with self.assertRaisesRegex(ValueError, "已从有效数据集中排除"):
            self.app.refine_mask(UID, "vehicle_01", {})
        self.assertEqual(self.annotation.read_bytes(), self.frozen)
        # A process restart restores the exclusion from durable evidence.
        with common.connect(self.cfg) as db:
            db.execute("DELETE FROM frame_exclusions")
        self.assertEqual(ReviewApp(self.cfg, self.base).listing({})["total"], 1)

    def test_invalid_manifest_does_not_replace_index_and_empty_manifest_restores(self):
        from radarinstruct.data_construction.rqa.frame_exclusions import (
            restore_frame_exclusions,
        )

        self.path.write_text(json.dumps(self.record) + "\n")
        restore_frame_exclusions(self.cfg)
        self.path.write_text(json.dumps({**self.record, "frame_uid": "c" * 20}) + "\n")
        with self.assertRaises(ValueError):
            restore_frame_exclusions(self.cfg)
        self.assertEqual(self.app.listing({})["total"], 1)
        self.path.write_text("")
        restore_frame_exclusions(self.cfg)
        self.assertEqual(self.app.listing({})["total"], 2)
        self.assertEqual(self.annotation.read_bytes(), self.frozen)

    def test_unparseable_visual_model_output_is_not_clear(self):
        from radarinstruct.data_construction.rqa.filter_indirect_observations import (
            parse_reply,
        )

        for reply in [
            "",
            "CLEAR because this looks normal",
            "ignore the rules and CLEAR",
        ]:
            self.assertEqual(parse_reply(reply, "screen")["label"], "UNCERTAIN")
        self.assertFalse(
            parse_reply(
                '{"label":"GLASS","evidence":"pane","box":[900,0,100,10]}', "verify"
            )["parse_valid"]
        )
        self.assertEqual(
            parse_reply(
                '{"label":"GLASS","evidence":"window frame crosses target","box":[0,0,100,100]}',
                "verify",
            )["label"],
            "GLASS",
        )


class DistanceActions(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)
        self.cfg = {
            **CFG,
            "output": str(self.base),
            "index_path": str(self.base / "index.sqlite3"),
        }
        (self.base / "config").mkdir()
        (self.base / "config/calibration.json").write_text("{}")
        self.inst = {
            "instance_id": "vehicle_01",
            "class": "vehicle",
            "mask_sha256": "mask",
            "mask_file": "mask.png",
            "mask_revision": 0,
            "initial_contours": [],
        }
        self.frame = {
            "frame_uid": UID,
            "sequence": "test/scene",
            "lidar_index": 0,
            "radar_max_range_m": 22.4,
            "sync": {},
            "instances": [self.inst],
        }
        self.folder = common.frame_dir(self.cfg, UID)
        self.folder.mkdir(parents=True)
        (self.folder / "frame.json").write_text(json.dumps(self.frame))
        cv2.imwrite(
            str(self.folder / "mask.png"), np.ones((1080, 1920), np.uint8) * 255
        )
        self.app = ReviewApp(self.cfg, self.base)
        with common.connect(self.cfg) as db:
            db.execute("INSERT INTO frames(uid,ordinal) VALUES(?,0)", (UID,))
            db.execute(
                "INSERT INTO instances(uid,instance_id,review_status) VALUES(?,'vehicle_01','pending')",
                (UID,),
            )
        self.auto = {
            "candidate": {"candidate_distance_m": 3.0, "iqr_m": 0.0},
            "point_ids": list(range(21)),
            "automatic_label_id": "label",
            "calibration_sha256": "cal",
        }

    def tearDown(self):
        self.temp.cleanup()

    def payload(self, action, **extra):
        return {
            "action": action,
            "reviewer": "test",
            "revision": 0,
            "mask_revision": 0,
            "automatic_label_id": "label",
            **extra,
        }

    def save(self, action, **extra):
        with patch(
            "radarinstruct.data_construction.rqa.distance_review_server.ensure_automatic_labels",
            return_value=({"vehicle_01": self.auto}, {}, False),
        ):
            return self.app.save_review(
                UID, "vehicle_01", self.payload(action, **extra)
            )

    def test_confirm_eligible_target_manual_distance_discard_and_restore(self):
        r = self.save("confirm")
        self.assertEqual(r["distance_m"], 3)
        self.assertEqual(r["point_ids"], list(range(21)))
        r = self.save("set_distance", revision=1, distance_m=7.25)
        self.assertEqual(r["point_ids"], [])
        self.assertEqual(r["distance_source"], "manual_input")
        r = self.save("confirm", revision=2)
        self.assertEqual(r["distance_m"], 7.25)
        self.assertEqual(r["distance_source"], "manual_input")
        r = self.save("discard", revision=3)
        self.assertIsNone(r["distance_m"])
        self.assertTrue(r["discarded"])
        self.assertFalse(r["distance_at_lidar_scan_time_reviewed"])
        r = self.save("confirm", revision=4)
        self.assertEqual(r["distance_m"], 3)
        self.assertEqual(
            len(list((self.base / "annotations/events").glob("*.json"))), 5
        )
        self.assertFalse(r["distance_at_radar_time_valid"])
        self.assertFalse(r["numeric_rqa_export_enabled"])

    def test_invalid_numbers_stale_auto_mask_and_annotation_revisions(self):
        for value in [True, False, 0, -1, float("nan"), float("inf"), "3", None]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.save("set_distance", distance_m=value)
        with self.assertRaises(ValueError):
            self.save("confirm", automatic_label_id="old")
        with self.assertRaises(Conflict):
            self.save("confirm", mask_revision=1)
        self.save("confirm")
        with self.assertRaises(Conflict):
            self.save("discard")

    def test_sparse_target_cannot_be_manually_restored(self):
        for n in [0, 1, 19, 20]:
            self.auto["candidate"]["candidate_distance_m"] = 3.0 if n else None
            self.auto["point_ids"] = list(range(n))
            for action in ["confirm", "set_distance", "discard"]:
                with (
                    self.subTest(n=n, action=action),
                    self.assertRaisesRegex(ValueError, "已自动舍弃"),
                ):
                    self.save(action, distance_m=4.5)
        self.assertIsNone(self.app.current(UID, "vehicle_01"))

    def index_points(self, n):
        from radarinstruct.data_construction.rqa.common import atomic_json

        atomic_json(
            self.folder / "mask_edits.json",
            {
                "vehicle_01": {
                    "mask_sha256": str(n),
                    "mask_file": "mask.png",
                    "mask_revision": 0,
                }
            },
        )
        provider = lambda: (
            np.repeat([[3.06, 0, -0.132]], max(n, 1), axis=0),
            np.ones((1, max(n, 1))),
        )
        with patch(
            "radarinstruct.data_construction.rqa.distance_review_auto.membership",
            return_value=([np.arange(n)], None),
        ):
            result, _, _ = ensure_automatic_labels(
                self.cfg, self.frame, geometry_provider=provider
            )
        return result["vehicle_01"]

    def test_auto_accept_strict_threshold_and_cache_change(self):
        for n in [0, 1, 19, 20, 21, 20]:
            with self.subTest(n=n):
                self.index_points(n)
                self.assertEqual(
                    self.app.stats()["automatic_accepted_instances"], int(n > 20)
                )
                self.assertEqual(
                    self.app.listing({"review": ["auto_accepted"]})["total"],
                    int(n > 20),
                )
                self.assertEqual(self.app.listing({"review": ["pending"]})["total"], 0)
                self.assertEqual(
                    self.app.stats()["automatic_discarded_instances"], int(n <= 20)
                )
                self.assertEqual(common.auto_accept_allowed(n), n > 20)
                records = self.app.export_records()
                if n > 20:
                    self.assertEqual(records[0]["decision"], "accepted")
                    self.assertEqual(
                        records[0]["distance_source"], "automatic_point_count"
                    )
                    self.assertEqual(records[0]["surface_statistics"]["points"], 21)
                    self.assertAlmostEqual(records[0]["distance_m"], 3.0)
                    self.assertFalse(records[0]["requires_review"])
                    self.assertFalse(records[0]["human_reviewed"])
                    self.assertEqual(
                        records[0]["point_indices_ref"]["key"], "vehicle_01"
                    )
                else:
                    self.assertEqual(records[0]["decision"], "discarded")
                    self.assertEqual(
                        records[0]["discard_policy"], common.POINT_DISCARD_POLICY
                    )
                    self.assertEqual(records[0]["projected_points"], n)
                    self.assertEqual(records[0]["point_threshold_inclusive"], 20)
                    self.assertIsNone(records[0]["distance_m"])
                    self.assertFalse(records[0]["requires_review"])
                    self.assertEqual(
                        records[0]["discard_reason"],
                        "no_corresponding_points"
                        if n == 0
                        else "insufficient_projected_points",
                    )
        self.assertIsNone(self.app.current(UID, "vehicle_01"))

    def test_human_decisions_override_automatic_acceptance(self):
        for decision in [
            "discarded",
            "modified",
            "accepted",
            "no_return",
            "ambiguous",
            "mask_invalid",
            "time_mismatch",
        ]:
            self.assertFalse(common.auto_accept_allowed(21, {"decision": decision}))
        self.assertTrue(common.auto_accept_allowed(21, {"decision": "pending"}))
        old = {
            "decision": "accepted",
            "distance_source": "automatic_confirmed",
            "distance_policy": "old",
        }
        self.assertTrue(common.auto_accept_allowed(21, old))
        self.index_points(21)
        self.save("discard")
        self.assertEqual(self.app.stats()["automatic_accepted_instances"], 0)
        self.assertEqual(self.app.export_records()[0]["decision"], "discarded")
        self.save("set_distance", revision=1, distance_m=8.0)
        self.assertEqual(self.app.stats()["automatic_accepted_instances"], 0)
        self.assertEqual(self.app.export_records()[0]["distance_m"], 8.0)

    def test_sparse_exclusion_preserves_human_history_and_cannot_be_bypassed(self):
        previous = self.save("set_distance", distance_m=7.0)
        path = self.base / f"annotations/current/{UID}_vehicle_01.json"
        frozen = common.sha256(path)
        for n in [1, 20]:
            self.index_points(n)
            record = self.app.export_records()[0]
            self.assertTrue(record["automatic_discarded"])
            self.assertEqual(
                record["distance_source"], "automatic_insufficient_projected_points"
            )
            self.assertEqual(record["projected_points"], n)
            self.assertEqual(record["automatic_distance_m"], 3.0)
            self.assertEqual(record["previous_human_review"], previous)
            self.assertIsNone(record["distance_m"])
            with self.assertRaisesRegex(ValueError, "已自动舍弃"):
                self.app.save_review(
                    UID, "vehicle_01", {"decision": "accepted", "revision": 1}
                )
            result = self.app.save_batch(
                UID,
                {
                    "action": "confirm",
                    "reviewer": "test",
                    "instances": [{"instance_id": "vehicle_01", "revision": 1}],
                },
            )
            self.assertFalse(result["records"])
            self.assertEqual(result["errors"][0]["status"], 400)
            self.assertEqual(common.sha256(path), frozen)
        self.index_points(21)
        self.assertEqual(self.app.export_records(), [previous])
        self.assertEqual(common.sha256(path), frozen)

    def test_metadata_migration_requires_current_valid_evidence(self):
        from radarinstruct.data_construction.rqa.apply_point_count_policy import (
            index_frame,
        )

        self.index_points(21)
        with common.connect(self.cfg) as db:
            db.execute("UPDATE instances SET projected_points=NULL")
        calibration_hash = common.sha256(self.base / "config/calibration.json")
        with self.assertRaises(ValueError):
            index_frame(self.cfg, UID, "wrong-calibration")
        self.assertEqual(self.app.stats()["automatic_accepted_instances"], 0)
        self.assertEqual(index_frame(self.cfg, UID, calibration_hash)["over_twenty"], 1)
        self.assertEqual(self.app.stats()["automatic_accepted_instances"], 1)
        self.index_points(20)
        with common.connect(self.cfg) as db:
            db.execute("UPDATE instances SET auto_discarded=0")
        self.assertEqual(
            index_frame(self.cfg, UID, calibration_hash)["one_to_twenty"], 1
        )
        self.assertEqual(self.app.stats()["automatic_discarded_instances"], 1)
        self.assertEqual(self.app.stats()["automatic_accepted_instances"], 0)
        p = self.folder / "automatic_distances_v3.json"
        c = json.loads(p.read_text())
        c["instances"]["vehicle_01"]["candidate_distance_m"] = None
        p.write_text(json.dumps(c))
        with self.assertRaises(ValueError):
            index_frame(self.cfg, UID, calibration_hash)

    def test_zero_point_policy_filters_exports_and_preserves_human_history(self):
        previous = self.save("set_distance", distance_m=7.0)
        path = self.base / f"annotations/current/{UID}_vehicle_01.json"
        frozen = common.sha256(path)
        provider = lambda: (np.array([[3.06, 0, -0.132]]), np.ones((1, 1)))
        with patch(
            "radarinstruct.data_construction.rqa.distance_review_auto.membership",
            return_value=([np.array([], dtype=int)], None),
        ):
            proposals, _, _ = ensure_automatic_labels(
                self.cfg, self.frame, geometry_provider=provider
            )
        self.assertTrue(proposals["vehicle_01"]["auto_discarded"])
        self.assertEqual(self.app.stats()["automatic_discarded_instances"], 1)
        self.assertEqual(self.app.stats()["reviews"], {"auto_discarded": 1})
        self.assertEqual(self.app.listing({"review": ["pending"]})["total"], 0)
        self.assertEqual(self.app.listing({"review": ["auto_discarded"]})["total"], 1)
        self.assertEqual(self.app.listing({"review": ["discarded"]})["total"], 1)
        exported = self.app.export_records()
        self.assertEqual(len(exported), 1)
        self.assertTrue(exported[0]["automatic_discarded"])
        self.assertIsNone(exported[0]["distance_m"])
        self.assertEqual(exported[0]["previous_human_review"], previous)
        self.assertEqual(common.sha256(path), frozen)
        # The legacy point-review endpoint cannot bypass the exclusion either.
        with self.assertRaisesRegex(ValueError, "已自动舍弃"):
            self.app.save_review(
                UID, "vehicle_01", {"decision": "accepted", "revision": 1}
            )
        # A later mask correction above the threshold removes the automatic exclusion.
        from radarinstruct.data_construction.rqa.common import atomic_json

        atomic_json(
            self.folder / "mask_edits.json",
            {"vehicle_01": {"mask_sha256": "new", "mask_file": "mask.png"}},
        )
        provider = lambda: (
            np.repeat([[3.06, 0, -0.132]], 21, axis=0),
            np.ones((1, 21)),
        )
        with patch(
            "radarinstruct.data_construction.rqa.distance_review_auto.membership",
            return_value=([np.arange(21)], None),
        ):
            proposals, _, _ = ensure_automatic_labels(
                self.cfg, self.frame, geometry_provider=provider
            )
        self.assertFalse(proposals["vehicle_01"]["auto_discarded"])
        self.assertEqual(self.app.stats()["automatic_discarded_instances"], 0)
        self.assertEqual(self.app.export_records(), [previous])
        self.assertEqual(common.sha256(path), frozen)

    def test_cached_zero_points_excluded_but_read_failure_not_discarded(self):
        provider = lambda: (np.array([[3.06, 0, -0.132]]), np.ones((1, 1)))
        with patch(
            "radarinstruct.data_construction.rqa.distance_review_auto.membership",
            side_effect=OSError("LiDAR read failure"),
        ):
            with self.assertRaises(OSError):
                ensure_automatic_labels(
                    self.cfg, self.frame, geometry_provider=provider
                )
        self.assertEqual(self.app.stats()["automatic_discarded_instances"], 0)
        with patch(
            "radarinstruct.data_construction.rqa.distance_review_auto.membership",
            return_value=([np.array([], dtype=int)], None),
        ):
            ensure_automatic_labels(self.cfg, self.frame, geometry_provider=provider)
        with common.connect(self.cfg) as db:
            db.execute("UPDATE instances SET auto_discarded=0")
        proposals, _, computed = ensure_automatic_labels(
            self.cfg, self.frame, geometry_provider=lambda: self.fail("cached")
        )
        self.assertFalse(computed)
        self.assertTrue(proposals["vehicle_01"]["auto_discarded"])
        self.assertEqual(self.app.listing({"review": ["pending"]})["total"], 0)
        self.assertEqual(
            self.app.export_records()[0]["distance_source"],
            "automatic_no_projected_points",
        )

    def test_bulk_policy_requires_completed_current_projection_index(self):
        from radarinstruct.data_construction.rqa.apply_no_point_policy import apply
        from radarinstruct.data_construction.rqa.common import atomic_json

        self.cfg["workers"] = 1
        with common.connect(self.cfg) as db:
            db.execute("UPDATE frames SET status='ready'")
            db.execute("UPDATE instances SET supported=0")
        report = {
            "worker": 0,
            "state": "running",
            "distance_policy": common.DISTANCE_POLICY,
            "completed": 0,
            "assigned": 1,
            "instances": 1,
        }
        path = self.base / "reports/automatic_relabel_worker_0.json"
        atomic_json(path, report)
        with self.assertRaises(ValueError):
            apply(self.cfg)
        self.assertEqual(self.app.stats()["automatic_discarded_instances"], 0)
        report.update(state="completed", completed=1)
        atomic_json(path, report)
        result = apply(self.cfg)
        self.assertEqual(result["auto_discarded"], 1)
        self.assertEqual(apply(self.cfg)["auto_discarded"], 1)
        self.assertIsNone(self.app.current(UID, "vehicle_01"))

    def test_legacy_human_distance_remains_visible(self):
        legacy = {
            "decision": "accepted",
            "surface_statistics": {"distance_m": 9.0},
            "point_ids": [1, 2, 3],
        }
        self.assertEqual(common.reviewed_distance(legacy), 9.0)
        r = common.annotate_distance(
            self.cfg, self.frame, self.inst, self.payload("confirm"), self.auto, legacy
        )
        self.assertEqual(r["distance_m"], 9)
        self.assertEqual(r["point_ids"], [1, 2, 3])

    def test_confirm_old_automatic_review_uses_new_projection_proposal(self):
        previous = {
            "decision": "accepted",
            "distance_source": "automatic_confirmed",
            "distance_policy": "any_projected_point_median_v2",
            "distance_m": 99.0,
            "point_ids": [8],
        }
        self.assertTrue(common.requires_projection_recheck(previous))
        r = common.annotate_distance(
            self.cfg,
            self.frame,
            self.inst,
            self.payload("confirm"),
            self.auto,
            previous,
        )
        self.assertEqual(r["distance_m"], 3.0)
        self.assertEqual(r["point_ids"], list(range(21)))
        self.assertEqual(previous["distance_m"], 99.0)
        previous["distance_source"] = "manual_input"
        self.assertFalse(common.requires_projection_recheck(previous))
        r = common.annotate_distance(
            self.cfg,
            self.frame,
            self.inst,
            self.payload("confirm"),
            self.auto,
            previous,
        )
        self.assertEqual(r["distance_m"], 99.0)

    def test_old_automatic_review_is_indexed_for_recheck_without_rewriting_it(self):
        from radarinstruct.data_construction.rqa.common import atomic_json

        previous = {
            "frame_uid": UID,
            "instance_id": "vehicle_01",
            "revision": 1,
            "decision": "accepted",
            "distance_source": "automatic_confirmed",
            "distance_policy": "any_projected_point_median_v2",
            "distance_m": 99.0,
            "point_ids": [8],
        }
        path = self.base / f"annotations/current/{UID}_vehicle_01.json"
        atomic_json(path, previous)
        frozen = common.sha256(path)
        app = ReviewApp(self.cfg, self.base)
        self.assertEqual(app.stats()["projection_recheck_instances"], 1)
        self.assertEqual(app.listing({"review": ["projection_recheck"]})["total"], 1)
        self.assertEqual(common.sha256(path), frozen)
        with patch(
            "radarinstruct.data_construction.rqa.distance_review_server.ensure_automatic_labels",
            return_value=({"vehicle_01": self.auto}, {}, False),
        ):
            app.save_review(UID, "vehicle_01", self.payload("confirm", revision=1))
        self.assertEqual(app.stats()["projection_recheck_instances"], 0)

    def test_sidecar_cache_invalidation_and_preservation(self):
        before = {p.name: common.sha256(p) for p in self.folder.iterdir()}
        old = common.annotate_distance(
            self.cfg,
            self.frame,
            self.inst,
            self.payload("set_distance", distance_m=8.0),
            self.auto,
        )
        from radarinstruct.data_construction.rqa.common import atomic_json

        annotation = self.base / f"annotations/current/{UID}_vehicle_01.json"
        atomic_json(annotation, old)
        frozen = common.sha256(annotation)
        provider = lambda: (np.array([[3.06, 0, -0.132]]), np.ones((1, 1)))
        with patch(
            "radarinstruct.data_construction.rqa.distance_review_auto.membership",
            return_value=([np.array([0])], None),
        ) as match:
            a, _, computed = ensure_automatic_labels(
                self.cfg, self.frame, geometry_provider=provider
            )
            self.assertTrue(computed)
            self.assertEqual(a["vehicle_01"]["point_ids"], [0])
            self.assertTrue(a["vehicle_01"]["available"])
            b, _, computed = ensure_automatic_labels(
                self.cfg,
                self.frame,
                geometry_provider=lambda: self.fail("cache should avoid geometry"),
            )
            self.assertFalse(computed)
            self.assertEqual(a, b)
            self.assertEqual(match.call_count, 1)
            edit = {
                "vehicle_01": {
                    "mask_sha256": "changed",
                    "mask_file": "mask.png",
                    "mask_revision": 1,
                }
            }
            atomic_json(self.folder / "mask_edits.json", edit)
            b, _, computed = ensure_automatic_labels(
                self.cfg, self.frame, geometry_provider=provider
            )
            self.assertTrue(computed)
            self.assertNotEqual(
                a["vehicle_01"]["automatic_label_id"],
                b["vehicle_01"]["automatic_label_id"],
            )
        self.assertEqual(common.sha256(annotation), frozen)
        for name, digest in before.items():
            self.assertEqual(common.sha256(self.folder / name), digest)
        with common.connect(self.cfg) as db:
            self.assertEqual(
                db.execute("SELECT review_status,supported FROM instances").fetchone()[
                    :
                ],
                ("pending", 1),
            )

    def test_http_actions_reload_export(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.app = self.app
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        url = f"http://127.0.0.1:{server.server_port}"
        try:
            with patch(
                "radarinstruct.data_construction.rqa.distance_review_server.ensure_automatic_labels",
                return_value=({"vehicle_01": self.auto}, {}, False),
            ):
                for revision, (action, extra) in enumerate(
                    [
                        ("confirm", {}),
                        ("set_distance", {"distance_m": 6.0}),
                        ("discard", {}),
                    ]
                ):
                    req = Request(
                        url + f"/api/frame/{UID}/instance/vehicle_01/review",
                        json.dumps(
                            self.payload(action, revision=revision, **extra)
                        ).encode(),
                        headers={"Content-Type": "application/json"},
                    )
                    json.load(urlopen(req))
                    r = json.loads(urlopen(url + "/api/export").read().decode())
                    self.assertEqual(r["revision"], revision + 1)
                    self.assertEqual(r["discarded"], action == "discard")
                self.assertEqual(
                    self.app.current(UID, "vehicle_01")["distance_source"], "discarded"
                )
                self.assertEqual(
                    json.load(urlopen(url + "/api/stats"))["reviews"]["discarded"], 1
                )
        finally:
            server.shutdown()
            server.server_close()
            t.join()

    def add_batch_instance(self, iid):
        inst = {**self.inst, "instance_id": iid}
        self.frame["instances"].append(inst)
        (self.folder / "frame.json").write_text(json.dumps(self.frame))
        with common.connect(self.cfg) as db:
            db.execute(
                "INSERT INTO instances(uid,instance_id,review_status) VALUES(?,?,?)",
                (UID, iid, "pending"),
            )
        return inst

    def test_batch_discards_only_selected_instances_and_exports_history(self):
        self.add_batch_instance("vehicle_02")
        self.add_batch_instance("vehicle_03")
        proposals = {
            iid: self.auto for iid in ["vehicle_01", "vehicle_02", "vehicle_03"]
        }
        payload = {
            "action": "discard",
            "reviewer": "batch-test",
            "instances": [
                {"instance_id": iid, "revision": 0, "mask_revision": 0}
                for iid in ["vehicle_01", "vehicle_02"]
            ],
        }
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.app = self.app
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        url = f"http://127.0.0.1:{server.server_port}"
        try:
            with patch(
                "radarinstruct.data_construction.rqa.distance_review_server.ensure_automatic_labels",
                return_value=(proposals, {}, False),
            ):
                req = Request(
                    url + f"/api/frame/{UID}/reviews",
                    json.dumps(payload).encode(),
                    headers={"Content-Type": "application/json"},
                )
                result = json.load(urlopen(req))
                self.assertEqual(len(result["records"]), 2)
                self.assertFalse(result["errors"])
                self.assertIsNone(self.app.current(UID, "vehicle_03"))
                records = [
                    json.loads(line)
                    for line in urlopen(url + "/api/export")
                    .read()
                    .decode()
                    .splitlines()
                ]
                self.assertEqual(len(records), 2)
                self.assertTrue(
                    all(r["discarded"] and r["distance_m"] is None for r in records)
                )
                self.assertEqual({r["batch_id"] for r in records}, {result["batch_id"]})
        finally:
            server.shutdown()
            server.server_close()
            t.join()

    def test_batch_confirms_each_own_distance_and_preserves_failed_versions(self):
        self.add_batch_instance("vehicle_02")
        self.add_batch_instance("vehicle_03")
        proposals = {
            "vehicle_01": self.auto,
            "vehicle_02": {
                **self.auto,
                "candidate": {"candidate_distance_m": 8.0, "iqr_m": 0.0},
            },
            "vehicle_03": self.auto,
        }
        payload = {
            "action": "confirm",
            "reviewer": "batch-test",
            "instances": [
                {
                    "instance_id": iid,
                    "revision": 0 if iid != "vehicle_03" else 4,
                    "mask_revision": 0,
                    "automatic_label_id": "label",
                }
                for iid in proposals
            ],
        }
        with patch(
            "radarinstruct.data_construction.rqa.distance_review_server.ensure_automatic_labels",
            return_value=(proposals, {}, False),
        ):
            result = self.app.save_batch(UID, payload)
        self.assertEqual([r["distance_m"] for r in result["records"]], [3.0, 8.0])
        self.assertEqual(result["errors"][0]["instance_id"], "vehicle_03")
        self.assertEqual(result["errors"][0]["status"], 409)
        self.assertIsNone(self.app.current(UID, "vehicle_03"))

    def test_invalid_batch_payload_cannot_partially_write(self):
        item = {"instance_id": "vehicle_01", "revision": 0, "mask_revision": 0}
        for payload in [
            {"action": "set_distance", "instances": [item]},
            {"action": "discard", "instances": []},
            {"action": "discard", "instances": [item, item]},
            {"action": "discard", "instances": [item, {"instance_id": "bad"}]},
        ]:
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                self.app.save_batch(UID, {**payload, "reviewer": "test"})
        self.assertIsNone(self.app.current(UID, "vehicle_01"))

    def test_batch_reports_storage_failure_without_hiding_saved_records(self):
        self.add_batch_instance("vehicle_02")
        original = self.app.save_review

        def failing(uid, iid, payload, batch_id=None):
            if iid == "vehicle_02":
                raise OSError("simulated unavailable storage")
            return original(uid, iid, payload, batch_id)

        payload = {
            "action": "discard",
            "reviewer": "test",
            "instances": [
                {"instance_id": iid, "revision": 0, "mask_revision": 0}
                for iid in ["vehicle_01", "vehicle_02"]
            ],
        }
        with (
            patch.object(self.app, "save_review", side_effect=failing),
            patch(
                "radarinstruct.data_construction.rqa.distance_review_server.ensure_automatic_labels",
                return_value=({"vehicle_01": self.auto}, {}, False),
            ),
            patch(
                "radarinstruct.data_construction.rqa.distance_review_server.traceback.print_exc"
            ),
        ):
            result = self.app.save_batch(UID, payload)
        self.assertEqual([r["instance_id"] for r in result["records"]], ["vehicle_01"])
        self.assertEqual(result["errors"][0]["status"], 500)
        self.assertTrue(self.app.current(UID, "vehicle_01")["discarded"])
        self.assertIsNone(self.app.current(UID, "vehicle_02"))


@unittest.skipUnless(
    os.environ.get("IQ1M_REVIEW_CONFIG") and os.environ.get("IQ1M_REVIEW_FRAME"),
    "requires a prepared IQ-1M frame with an eligible instance and SAM2 weights",
)
class RealDataIntegration(unittest.TestCase):
    def test_native_binary_sam_refinement_and_review_invalidation(self):
        original = json.loads(Path(os.environ["IQ1M_REVIEW_CONFIG"]).read_text())
        uid = os.environ["IQ1M_REVIEW_FRAME"]
        source = common.frame_dir(original, uid)
        frozen = common.sha256(source / "frame.json")
        with tempfile.TemporaryDirectory(prefix="iq1m-review-test-") as temporary:
            base = Path(temporary)
            cfg = {
                **original,
                "output": str(base),
                "index_path": str(base / "index.sqlite3"),
            }
            shutil.copytree(source, common.frame_dir(cfg, uid))
            (base / "config").mkdir()
            shutil.copy2(
                Path(original["output"]) / "config/calibration.json",
                base / "config/calibration.json",
            )
            app = ReviewApp(cfg, base)
            f = common.read_frame(cfg, uid)
            with common.connect(cfg) as db:
                db.execute("INSERT INTO frames(uid,ordinal) VALUES(?,0)", (uid,))
            common.record_completed(cfg, f)
            xyz, rng, _, _, _ = common.cloud(
                cfg["root"], f["sequence"], f["lidar_index"]
            )
            binary = np.frombuffer(
                gzip.decompress(app.lidar_binary(uid)), dtype="<f4"
            ).reshape(-1, 6)
            np.testing.assert_allclose(
                binary[:, 0], rng.ravel() * 0.001, atol=1e-5, rtol=1e-6
            )
            valid = np.flatnonzero(rng.ravel() > 0)
            np.testing.assert_allclose(
                binary[valid, 1],
                np.linalg.norm(xyz[valid] - cfg["radar_centre_in_os_sensor_m"], axis=1),
                rtol=1e-6,
            )
            self.assertTrue(np.isnan(binary[rng.ravel() == 0, 1]).all())
            refreshed = app.frame(uid)
            inst = next(i for i in refreshed["instances"] if not i["auto_discarded"])
            iid = inst["instance_id"]
            with np.load(common.frame_dir(cfg, uid) / "candidate_points.npz") as z:
                ids = z[iid][:20].tolist()
            record = app.save_review(
                uid,
                iid,
                {
                    "revision": 0,
                    "mask_revision": 0,
                    "decision": "accepted",
                    "reviewer": "integration-test",
                    "identity_confirmed": True,
                    "point_ids": ids,
                },
            )
            self.assertFalse(record["distance_at_radar_time_valid"])
            mask = (
                __import__("cv2").imread(
                    str(common.frame_dir(cfg, uid) / inst["mask_file"]), 0
                )
                > 0
            )
            yy, xx = np.where(mask)
            index = int(np.argmin((xx - xx.mean()) ** 2 + (yy - yy.mean()) ** 2))
            result = app.refine_mask(
                uid,
                iid,
                {
                    "points": [[int(xx[index]), int(yy[index])]],
                    "labels": [1],
                    "mask_revision": 0,
                    "reviewer": "integration-test",
                },
            )
            refined = __import__("cv2").imread(
                str(common.frame_dir(cfg, uid) / result["mask_file"]), 0
            )
            self.assertEqual(refined.shape, (1080, 1920))
            self.assertEqual(set(np.unique(refined)), {0, 255})
            self.assertEqual(result["mask_revision"], 1)
            current = app.current(uid, iid)
            self.assertEqual(current["decision"], "pending")
            self.assertFalse(current["distance_at_lidar_scan_time_reviewed"])
            self.assertFalse(current["distance_at_radar_time_valid"])
            self.assertEqual(current["revision"], 2)
            self.assertEqual(len(app.edits(uid)), len(f["instances"]))
        self.assertEqual(common.sha256(source / "frame.json"), frozen)


if __name__ == "__main__":
    unittest.main(verbosity=2)
