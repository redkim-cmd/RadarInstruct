"""Publication must be complete, reversible, and consistent with model evidence."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from radarinstruct.data_construction.rqa import publish_frame_exclusions as publication
from radarinstruct.data_construction.rqa.filter_indirect_observations import rows, sha
from radarinstruct.data_construction.rqa.verify_indirect_observations import parse_reply


class ModelParsing(unittest.TestCase):
    def test_unlocalized_or_irrelevant_indirect_target_is_not_an_exclusion(self):
        for target, box in [
            ("building", [1, 1, 20, 20]),
            ("none", None),
            ("person", None),
            ("person", [20, 0, 1, 9]),
        ]:
            r = parse_reply(
                json.dumps(
                    dict(
                        target=target,
                        box=box,
                        relation="REFLECTED",
                        evidence="reflection",
                    )
                ),
                "verify",
            )
            self.assertEqual(r["label"], "UNCERTAIN")
            self.assertFalse(r["parse_valid"])

    def test_direct_target_with_optional_localization_and_true_poster(self):
        direct = dict(
            target="person",
            box=[1, 1, 20, 20],
            relation="DIRECT",
            evidence="person in front of window",
        )
        self.assertEqual(parse_reply(json.dumps(direct), "verify")["label"], "CLEAR")
        self.assertEqual(
            parse_reply(json.dumps({**direct, "relation": "DEPICTED"}), "verify")[
                "label"
            ],
            "DEPICTION",
        )


class Publication(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.out = self.root / "reports"
        self.out.mkdir()
        (self.out / "verify").mkdir()
        (self.out / "check").mkdir()
        (self.root / "manifests").mkdir()
        self.cfg = {
            "output": str(self.root),
            "index_path": str(self.root / "index.sqlite3"),
        }
        self.frames = [
            dict(
                frame_uid=c * 20,
                scene="indoor",
                sequence="indoor/a",
                split="train",
                ordinal=n,
                camera_index=n,
            )
            for n, c in enumerate("abc")
        ]
        self.screen = {
            f["frame_uid"]: {
                **f,
                "label": "GLASS",
                "parse_valid": True,
                "context_id": "screen",
                "rgb_sha256": "image",
            }
            for f in self.frames
        }
        self.patcher = patch.object(
            publication, "complete_screen", return_value=(self.frames, self.screen)
        )
        self.patcher.start()
        self.write(self.root / "manifests/selected_frames.jsonl", self.frames)
        (self.out / "policy.json").write_text(
            json.dumps(
                {
                    "total_frames": len(self.frames),
                    "source_manifest_sha256": sha(
                        (self.root / "manifests/selected_frames.jsonl").read_bytes()
                    ),
                }
            )
        )
        self.write(self.out / "verify_manifest.jsonl", self.frames)
        self.verified = [
            {
                **self.screen[f["frame_uid"]],
                "label": "GLASS" if n == 0 else "DEPICTION" if n == 1 else "CLEAR",
                "target": "person",
                "box": [10, 10, 30, 30],
                "evidence": "native evidence",
                "context_id": "verify",
            }
            for n, f in enumerate(self.frames)
        ]
        self.write(self.out / "verify/verify_worker_0.jsonl", self.verified)
        self.checked = [
            {**self.verified[0], "label": "CLEAR", "context_id": "check"},
            {**self.verified[1], "label": "DEPICTION", "context_id": "check"},
        ]
        self.write(self.out / "check/check_worker_0.jsonl", self.checked)

    def tearDown(self):
        self.patcher.stop()
        self.temp.cleanup()

    def write(self, path, values):
        path.write_text("".join(json.dumps(v) + "\n" for v in values))

    def build(self):
        return publication.build_release(
            self.cfg, self.out, self.out / "verify", self.out / "check", None
        )

    def test_disagreement_is_quarantined_and_activation_preserves_source(self):
        from radarinstruct.data_construction.rqa.distance_review_common import (
            connect,
            schema,
        )

        with connect(self.cfg) as db:
            schema(db)
            db.executemany(
                "INSERT INTO frames(uid,ordinal) VALUES(?,?)",
                [(f["frame_uid"], f["ordinal"]) for f in self.frames],
            )
        source = self.root / "manifests/selected_frames.jsonl"
        frozen = source.read_bytes()
        release, summary = self.build()
        self.assertEqual(summary["excluded_frames"], 2)
        self.assertEqual(publication.activate(self.cfg, release), 2)
        self.assertEqual(source.read_bytes(), frozen)
        eligible = list(rows(self.root / "manifests/candidates_eligible.jsonl"))
        self.assertEqual([f["frame_uid"] for f in eligible], ["c" * 20])
        self.assertEqual(
            [
                f["reason"]
                for f in rows(self.root / "manifests/frame_exclusions_current.jsonl")
            ],
            ["UNCERTAIN", "DEPICTION"],
        )
        self.assertEqual(publication.activate(self.cfg, release), 2)

    def test_activating_historical_then_current_release_keeps_both_reader_paths(self):
        from radarinstruct.data_construction.rqa.distance_review_common import (
            connect,
            schema,
        )

        with connect(self.cfg) as db:
            schema(db)
            db.executemany(
                "INSERT INTO frames(uid,ordinal) VALUES(?,?)",
                [(f["frame_uid"], f["ordinal"]) for f in self.frames],
            )
        current, _ = self.build()
        old = current.parent / "historical"
        old.mkdir()
        alternate = "candidates_eligible_3hz.jsonl"
        for path in current.iterdir():
            name = alternate if path.name == "candidates_eligible.jsonl" else path.name
            (old / name).write_bytes(path.read_bytes())
        folder = self.root / "manifests"
        historical = folder / alternate
        historical.symlink_to("indirect_filter_current/" + alternate)
        for release in (old, current, old):
            publication.activate(self.cfg, release)
            self.assertEqual(
                historical.read_bytes(),
                (folder / "candidates_eligible.jsonl").read_bytes(),
            )

    def test_partial_or_mismatched_evidence_cannot_be_published(self):
        self.write(self.out / "check/check_worker_0.jsonl", self.checked[:1])
        with self.assertRaisesRegex(ValueError, "Incomplete localized"):
            self.build()
        self.write(
            self.out / "check/check_worker_0.jsonl",
            [{**r, "rgb_sha256": "changed"} for r in self.checked],
        )
        with self.assertRaisesRegex(ValueError, "Image changed"):
            self.build()
        self.assertFalse((self.root / "manifests/indirect_filter_current").exists())

    def test_failed_parser_is_quarantined_and_duplicate_results_rejected(self):
        self.write(
            self.out / "check/check_worker_0.jsonl",
            [
                self.checked[0],
                {**self.checked[1], "label": "UNCERTAIN", "parse_valid": False},
            ],
        )
        release, summary = self.build()
        self.assertEqual(summary["exclusions_by_reason"], {"UNCERTAIN": 2})
        self.assertEqual(
            list(rows(release / "frame_exclusions_current.jsonl"))[0]["status"],
            "quarantined",
        )
        self.write(self.out / "check/check_worker_1.jsonl", self.checked[:1])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.build()

    def test_missing_screen_coverage_rejected(self):
        self.patcher.stop()
        try:
            self.write(self.out / "screen_manifest.jsonl", self.frames)
            with self.assertRaisesRegex(ValueError, "Incomplete screening coverage"):
                publication.complete_screen(self.out)
        finally:
            self.patcher.start()


if __name__ == "__main__":
    unittest.main(verbosity=2)
