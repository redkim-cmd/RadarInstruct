"""Regression checks for reference grounding and genuine two-reference selection."""

import json
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
from radarinstruct.data_construction.rqa.common import direction
from radarinstruct.data_construction.rqa.rqa_templates_v2 import (
    candidates,
    execute,
    reference_predicate,
    relation_issues,
    relational_text,
)


class RelationTests(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads((ROOT / "configs/rqa/rqa.json").read_text())
        self.cfg["max_relation_instances"] = 12
        locations = {
            "a": (0.85, 0.2),
            "b": (0.2, 0.85),
            "target": (0.45, 0.45),
            "left_only": (0.45, 0.95),
            "up_only": (0.95, 0.45),
        }
        objects = [
            {
                "instance_id": iid,
                "class_id": 7,
                "eligible_target": True,
                "centroid_uv": list(uv),
                "direction": direction(uv, self.cfg["direction_buffer"]),
            }
            for iid, uv in locations.items()
        ]
        self.facts = {
            "instances": objects,
            "instance_inventory_complete": {"4": True, "7": True},
        }
        self.p = {
            "op": "relative_intersection",
            "class_id": 7,
            "reference_ids": ["a", "b"],
            "relations": ["left", "up"],
        }

    def test_two_clauses_are_necessary(self):
        self.assertEqual(
            [o["instance_id"] for o in execute(self.p, self.facts, self.cfg)],
            ["target"],
        )
        self.assertEqual(relation_issues(self.p, self.facts, self.cfg), [])

    def test_unique_target_does_not_imply_reasoning(self):
        facts = deepcopy(self.facts)
        facts["instances"] = facts["instances"][:3]
        self.assertEqual(len(execute(self.p, facts, self.cfg)), 1)
        self.assertIn(
            "redundant_relation_clause", relation_issues(self.p, facts, self.cfg)
        )

    def test_one_redundant_clause_is_rejected(self):
        facts = deepcopy(self.facts)
        facts["instances"] = [
            o for o in facts["instances"] if o["instance_id"] != "up_only"
        ]
        self.assertIn(
            "redundant_relation_clause", relation_issues(self.p, facts, self.cfg)
        )

    def test_nonunique_reference_is_rejected(self):
        facts = deepcopy(self.facts)
        duplicate = deepcopy(facts["instances"][0])
        duplicate["instance_id"] = "duplicate_a"
        facts["instances"].append(duplicate)
        self.assertIn(
            "nonunique_reference_description", relation_issues(self.p, facts, self.cfg)
        )

    def test_reference_selectors_do_not_change_masks(self):
        p = deepcopy(self.p)
        p["reference_predicates"] = [
            reference_predicate(o) for o in self.facts["instances"][:2]
        ]
        self.assertEqual(
            execute(p, self.facts, self.cfg), execute(self.p, self.facts, self.cfg)
        )
        p["reference_predicates"][0]["direction"] = 4
        self.assertIn(
            "reference_description_mismatch", relation_issues(p, self.facts, self.cfg)
        )

    def test_incomplete_inventory_is_rejected(self):
        facts = deepcopy(self.facts)
        facts["instance_inventory_complete"]["7"] = False
        self.assertIn(
            "incomplete_target_inventory", relation_issues(self.p, facts, self.cfg)
        )

    def test_new_candidates_reject_redundant_intersections(self):
        facts = deepcopy(self.facts)
        facts["instances"] = facts["instances"][:3]
        options = candidates(facts, np.full((160, 160), 7, dtype="uint8"), self.cfg)
        self.assertFalse(any(o["template_id"] == "R08" for o in options))
        # Missing physical labels must not become made-up numeric questions.
        self.assertFalse(
            any(
                o["subtask"] in ["distance_reasoning", "velocity_qa", "distance_qa"]
                for o in options
            )
        )

    def test_new_candidates_keep_genuine_two_reference_cases(self):
        options = candidates(
            self.facts, np.full((160, 160), 7, dtype="uint8"), self.cfg
        )
        intersections = [o for o in options if o["template_id"] == "R08"]
        self.assertTrue(intersections)
        for option in intersections:
            self.assertEqual(
                relation_issues(option["predicate"], self.facts, self.cfg), []
            )

    def test_rendering_is_deterministic_and_nonempty(self):
        question, answer = relational_text("R08", self.p, self.facts, self.cfg)
        self.assertEqual(
            (question, answer), relational_text("R08", self.p, self.facts, self.cfg)
        )
        self.assertIn("画面右上角那辆车", question)
        self.assertNotIn("左方且位于", question)
        self.assertEqual(answer.count("[SEG]"), 1)

    def test_short_reference_remains_unique(self):
        anchor = self.facts["instances"][1]
        p = reference_predicate(anchor, self.facts, self.cfg)
        self.assertEqual(
            [o["instance_id"] for o in execute(p, self.facts, self.cfg)], ["b"]
        )
        self.assertEqual((p["axis"], p["which"]), (0, "min"))
        relation = deepcopy(self.p)
        relation["reference_predicates"] = [
            reference_predicate(o, self.facts, self.cfg)
            for o in self.facts["instances"][:2]
        ]
        self.assertEqual(relation_issues(relation, self.facts, self.cfg), [])
        self.assertIn(
            "画面最左侧那辆车",
            relational_text("R08", relation, self.facts, self.cfg)[0],
        )


if __name__ == "__main__":
    unittest.main()
