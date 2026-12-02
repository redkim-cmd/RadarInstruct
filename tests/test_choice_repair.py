from collections import Counter
from radarinstruct.data_construction.grt_instructions.choice_repair import (
    balanced_existence,
    choices,
    evidence_truth,
    oracle,
    repair_direction,
)


def row(i, c=0, label="存在", task="existence", split="train"):
    return {
        "sample_id": str(i),
        "frame_uid": str(i),
        "split": split,
        "subtask": task,
        "task": "radar_qa",
        "class_ids": [c],
        "correct_value": label,
        "question": "当前观测视野的问题？",
        "evidence_ref": str(i),
        "predicate": {"region": 0},
    }


def test_direction_is_deterministic_and_preserves_truth_without_fixed_region_set():
    rows = [row(i, label="地面", task="direction_qa") for i in range(80)]
    out = repair_direction(rows, seed=7)
    assert out == repair_direction(rows, seed=7)
    assert (
        len({tuple(sorted(o["text"] for o in r["options"])) for r in out.values()}) > 10
    )
    assert Counter(r["answer"] for r in out.values()) == dict.fromkeys("ABCD", 20)
    for original in rows:
        r = out[original["sample_id"]]
        assert r["correct_value"] == original["correct_value"]
        assert r["predicate"] == original["predicate"]
        assert (
            next(o["text"] for o in r["options"] if o["key"] == r["answer"]) == "地面"
        )


def test_evidence_ambiguous_or_unapproved_classes_are_not_relabeled():
    ev = {
        "eligible_class_bits": 1,
        "frame_scores": {
            "reference_pixels": [25, 0, 1],
            "predicted_pixels": [24, 0, 0],
        },
    }
    assert evidence_truth(ev, 0) == "存在"
    assert evidence_truth(ev, 1) == "不存在"
    assert evidence_truth(ev, 2) is None


def test_existence_balances_joint_labels_orders_without_duplicate_frame_queries():
    rows, ev = [], {}
    for i in range(12):
        r = row(i, label="存在" if i < 8 else "不存在")
        rows.append(r)
        ev[str(i)] = {
            "eligible_class_bits": 1,
            "frame_scores": {
                "reference_pixels": [50 if i < 8 else 0] + [1] * 7,
                "predicted_pixels": [50 if i < 8 else 0] + [1] * 7,
            },
        }
    out, report = balanced_existence(rows, ev, {"train": 8}, seed=7)
    records = [r for _, r in out]
    assert len({(r["frame_uid"], r["class_ids"][0]) for r in records}) == 8
    assert Counter(r["correct_value"] for r in records) == {"存在": 4, "不存在": 4}
    assert oracle(records, include_stem=True) == 0.5
    assert report["train"]["new_questions"] == 0


def test_choice_rewrite_handles_literal_newlines_and_keeps_semantics():
    r = row(1, label="地面")
    r["question"] = "题干？\\nA. 旧选项\\n请只回答选项字母。"
    out = choices(r, ["车辆", "天空", "地面", "植被"])
    assert out["question"].splitlines()[0] == "题干？"
    assert out["answer"] == "C" and out["answer_value"] == "地面"


def test_future_builder_also_uses_independent_direction_distractors():
    from radarinstruct.data_construction.grt_instructions.tasks import multiple_choice

    sets = set()
    for i in range(80):
        r = row(i, label="地面", task="direction_qa")
        r["distractors"] = ["天空", "顶面", "植被"]
        out = multiple_choice(r, i, 42)
        sets.add(tuple(sorted(o["text"] for o in out["options"])))
        assert len(out["distractors"]) == 3 and out["answer"] == "ABCD"[i % 4]
    assert len(sets) > 10
