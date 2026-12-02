"""Truth-preserving repairs for the geographically isolated QA2 subset."""

from collections import Counter, defaultdict
import hashlib
import json

REVISION = "qa2-eight-task-choice-repair-v2"
NAMES = ["顶面", "地面", "植被", "其他物体", "行人", "天空", "建筑结构", "车辆"]
CLASSES = (0, 1, 2, 4, 5, 6, 7)


def dump(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def digest(value):
    return hashlib.sha256(dump(value).encode()).hexdigest()


def stem(record):
    return record["question"].replace("\\n", "\n").split("\n")[0]


def choices(record, values):
    """Rewrite letter labels while keeping the semantic ground truth fixed."""
    assert len(values) in (2, 4) and len(set(values)) == len(values)
    assert record["correct_value"] in values
    result = dict(record)
    result["options"] = [{"key": k, "text": v} for k, v in zip("ABCD", values)]
    result["answer"] = result["correct_option"] = "ABCD"[
        values.index(record["correct_value"])
    ]
    result["answer_value"] = result["answer_semantic"] = record["correct_value"]
    result["distractors"] = [v for v in values if v != record["correct_value"]]
    result["question"] = (
        stem(record)
        + "\n"
        + " ".join(f"{k}. {v}" for k, v in zip("ABCD", values))
        + "\n请只回答选项字母。"
    )
    result["choice_repair"] = {
        "revision": REVISION,
        "parent_sample_id": record["sample_id"],
        "parent_record_sha256": hashlib.sha256(dump(record).encode()).hexdigest(),
    }
    return result


def repair_direction(records, seed):
    """Independent per-question distractor sampling, not fixed by region/truth.

    The true class must be included, so class/region priors are still possible.
    Four-choice format and all semantic truths/questions are preserved.
    """
    result = {}
    for split in ("train", "test", "benchmark"):
        rows = sorted(
            (
                r
                for r in records
                if r["subtask"] == "direction_qa" and r["split"] == split
            ),
            key=lambda r: digest([seed, "answer-position", r["sample_id"]]),
        )
        for index, row in enumerate(rows):
            correct = row["correct_value"]
            others = sorted(
                (NAMES[c] for c in CLASSES if NAMES[c] != correct),
                key=lambda v: digest(
                    [seed, "independent-distractor", row["sample_id"], v]
                ),
            )[:3]
            others.sort(
                key=lambda v: digest([seed, "independent-order", row["sample_id"], v])
            )
            others.insert(index % 4, correct)
            repaired = choices(row, others)
            repaired["choice_repair"]["method"] = (
                "independent-per-sample-uniform-distractors"
            )
            result[row["sample_id"]] = repaired
        counts = Counter(r["answer"] for r in result.values() if r["split"] == split)
        assert not counts or max(counts.values()) - min(counts.values()) <= 1
    return result


def evidence_truth(evidence, class_id):
    scores = evidence["frame_scores"]
    reference, prediction = (
        scores["reference_pixels"][class_id],
        scores["predicted_pixels"][class_id],
    )
    if evidence["eligible_class_bits"] & (1 << class_id) and reference >= 25:
        return "存在"
    if reference == prediction == 0:
        return "不存在"
    return None


def allocate_units(capacities, total, seed):
    """Equal allocation subject to actual evidence capacity, without replacement."""
    assert total <= sum(capacities.values()), (total, capacities)
    quotas = dict.fromkeys(capacities, 0)
    for _ in range(total):
        c = min(
            (c for c in capacities if quotas[c] < capacities[c]),
            key=lambda c: (quotas[c], digest([seed, "quota", c])),
        )
        quotas[c] += 1
    return quotas


def balanced_existence(records, evidence, targets, seed):
    """Build class-balanced positive/negative examples from existing frame proofs.

    Each allocation unit contains two distinct positives and two negatives,
    balancing semantic labels jointly with the two possible option orders.
    """
    donors, originals = {}, {}
    for r in records:
        donors.setdefault(r["frame_uid"], r)
        if r["subtask"] == "existence":
            key = r["frame_uid"], r["class_ids"][0]
            assert key not in originals
            assert (
                evidence_truth(evidence[r["frame_uid"]], key[1]) == r["correct_value"]
            )
            originals[key] = r
    pool = defaultdict(list)
    for uid, donor in donors.items():
        ev = evidence[uid]
        for c in CLASSES:
            label = evidence_truth(ev, c)
            if label:
                pool[donor["split"], c, label].append(uid)
    selected, report = [], {}
    for split, target in targets.items():
        assert target % 4 == 0
        caps = {
            c: min(len(pool[split, c, "存在"]), len(pool[split, c, "不存在"])) // 2
            for c in CLASSES
        }
        quotas = allocate_units(caps, target // 4, seed)
        report[split] = {
            "target": target,
            "capacity_units": caps,
            "allocated_units": quotas,
            "unsupported_classes": [NAMES[c] for c in CLASSES if not caps[c]],
            "class_counts": {},
            "existing_retained": 0,
            "new_questions": 0,
        }
        for c in CLASSES:
            n = 2 * quotas[c]
            if not n:
                continue
            report[split]["class_counts"][NAMES[c]] = {"存在": n, "不存在": n}
            for label in ("存在", "不存在"):
                uids = sorted(
                    pool[split, c, label],
                    key=lambda u: (
                        (u, c) not in originals,
                        digest([seed, "existence-selection", split, c, label, u]),
                    ),
                )[:n]
                assert len(set(uids)) == n
                for index, uid in enumerate(uids):
                    parent = originals.get((uid, c))
                    donor = donors[uid]
                    is_new = parent is None
                    if is_new:
                        parent = dict(donor)
                        parent.update(
                            sample_id=digest([REVISION, uid, "existence", c])[:24],
                            task="radar_qa",
                            subtask="existence",
                            class_ids=[c],
                            question=f"当前观测视野中是否存在{NAMES[c]}区域？",
                            predicate={
                                "op": "exists",
                                "class_id": c,
                                "present": label == "存在",
                            },
                            correct_value=label,
                            target_ids=[],
                            reference_ids=[],
                            requires_distance=False,
                            label_tier="auto_checked_independent_reference",
                            mask_ref=None,
                            mask_sha256=None,
                            stratum=f"{c}:exists",
                            distance_at_radar_time_valid=None,
                            numeric_rqa_export_enabled=None,
                            distance_label_policy=None,
                        )
                        for k in [
                            "distance_choice_revision",
                            "paired_nearest_sample_id",
                            "paired_farthest_sample_id",
                        ]:
                            parent.pop(k, None)
                    values = (
                        ["存在", "不存在"] if index % 2 == 0 else ["不存在", "存在"]
                    )
                    repaired = choices(parent, values)
                    repaired["choice_repair"].update(
                        method="per-class-label-and-option-order-balanced",
                        evidence_ref=donor["evidence_ref"],
                        evidence_sha256=digest(evidence[uid]),
                        source_donor_sample_id=donor["sample_id"],
                        source_donor_record_sha256=digest(donor),
                        new_question=is_new,
                    )
                    selected.append(
                        (
                            donor["sample_id"] if is_new else parent["sample_id"],
                            repaired,
                        )
                    )
                    report[split][
                        "new_questions" if is_new else "existing_retained"
                    ] += 1
        assert sum(r["split"] == split for _, r in selected) == target
    return selected, report


def oracle(records, include_stem=False):
    groups = defaultdict(Counter)
    for r in records:
        key = tuple(o["text"] for o in r["options"])
        if include_stem:
            key = stem(r), key
        groups[key][r["answer"]] += 1
    return sum(max(c.values()) for c in groups.values()) / len(records)
