"""Distance QA with symmetric four-question blocks and explicit residual-prior audits."""

from collections import Counter, defaultdict
import hashlib
import json

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

REVISION = "symmetric-distance-blocks-v1"


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        ).encode()
    ).hexdigest()


def distance_tick(record):
    x = float(record["correct_value"].split()[0])
    tick = round(x * 10)
    if tick <= 0 or abs(tick / 10 - x) > 1e-8:
        raise ValueError("Expected positive distances rounded to 0.1m")
    return tick


def maximum_core(rows, gap_tick):
    """Maximize separated quartets, retaining support for every residual truth value."""
    hist = Counter(distance_tick(r) for r in rows)
    values = sorted(hist)
    n = len(values)
    if n < 4:
        raise ValueError("Fewer than four distinct supported distances")
    windows = np.array(
        [[int(x <= v <= x + gap_tick) for v in values] for x in values], float
    )
    matrix = np.vstack([np.column_stack([windows, -np.ones(n)]), np.r_[np.ones(n), -4]])
    result = milp(
        c=np.r_[np.zeros(n), -1],
        integrality=np.ones(n + 1),
        bounds=Bounds(
            np.r_[np.ones(n), 1], np.r_[[hist[v] for v in values], len(rows) // 4]
        ),
        constraints=LinearConstraint(
            matrix, np.r_[np.full(n, -np.inf), 0], np.zeros(n + 1)
        ),
        options={"time_limit": 30, "mip_rel_gap": 0.0},
    )
    if not result.success:
        raise ValueError("Cannot construct safe distance choices: " + result.message)
    counts = {v: int(round(c)) for v, c in zip(values, result.x[:-1])}
    groups = int(round(result.x[-1]))
    assert sum(counts.values()) == groups * 4
    return counts, groups


def _short_range_blocks(rows, seed, gap_tick):
    """Use compatible long-range questions to complete rare short-range blocks."""
    pending = {r["sample_id"]: r for r in rows}
    blocks = []
    caps = sorted({round(r["radar_max_range_m"] * 10) for r in rows})
    for cap in caps[:-1]:
        anchors = sorted(
            [r for r in pending.values() if round(r["radar_max_range_m"] * 10) == cap],
            key=lambda r: digest([seed, "anchor", r["sample_id"]]),
        )
        for anchor in anchors:
            if anchor["sample_id"] not in pending:
                continue
            choices = defaultdict(list)
            for r in pending.values():
                if round(r["radar_max_range_m"] * 10) > cap and distance_tick(r) <= cap:
                    choices[distance_tick(r)].append(r)
            order = sorted(
                choices, key=lambda x: digest([seed, anchor["sample_id"], x])
            )

            def select(chosen, start):
                if len(chosen) == 3:
                    return chosen
                for j in range(start, len(order)):
                    v = order[j]
                    if all(
                        abs(v - x) > gap_tick for x in [distance_tick(anchor), *chosen]
                    ):
                        result = select([*chosen, v], j + 1)
                        if result is not None:
                            return result
                return None

            selected = select([], 0)
            if selected is None:
                raise ValueError(
                    "Insufficient physically compatible short-range choices"
                )
            members = [anchor]
            for v in selected:
                members.append(
                    min(choices[v], key=lambda r: digest([seed, r["sample_id"]]))
                )
            for r in members:
                pending.pop(r["sample_id"])
            blocks.append(members)
    return blocks, list(pending.values())


def build_choices(records, seed, min_gap_m=1.0):
    """Never mix splits, change truths, or generate offsets around a known answer."""
    gap_tick = round(min_gap_m * 10)
    by_split = defaultdict(list)
    updated = {}
    plans = []
    assert gap_tick >= 10
    for r in records:
        assert r["subtask"] == "distance_qa" and r["split"] in [
            "train",
            "test",
            "benchmark",
        ]
        assert distance_tick(r) <= round(r["radar_max_range_m"] * 10)
        by_split[r["split"]].append(r)
    for split, rows in sorted(by_split.items()):
        assert len({r["sample_id"] for r in rows}) == len(rows)
        blocks, pending = _short_range_blocks(rows, seed, gap_tick)
        selected, ngroups = maximum_core(pending, gap_tick)
        by_value = defaultdict(list)
        for r in pending:
            by_value[distance_tick(r)].append(r)
        core = []
        residual = []
        for value in sorted(by_value):
            same = sorted(
                by_value[value], key=lambda r: digest([seed, "core", r["sample_id"]])
            )
            core.extend(same[: selected[value]])
            residual.extend(same[selected[value] :])
        for i in range(ngroups):
            blocks.append([core[i + j * ngroups] for j in range(4)])
        block_info = []
        eligible = defaultdict(list)
        for members in blocks:
            values = sorted(distance_tick(r) for r in members)
            assert len(set(values)) == 4 and min(np.diff(values)) > gap_tick
            assert max(values) <= min(
                round(r["radar_max_range_m"] * 10) for r in members
            )
            group = digest([REVISION, split, sorted(r["sample_id"] for r in members)])[
                :24
            ]
            ordered = sorted(values, key=lambda x: digest([seed, group, x]))
            info = {
                "group_id": group,
                "split": split,
                "ordered_ticks": ordered,
                "core_ids": [r["sample_id"] for r in members],
                "residual_ids": [],
                "counts": Counter(values),
            }
            block_info.append(info)
            for v in values:
                eligible[v].append(info)
            for r in members:
                updated[r["sample_id"]] = revise(r, ordered, group, "core", min_gap_m)
        for index, r in enumerate(
            sorted(residual, key=lambda r: digest([seed, "residual", r["sample_id"]]))
        ):
            value = distance_tick(r)
            options = [
                b
                for b in eligible[value]
                if max(b["ordered_ticks"]) <= round(r["radar_max_range_m"] * 10)
            ]
            if not options:
                raise ValueError("No physically valid group for residual question")
            b = min(
                options,
                key=lambda b: (
                    b["counts"][value],
                    sum(b["counts"].values()),
                    digest([seed, r["sample_id"], b["group_id"]]),
                ),
            )
            others = sorted(
                [x for x in b["ordered_ticks"] if x != value],
                key=lambda x: digest([seed, r["sample_id"], x]),
            )
            others.insert(index % 4, value)
            updated[r["sample_id"]] = revise(
                r, others, b["group_id"], "residual", min_gap_m
            )
            b["residual_ids"].append(r["sample_id"])
            b["counts"][value] += 1
        for b in block_info:
            b["counts"] = {str(v): n for v, n in b["counts"].items()}
            plans.append(b)
    assert len(updated) == len(records)
    return updated, plans


def revise(record, ordered, group, role, min_gap_m):
    value = distance_tick(record)
    options = [{"key": k, "text": f"{v / 10:.1f} m"} for k, v in zip("ABCD", ordered)]
    key = "ABCD"[ordered.index(value)]
    result = {k: v for k, v in record.items() if k != "radar_max_range_m"}
    result.update(
        options=options,
        distractors=[o["text"] for o in options if o["key"] != key],
        correct_option=key,
        answer=key,
        question=record["question"].split("\n")[0]
        + "\n"
        + " ".join(f"{o['key']}. {o['text']}" for o in options)
        + "\n请只回答选项字母。",
        distance_choice_revision={
            "method": REVISION,
            "group_id": group,
            "role": role,
            "minimum_gap_m": min_gap_m,
        },
    )
    assert result["correct_value"] == result["answer_value"] == record["correct_value"]
    return result


def audit_choices(records, min_gap_m=1.0):
    grouped = defaultdict(list)
    for r in records:
        grouped[r["split"]].append(r)
    result = {}
    for split, rows in sorted(grouped.items()):
        positions = Counter()
        ranks = Counter()
        ordered = defaultdict(Counter)
        unordered = defaultdict(Counter)
        minimum = float("inf")
        legacy_unique = legacy_correct = 0
        for r in rows:
            values = [round(float(o["text"].split()[0]) * 10) for o in r["options"]]
            truth = distance_tick(r)
            assert len(set(values)) == 4 and min(values) > 0
            assert "ABCD"[values.index(truth)] == r["answer"] == r["correct_option"]
            gap = min(np.diff(sorted(values))) / 10
            assert gap > min_gap_m
            minimum = min(minimum, gap)
            positions[r["answer"]] += 1
            ranks[sorted(values).index(truth) + 1] += 1
            ordered[tuple(values)][r["answer"]] += 1
            unordered[tuple(sorted(values))][truth] += 1
            possible = []
            for j, x in enumerate(values):
                allowed = {
                    max(1, x + delta)
                    for delta in [-47, -23, 21, 49, 73]
                    if abs(max(1, x + delta) - x) > 10
                }
                if all(v in allowed for k, v in enumerate(values) if k != j):
                    possible.append(j)
            if len(possible) == 1:
                legacy_unique += 1
                legacy_correct += possible[0] == values.index(truth)
        assert max(positions.values()) - min(positions.values()) <= 1
        result[split] = {
            "questions": len(rows),
            "letters": dict(sorted(positions.items())),
            "correct_numeric_rank": {str(k): v for k, v in sorted(ranks.items())},
            "minimum_pair_gap_m": minimum,
            "ordered_options_only_oracle_correct": sum(
                max(v.values()) for v in ordered.values()
            ),
            "ordered_options_only_oracle_accuracy": sum(
                max(v.values()) for v in ordered.values()
            )
            / len(rows),
            "unordered_options_only_oracle_accuracy": sum(
                max(v.values()) for v in unordered.values()
            )
            / len(rows),
            "oracle_definition": "maximum in-sample accuracy of any function of options alone; sum of majority labels within identical option tuples / N; not a trained model score",
            "legacy_rule_unique_matches": legacy_unique,
            "legacy_rule_correct": int(legacy_correct),
        }
    return result
