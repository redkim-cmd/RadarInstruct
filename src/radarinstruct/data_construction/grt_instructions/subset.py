"""Deterministic, no-replacement sampling of the eight requested QA2 tasks."""

from collections import Counter, defaultdict
from dataclasses import dataclass, fields
import hashlib
import heapq
import json
import math

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

TASKS = (
    "existence",
    "direction_qa",
    "distance_qa",
    "semantic_single",
    "semantic_multi",
    "direction_referring",
    "distance_referring",
    "distance_reasoning",
)


@dataclass(frozen=True)
class SamplingPolicy:
    existence_positive_fraction: float
    distance_bin_edges_m: list
    distance_stratum_weights: dict

    @classmethod
    def from_config(cls, config):
        required = {field.name for field in fields(cls)}
        if not isinstance(config, dict) or set(config) != required:
            raise ValueError("Sampling policy requires " + ", ".join(sorted(required)))
        return cls(**config)

    def __post_init__(self):
        def finite(value):
            return type(value) in (int, float) and math.isfinite(value)

        fraction = self.existence_positive_fraction
        if not finite(fraction) or not 0 <= fraction <= 1:
            raise ValueError("existence_positive_fraction must be a number from 0 to 1")
        edges = self.distance_bin_edges_m
        if (
            not isinstance(edges, list)
            or not all(finite(x) and x > 0 for x in edges)
            or any(a >= b for a, b in zip(edges, edges[1:]))
        ):
            raise ValueError(
                "distance_bin_edges_m must be an increasing list of positive distances"
            )
        weights = self.distance_stratum_weights
        names = {"class", "scene", "place", "sequence", "range"}
        if (
            not isinstance(weights, dict)
            or set(weights) != names
            or not all(finite(x) and x >= 0 for x in weights.values())
        ):
            raise ValueError(
                "distance_stratum_weights needs nonnegative finite weights for "
                + ", ".join(sorted(names))
            )


@dataclass(frozen=True)
class Sampling:
    train_per_task: int
    benchmark_per_task: int
    seed: int
    sampling_policy: SamplingPolicy

    def __post_init__(self):
        for field in ("train_per_task", "benchmark_per_task"):
            value = getattr(self, field)
            if type(value) is not int or value <= 0 or value % 4:
                raise ValueError(f"{field} must be a positive multiple of four")
        if not isinstance(self.sampling_policy, SamplingPolicy):
            raise ValueError("sampling_policy is required")
        if type(self.seed) is not int:
            raise ValueError("seed must be an integer")

    def quotas(self):
        return {"train": self.train_per_task, "benchmark": self.benchmark_per_task}


def key(value, seed):
    return hashlib.sha256(
        json.dumps([seed, value], sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def allocate(capacities, total, minimum=None, *, seed):
    """Capacity-constrained equal allocation; scarce strata are exhausted first."""
    quotas = {k: (minimum or {}).get(k, 0) for k in capacities}
    if not all(0 <= quotas[k] <= capacities[k] for k in quotas):
        raise ValueError("Required stratum minimum exceeds available rows")
    if not sum(quotas.values()) <= total <= sum(capacities.values()):
        raise ValueError(f"Cannot allocate {total} rows from capacities {capacities}")
    heap = [
        (quotas[k], key(k, seed), k) for k in capacities if quotas[k] < capacities[k]
    ]
    heapq.heapify(heap)
    for _ in range(total - sum(quotas.values())):
        count, tie, group = heapq.heappop(heap)
        quotas[group] += 1
        if quotas[group] < capacities[group]:
            heapq.heappush(heap, (count + 1, tie, group))
    return quotas


def class_key(record):
    return "+".join(map(str, sorted(record["class_ids"])))


def variant(record):
    p = record["predicate"]
    if "condition" in p:
        return json.dumps(p["condition"], sort_keys=True)
    return str(p.get("region", p.get("reference_selector", p.get("op"))))


def stratified(records, count, frames, level=0, prioritize_conditions=False, *, seed):
    """Balance available class/scene/place/sequence/variant strata, then time."""
    if not 0 <= count <= len(records):
        raise ValueError(
            f"Requested {count} rows from a stratum with {len(records)} rows"
        )
    if count == len(records):
        return sorted(records, key=lambda r: r["sample_id"])
    if count == 0:
        return []
    features = (
        class_key,
        lambda r: r["scene"],
        lambda r: r["place"],
        lambda r: r["sequence"],
        variant,
    )
    if prioritize_conditions:
        features = (features[0], features[4], *features[1:4])
    if level == len(features):
        ordered = sorted(
            records,
            key=lambda r: (
                frames[r["frame_uid"]]["radar_time"],
                key(r["sample_id"], seed),
            ),
        )
        # Midpoints of equal-count time bins spread selection over the sequence.
        return [
            ordered[min(len(ordered) - 1, int((i + 0.5) * len(ordered) / count))]
            for i in range(count)
        ]
    groups = defaultdict(list)
    for r in records:
        groups[features[level](r)].append(r)
    quotas = allocate({k: len(v) for k, v in groups.items()}, count, seed=seed)
    return [
        r
        for group in sorted(groups)
        for r in stratified(
            groups[group],
            quotas[group],
            frames,
            level + 1,
            prioritize_conditions,
            seed=seed,
        )
    ]


def existence(records, count, frames, *, seed, positive_fraction):
    assert count % 2 == 0
    groups = defaultdict(list)
    for r in records:
        groups[r["answer"], r["correct_value"]].append(r)
    caps = {a: min(count // 2, len(groups[a, "存在"])) for a in "AB"}
    lower = {a: max(0, count // 2 - len(groups[a, "不存在"])) for a in "AB"}
    desired = math.floor(count * positive_fraction + 0.5)
    target = max(sum(lower.values()), min(desired, sum(caps.values())))
    pos = allocate(caps, target, lower, seed=seed)
    return [
        r
        for a in "AB"
        for label, n in [("存在", pos[a]), ("不存在", count // 2 - pos[a])]
        for r in stratified(groups[a, label], n, frames, seed=seed)
    ]


def distance_blocks(records, count, *, seed, policy):
    """Keep whole four-question blocks: exactly 25% option-only oracle accuracy."""
    assert count % 4 == 0
    groups = defaultdict(list)
    for r in records:
        revision = r["distance_choice_revision"]
        if revision["role"] == "core":
            groups[revision["group_id"]].append(r)
    assert all(
        len(v) == 4 and {r["answer"] for r in v} == set("ABCD") for v in groups.values()
    )
    assert all(
        len({json.dumps(r["options"], sort_keys=True) for r in rows}) == 1
        for rows in groups.values()
    )
    required = {
        g
        for g, rows in groups.items()
        if any(4 in r["class_ids"] or r["scene"] == "indoor" for r in rows)
    }
    if count // 4 > len(groups):
        raise ValueError(
            f"Requested {count // 4} option blocks but only {len(groups)} are available"
        )
    features, totals = {}, Counter()
    weights = policy.distance_stratum_weights
    for group, rows in groups.items():
        f = Counter()
        for r in rows:
            distance = float(r["correct_value"].split()[0])
            bucket = int(
                np.searchsorted(policy.distance_bin_edges_m, distance, side="right")
            )
            f.update(
                [
                    ("class", class_key(r)),
                    ("scene", r["scene"]),
                    ("place", r["scene"] + "/" + r["place"]),
                    ("sequence", r["sequence"]),
                    ("range", bucket),
                ]
            )
        features[group] = f
        totals.update(f)
    selected = set(groups)

    def removal_cost(group):
        return sum(
            weights[f[0]] * (math.log(totals[f] + 1) - math.log(totals[f] - n + 1))
            for f, n in features[group].items()
        )

    while len(selected) > count // 4:
        removed = min(
            selected - required or selected,
            key=lambda g: (removal_cost(g), key(g, seed)),
        )
        selected.remove(removed)
        totals.subtract(features[removed])
    return [r for g in sorted(selected) for r in groups[g]]


def distance_pairs(records, count, frames, *, seed):
    assert count % 2 == 0
    by_id = {r["sample_id"]: r for r in records}
    farthest = [r for r in records if r["predicate"]["op"] == "farthest"]
    chosen = stratified(farthest, count // 2, frames, seed=seed)
    result = []
    for far in chosen:
        near = by_id[far["paired_nearest_sample_id"]]
        assert (
            near["predicate"]["op"] == "nearest"
            and near["frame_uid"] == far["frame_uid"]
        )
        assert near["target_ids"] != far["target_ids"] and near["split"] == far["split"]
        result.extend([near, far])
    return result


def distance_referring(records, count, frames, *, seed):
    """One query per frame, followed by a balanced condition assignment.

    The assignment is a transportation LP: its constraint matrix is totally
    unimodular, so integral frame supplies and condition targets yield integral
    vertices. L1 deviations allow infeasible nominal condition quotas to relax.
    """
    by_frame = defaultdict(list)
    for r in records:
        by_frame[r["frame_uid"]].append(r)
    if len(by_frame) < count:
        raise ValueError(
            f"Requested {count} distinct frames but only {len(by_frame)} are available"
        )
    representatives, options = [], {}
    for uid, rows in sorted(by_frame.items()):
        # Prefer the scarce pedestrian class when both classes share a frame.
        preferred = [r for r in rows if r["class_ids"] == [4]] or rows
        options[uid] = {
            json.dumps(r["predicate"]["condition"], sort_keys=True): r
            for r in preferred
        }
    availability = Counter(c for choices in options.values() for c in choices)
    for choices in options.values():
        condition = min(
            choices,
            key=lambda c: (
                availability[c],
                json.loads(c)["op"] != "range",
                key(c, seed),
            ),
        )
        representatives.append(choices[condition])
    # Keep frames supporting scarce far-distance intervals before optimizing
    # their eventual question assignment; otherwise time-only sampling loses them.
    chosen = stratified(
        representatives, count, frames, prioritize_conditions=True, seed=seed
    )
    conditions = sorted({c for r in chosen for c in options[r["frame_uid"]]})
    capacities = {
        c: sum(c in options[r["frame_uid"]] for r in chosen) for c in conditions
    }
    targets = allocate(capacities, count, seed=seed)
    lookup = {c: j for j, c in enumerate(conditions)}
    edges = [
        (i, c, r)
        for i, frame in enumerate(chosen)
        for c, r in sorted(options[frame["frame_uid"]].items())
    ]
    ne, nc = len(edges), len(conditions)
    rr, cc, vv = [], [], []
    for j, (i, c, _) in enumerate(edges):
        rr.extend([i, count + lookup[c]])
        cc.extend([j, j])
        vv.extend([1.0, 1.0])
    for j in range(nc):
        rr.extend([count + j, count + j])
        cc.extend([ne + j, ne + nc + j])
        vv.extend([-1.0, 1.0])
    matrix = coo_matrix((vv, (rr, cc)), shape=(count + nc, ne + 2 * nc)).tocsr()
    costs = np.r_[
        [int(key(r["sample_id"], seed)[:8], 16) / 2**32 * 1e-5 for _, _, r in edges],
        np.ones(2 * nc),
    ]
    rhs = np.r_[np.ones(count), [targets[c] for c in conditions]]
    result = linprog(costs, A_eq=matrix, b_eq=rhs, bounds=(0, None), method="highs-ds")
    if not result.success:
        raise RuntimeError("Distance-condition assignment failed: " + result.message)
    assert np.max(abs(result.x[:ne] - np.round(result.x[:ne]))) < 1e-7
    selected = [r for j, (_, _, r) in enumerate(edges) if result.x[j] > 0.5]
    assert len(selected) == count and len({r["frame_uid"] for r in selected}) == count
    return selected


def select(records, frames, sampling):
    quotas = sampling.quotas()
    seed = sampling.seed
    groups = defaultdict(list)
    for r in records:
        if r["subtask"] in TASKS:
            groups[r["split"], r["subtask"]].append(r)
    selected = []
    for split in ("train", "test", "benchmark"):
        for task in TASKS:
            rows = groups[split, task]
            n = len(rows) if split == "test" else quotas[split]
            if len(rows) < n:
                raise ValueError(f"{split}/{task} needs {n} rows, found {len(rows)}")
            if split == "test":
                chosen = rows
            elif task == "existence":
                chosen = existence(
                    rows,
                    n,
                    frames,
                    seed=seed,
                    positive_fraction=sampling.sampling_policy.existence_positive_fraction,
                )
            elif task == "direction_qa":
                assert n % 4 == 0
                chosen = [
                    r
                    for a in "ABCD"
                    for r in stratified(
                        [r for r in rows if r["answer"] == a], n // 4, frames, seed=seed
                    )
                ]
            elif task == "distance_qa":
                chosen = distance_blocks(
                    rows, n, seed=seed, policy=sampling.sampling_policy
                )
            elif task == "distance_referring":
                chosen = distance_referring(rows, n, frames, seed=seed)
            elif task == "distance_reasoning":
                chosen = distance_pairs(rows, n, frames, seed=seed)
            else:
                chosen = stratified(rows, n, frames, seed=seed)
            assert len(chosen) == (len(rows) if split == "test" else n)
            assert len({r["sample_id"] for r in chosen}) == len(chosen)
            selected.extend(chosen)
    assert len(selected) == len({r["sample_id"] for r in selected})
    return {r["sample_id"] for r in selected}


def audit(records, frames):
    result = {}
    groups = defaultdict(list)
    for r in records:
        groups[r["split"] + "/" + r["subtask"]].append(r)
    for name, rows in sorted(groups.items()):
        counts = Counter(r["frame_uid"] for r in rows)
        sequences = defaultdict(list)
        for uid in counts:
            f = frames[uid]
            sequences[f["sequence"]].append(f["radar_time"])
        gaps = [
            b - a
            for times in sequences.values()
            for a, b in zip(sorted(times), sorted(times)[1:])
        ]
        result[name] = {
            "instructions": len(rows),
            "unique_frames": len(counts),
            "max_queries_per_frame": max(counts.values()),
            "classes": dict(Counter(class_key(r) for r in rows)),
            "scenes": dict(Counter(r["scene"] for r in rows)),
            "places": dict(Counter(r["scene"] + "/" + r["place"] for r in rows)),
            "sequences": dict(Counter(r["sequence"] for r in rows)),
            "variants": dict(Counter(variant(r) for r in rows)),
            "operators": dict(Counter(r["predicate"]["op"] for r in rows)),
            "answer_letters": dict(
                Counter(r["answer"] for r in rows if r["task"] == "radar_qa")
            ),
            "existence_truth": dict(
                Counter(r["correct_value"] for r in rows if r["subtask"] == "existence")
            ),
            "distance_conditions": dict(
                Counter(
                    json.dumps(r["predicate"]["condition"], sort_keys=True)
                    for r in rows
                    if r["subtask"] == "distance_referring"
                )
            ),
            "median_within_sequence_frame_gap_s": float(np.median(gaps))
            if gaps
            else None,
        }
    return result
