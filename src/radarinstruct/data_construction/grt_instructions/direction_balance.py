"""Balanced four-choice direction blocks with unique, temporally spread frames."""

from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import coo_matrix

from .choice_repair import digest

REVISION = "direction-expanded-balanced-v3"


def allocate(capacities, total):
    quotas = dict.fromkeys(capacities, 0)
    if sum(capacities.values()) < total:
        raise ValueError(f"Insufficient quartet capacity: {capacities}; need {total}")
    for _ in range(total):
        g = min(
            (g for g in capacities if quotas[g] < capacities[g]),
            key=lambda g: (quotas[g], g),
        )
        quotas[g] += 1
    return quotas


def select_quartets(
    candidates,
    target,
    current_uids=(),
    *,
    bucket_seconds,
    seed,
    new_frame_cost,
    region_deviation_cost,
    seeded_order_cost,
    time_limit=None,
):
    """Jointly assign frames and integer quartet counts, without replacement.

    Each time bucket contributes at most one frame. Integer quartet variables
    enforce identical region/options and one truth per option. The remaining
    frame assignment is a capacitated bipartite flow and is solved separately
    to recover an integral assignment after the mixed-integer master problem.
    """
    if not np.isfinite(bucket_seconds) or bucket_seconds <= 0:
        raise ValueError("bucket_seconds must be positive")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    costs = (new_frame_cost, region_deviation_cost, seeded_order_cost)
    if any(not np.isfinite(cost) or cost < 0 for cost in costs):
        raise ValueError("Selection costs must be finite and nonnegative")
    assert target % 4 == 0 and candidates
    current_uids = set(current_uids)
    representatives = {}
    for r in candidates:
        bucket = r["sequence"], int(np.floor(r["radar_time"] / bucket_seconds))
        label = r["predicate"]["region"], r["correct_value"]
        k = bucket, label
        score = (
            new_frame_cost if r["frame_uid"] not in current_uids else 0,
            -r.get("dominant_margin", 0),
            digest([seed, r["frame_uid"], label]),
        )
        if k not in representatives or score < representatives[k][0]:
            representatives[k] = score, r
    bins = sorted({k[0] for k in representatives})
    labels = sorted({k[1] for k in representatives})
    bi, li = {k: i for i, k in enumerate(bins)}, {k: i for i, k in enumerate(labels)}
    edges = sorted(representatives)
    edge_rows = [representatives[k][1] for k in edges]
    capacities = Counter(label for _, label in edges)
    byregion = defaultdict(list)
    for g, label in labels:
        byregion[g].append(label)
    groups = [
        (g, cs)
        for g, values in sorted(byregion.items())
        for cs in combinations(sorted(values), 4)
    ]
    assert groups
    group_caps = {}
    for g, values in byregion.items():
        cs = list(combinations(sorted(values), 4))
        if not cs:
            group_caps[g] = 0
            continue
        a = np.array(
            [[int(label in item) for item in cs] for label in sorted(values)], float
        )
        result = milp(
            c=-np.ones(len(cs)),
            integrality=np.ones(len(cs)),
            bounds=Bounds(0, np.inf),
            constraints=LinearConstraint(
                a, 0, [capacities[g, label] for label in sorted(values)]
            ),
        )
        assert result.success
        group_caps[g] = int(round(-result.fun))
    desired = allocate(group_caps, target // 4)
    regions = sorted(byregion)
    ri = {g: i for i, g in enumerate(regions)}
    nx, ny, nr = len(groups), len(edges), len(regions)
    nb, nl = len(bins), len(labels)
    rr, cc, vv = [], [], []
    for j, (g, cs) in enumerate(groups):
        for label in cs:
            rr.append(nb + li[g, label])
            cc.append(j)
            vv.append(-1.0)
        rr.extend([nb + nl, nb + nl + 1 + ri[g]])
        cc.extend([j, j])
        vv.extend([1.0, 1.0])
    for j, (bucket, label) in enumerate(edges):
        rr.extend([bi[bucket], nb + li[label]])
        cc.extend([nx + j, nx + j])
        vv.extend([1.0, 1.0])
    for g in regions:
        j = ri[g]
        rr.extend([nb + nl + 1 + j] * 2)
        cc.extend([nx + ny + j, nx + ny + nr + j])
        vv.extend([1.0, -1.0])
    matrix = coo_matrix(
        (vv, (rr, cc)), shape=(nb + nl + 1 + nr, nx + ny + 2 * nr)
    ).tocsc()
    lower = np.r_[
        np.full(nb, -np.inf), np.zeros(nl), target // 4, [desired[g] for g in regions]
    ]
    upper = np.r_[np.ones(nb), lower[nb:]]
    edge_cost = np.array(
        [
            (new_frame_cost if r["frame_uid"] not in current_uids else 0.0)
            + int(
                digest([seed, "frame-cost", r["frame_uid"], r["predicate"]["region"]])[
                    :12
                ],
                16,
            )
            / 16**12
            * seeded_order_cost
            for r in edge_rows
        ]
    )
    objective = np.r_[np.zeros(nx), edge_cost, np.full(2 * nr, region_deviation_cost)]
    bounds = Bounds(
        np.zeros(nx + ny + 2 * nr),
        np.r_[np.full(nx, target // 4), np.ones(ny), np.full(2 * nr, target // 4)],
    )
    master = milp(
        c=objective,
        integrality=np.r_[np.ones(nx), np.zeros(ny + 2 * nr)],
        bounds=bounds,
        constraints=LinearConstraint(matrix, lower, upper),
        options={
            "mip_rel_gap": 0.01,
            **({"time_limit": time_limit} if time_limit is not None else {}),
        },
    )
    if master.x is None:
        raise ValueError(f"Unique time-bucket assignment infeasible: {master.message}")
    quotas = np.rint(master.x[:nx]).astype(int)
    assert abs(master.x[:nx] - quotas).max() < 1e-5 and quotas.sum() == target // 4
    demand = np.zeros(nl)
    for n, (g, cs) in zip(quotas, groups):
        for label in cs:
            demand[li[g, label]] += n
    eq = coo_matrix(
        (np.ones(ny), ([li[label] for _, label in edges], np.arange(ny))),
        shape=(nl, ny),
    ).tocsr()
    ub = coo_matrix(
        (np.ones(ny), ([bi[bucket] for bucket, _ in edges], np.arange(ny))),
        shape=(nb, ny),
    ).tocsr()
    flow = linprog(
        c=edge_cost,
        A_eq=eq,
        b_eq=demand,
        A_ub=ub,
        b_ub=np.ones(nb),
        bounds=(0, 1),
        method="highs",
    )
    assert flow.success and abs(flow.x - np.rint(flow.x)).max() < 1e-5
    picked = [r for r, value in zip(edge_rows, flow.x) if value > 0.5]
    assert len(picked) == target and len({r["frame_uid"] for r in picked}) == target
    queues = defaultdict(list)
    for r in picked:
        queues[r["predicate"]["region"], r["correct_value"]].append(r)
    for q in queues.values():
        q.sort(key=lambda r: digest([seed, "group-order", r["frame_uid"]]))
    positions, output = Counter(), []
    for n, (g, cs) in zip(quotas, groups):
        for _ in range(n):
            members = []
            for label in cs:
                k = g, label
                members.append(queues[k][positions[k]])
                positions[k] += 1
            group_id = digest([REVISION, g, sorted(r["frame_uid"] for r in members)])[
                :24
            ]
            values = sorted(cs, key=lambda label: digest([group_id, label]))
            for source in members:
                r = dict(source)
                predicate = r["predicate"]
                r.update(
                    sample_id=digest([REVISION, r["frame_uid"], predicate])[:24],
                    options=[{"key": k, "text": v} for k, v in zip("ABCD", values)],
                    answer="ABCD"[values.index(r["correct_value"])],
                    correct_option="ABCD"[values.index(r["correct_value"])],
                    answer_value=r["correct_value"],
                    answer_semantic=r["correct_value"],
                    distractors=[v for v in values if v != r["correct_value"]],
                )
                r["question"] = (
                    r["question"].replace("\\n", "\n").split("\n")[0]
                    + "\n"
                    + " ".join(f"{k}. {v}" for k, v in zip("ABCD", values))
                    + "\n请只回答选项字母。"
                )
                r["direction_choice_group"] = {
                    "revision": REVISION,
                    "group_id": group_id,
                    "region": g,
                    "method": "same-region-identical-ordered-options-balanced-quartet",
                }
                output.append(r)
    report = {
        "target": target,
        "selected": len(output),
        "quartets": target // 4,
        "candidate_rows": len(candidates),
        "unique_candidate_bins": nb,
        "time_bucket_seconds": bucket_seconds,
        "integer_solver_status": int(master.status),
        "region_upper_capacity_quartets": group_caps,
        "desired_region_quartets": desired,
        "actual_region_questions": dict(
            Counter(r["predicate"]["region"] for r in output)
        ),
        "new_frames": sum(r["frame_uid"] not in current_uids for r in output),
    }
    return output, report


def verify_text_balance(records):
    groups, prompts = defaultdict(list), defaultdict(Counter)
    for r in records:
        assert len(r["options"]) == 4
        assert (
            next(o["text"] for o in r["options"] if o["key"] == r["answer"])
            == r["correct_value"]
        )
        groups[r["direction_choice_group"]["group_id"]].append(r)
        prompts[r["question"]][r["answer"]] += 1
    for rows in groups.values():
        assert len(rows) == 4 and len({r["frame_uid"] for r in rows}) == 4
        assert len({r["question"] for r in rows}) == 1
        assert Counter(r["answer"] for r in rows) == dict.fromkeys("ABCD", 1)
    assert all(len(c) == 4 and len(set(c.values())) == 1 for c in prompts.values())
    assert sum(max(c.values()) for c in prompts.values()) / len(records) == 0.25
    return {
        "questions": len(records),
        "quartets": len(groups),
        "identical_text_keys": len(prompts),
        "full_prompt_text_only_ceiling": 0.25,
        "letters": dict(Counter(r["answer"] for r in records)),
    }
