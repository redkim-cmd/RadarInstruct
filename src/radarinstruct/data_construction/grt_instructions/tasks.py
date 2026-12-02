"""Eleven executable, fact-grounded tasks. GRT predictions never become targets."""

from itertools import combinations
import hashlib
import json
import math
import numpy as np

CLASSES = [
    "ceiling",
    "flat",
    "nature",
    "object",
    "person",
    "sky",
    "structure",
    "vehicle",
]
NAMES = ["顶面", "地面", "植被", "其他物体", "行人", "天空", "建筑结构", "车辆"]
GRID = ["左上", "上中", "右上", "左中", "正中", "右中", "左下", "下中", "右下"]
TASKS = [
    "existence",
    "direction_qa",
    "distance_qa",
    "semantic_single",
    "semantic_multi",
    "direction_referring",
    "distance_referring",
    "distance_reasoning",
    "multi_condition_referring",
    "spatial_reasoning",
    "multi_target_reasoning",
]
FAMILIES = dict(
    zip(
        TASKS,
        ["radar_qa"] * 3
        + ["semantic_segmentation"] * 2
        + ["referring_segmentation"] * 4
        + ["reasoning_segmentation"] * 2,
    )
)


def stable(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        ).encode()
    ).hexdigest()


def binary_quality(prediction, reference):
    tp = int(np.count_nonzero(prediction & reference))
    p = int(prediction.sum())
    r = int(reference.sum())
    return {
        "iou": tp / (p + r - tp) if p + r - tp else None,
        "precision": tp / p if p else None,
        "recall": tp / r if r else None,
    }


def passes(scores):
    return all(
        scores[k] is not None and scores[k] >= v
        for k, v in [("iou", 0.7), ("precision", 0.8), ("recall", 0.8)]
    )


def grid_region(mask, g):
    edges = [0, 53, 107, 160]
    y, x = divmod(g, 3)
    return mask[edges[y] : edges[y + 1], edges[x] : edges[x + 1]]


def direction(centroid, buffer=0.025):
    if any(abs(c - b) < buffer for c in centroid for b in [1 / 3, 2 / 3]):
        return None
    return min(2, int(centroid[1] * 3)) * 3 + min(2, int(centroid[0] * 3))


def interval(value, condition, margin=0.3):
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    lo, hi = value - margin, value + margin
    if condition["op"] == "range":
        a, b = condition["lower"], condition["upper"]
        if lo > a and hi < b:
            return True
        if hi < a or lo > b:
            return False
    if condition["op"] == "lt":
        if hi < condition["threshold"]:
            return True
        if lo > condition["threshold"]:
            return False
    return None


def condition_text(c):
    return (
        f"距离雷达 {c['lower']:g}～{c['upper']:g} 米"
        if c["op"] == "range"
        else f"距离雷达小于 {c['threshold']:g} 米"
    )


def numeric_ready(objects, facts, cfg):
    gap = facts.get("sync", {}).get("lidar_gap_ms")
    sync_ok = gap is not None and abs(gap) <= cfg["max_distance_sync_ms"]
    if cfg.get("separate_instance_distance_eligibility"):
        camera_gap = facts.get("sync", {}).get("camera_lidar_gap_ms")
        sync_ok = (
            sync_ok
            and camera_gap is not None
            and abs(camera_gap) <= cfg["max_distance_sync_ms"]
        )
    return bool(
        objects
        and sync_ok
        and all(
            o.get("distance_eligible")
            if cfg.get("separate_instance_distance_eligibility")
            else o.get("eligible_target")
            for o in objects
        )
        and all(
            o.get("distance_valid")
            and o.get("points", 0) > 20
            and o.get("distance_m") is not None
            and math.isfinite(o["distance_m"])
            and o["distance_m"] > 0
            for o in objects
        )
    )


def nearest_unique(objects, cfg):
    ordered = sorted(objects, key=lambda o: o["distance_m"])
    return (
        ordered[0]
        if len(ordered) >= 2
        and ordered[1]["distance_m"] - ordered[0]["distance_m"]
        > cfg["distance_min_separation_m"]
        else None
    )


def spatial_anchors(objects, word, cfg):
    """Identify a target from image position, independently of every peer's range."""
    if len(objects) == 1:
        return [(objects[0], "唯一的" + word, "unique")]
    anchors = []
    for side, which, selector in [
        ("最左侧", min, "leftmost"),
        ("最右侧", max, "rightmost"),
    ]:
        obj = which(objects, key=lambda o: o["centroid_uv"][0])
        if (
            min(
                abs(o["centroid_uv"][0] - obj["centroid_uv"][0])
                for o in objects
                if o is not obj
            )
            > cfg["relation_buffer"]
        ):
            anchors.append((obj, side + word, selector))
    regions = [direction(o["centroid_uv"], cfg["direction_buffer"]) for o in objects]
    if all(g is not None for g in regions):
        for g in sorted(set(regions)):
            peers = [o for o, r in zip(objects, regions) if r == g]
            if len(peers) == 1:
                anchors.append(
                    (peers[0], GRID[g] + "区域唯一的" + word, "grid_" + str(g))
                )
    return anchors


def generate(semantic, prediction, eligible, facts, masks, cfg):
    """Yield predicates and reference masks; no unverified component-as-instance shortcut."""
    counts = np.bincount(semantic.ravel(), minlength=8)
    predcounts = np.bincount(prediction.ravel(), minlength=8)
    good = [
        c
        for c in range(8)
        if c != 3 and eligible[c] and counts[c] >= cfg["min_class_pixels"]
    ]
    result = []
    separate = cfg.get("separate_instance_distance_eligibility", False)
    lookup = {o["instance_id"]: o for o in (facts or {}).get("instances", [])}

    def add(
        subtask,
        question,
        answer,
        predicate,
        mask=None,
        classes=(),
        targets=(),
        refs=(),
        numeric=False,
        correct=None,
        distractors=None,
    ):
        if mask is not None and (mask.shape != (160, 160) or not mask.any()):
            return
        if separate and any(
            not lookup[i].get("segmentation_valid", False) for i in [*targets, *refs]
        ):
            return
        result.append(
            {
                "subtask": subtask,
                "task": FAMILIES[subtask],
                "question": question,
                "answer": answer,
                "predicate": predicate,
                "class_ids": list(classes),
                "target_ids": list(targets),
                "reference_ids": list(refs),
                "requires_distance": numeric,
                "correct_value": correct,
                "distractors": distractors,
                "_mask": mask,
                "stratum": ":".join(map(str, classes))
                + ":"
                + str(predicate.get("region", predicate.get("op", ""))),
                "answer_semantic": correct
                if correct is not None
                else "+".join(map(str, classes)),
                **({"balance_sequences": True} if cfg.get("balance_sequences") else {}),
            }
        )

    for c in range(8):
        if c == 3:
            continue
        positive = c in good
        if not positive and not (counts[c] == 0 and predcounts[c] == 0):
            continue
        correct = "存在" if positive else "不存在"
        add(
            "existence",
            f"当前观测视野中是否存在{NAMES[c]}区域？",
            "",
            {"op": "exists", "class_id": c, "present": positive},
            classes=[c],
            correct=correct,
            distractors=["不存在" if positive else "存在"],
        )
    for g in range(9):
        truth = grid_region(semantic, g)
        pred = grid_region(prediction, g)
        cc = np.bincount(truth.ravel(), minlength=8)
        order = np.argsort(-cc)
        c = int(order[0])
        if (
            c not in good
            or cc[c] / truth.size < cfg["dominant_share"]
            or (cc[c] - cc[order[1]]) / truth.size < cfg["dominant_margin"]
        ):
            continue
        if not passes(binary_quality(pred == c, truth == c)):
            continue
        # Select the final three distractors only after sample_id is known.
        # Fixing them by region and truth exposes a reusable answer lookup.
        other = [x for x in range(8) if x not in [c, 3]]
        add(
            "direction_qa",
            f"当前观测视野的{GRID[g]}区域主要是什么类别？",
            "",
            {"op": "dominant_class", "region": g, "class_id": c},
            classes=[c],
            correct=NAMES[c],
            distractors=[NAMES[x] for x in other],
        )
    for c in good:
        add(
            "semantic_single",
            f"请分割当前观测视野中的所有{NAMES[c]}区域。",
            f"已标记所有{NAMES[c]}区域。<SEG>",
            {"op": "semantic", "classes": [c]},
            semantic == c,
            [c],
        )
    pairs = list(combinations(good, 2)) + list(combinations(good, 3))
    pairs.sort(key=lambda cs: stable([cfg["seed"], cs]))
    semantic_cap = cfg["max_semantic_combinations"]
    for cs in pairs[: semantic_cap or None]:
        mask = np.isin(semantic, cs)
        if mask.mean() > 0.95:
            continue
        words = "和".join(NAMES[c] for c in cs)
        add(
            "semantic_multi",
            f"请标记当前观测视野中的所有{words}区域。",
            f"已标记所有{words}区域。<SEG>",
            {"op": "semantic", "classes": list(cs)},
            mask,
            cs,
        )
    if not facts:
        return result
    objects = facts.get("instances", [])
    complete = facts.get("instance_inventory_complete", {})
    peers = {c: [o for o in objects if o["class_id"] == c] for c in [4, 7]}
    # Include every known instance when testing completeness. Filtering bad peers out
    # would incorrectly make unique/nearest/"all" questions appear well determined.
    valid = {
        c: bool(
            c in good
            and complete.get(str(c), False)
            and peers[c]
            and all(
                o["instance_id"] in masks
                and (
                    separate
                    or (
                        o.get("eligible_target")
                        and o.get("area_pixels", 0) >= cfg["min_instance_pixels"]
                    )
                )
                for o in peers[c]
            )
        )
        for c in [4, 7]
    }

    def union(selected):
        return (
            np.logical_or.reduce(
                [masks[o["instance_id"]].astype(bool) for o in selected]
            )
            if selected
            else None
        )

    def ids(selected):
        return [o["instance_id"] for o in selected]

    conditions = [
        {"op": "range", "lower": a, "upper": b}
        for a, b in [(0, 3), (3, 5), (5, 10), (10, 15), (15, 20)]
    ]
    conditions += [{"op": "lt", "threshold": v} for v in [3, 5, 10, 15, 20]]
    for c in [4, 7]:
        if not valid[c]:
            continue
        ps = peers[c]
        word = NAMES[c]
        for g in range(9):
            if separate and any(
                direction(o["centroid_uv"], cfg["direction_buffer"]) is None for o in ps
            ):
                continue
            selected = [
                o
                for o in ps
                if direction(o["centroid_uv"], cfg["direction_buffer"]) == g
            ]
            if not selected:
                continue
            q = f"请标记当前观测视野{GRID[g]}区域的所有{word}。"
            add(
                "direction_referring",
                q,
                f"已标记{GRID[g]}区域的所有{word}。<SEG>",
                {"op": "instance_direction", "class_id": c, "region": g},
                union(selected),
                [c],
                ids(selected),
            )
        if separate:
            # A uniquely identified leftmost/grid target can have a reliable
            # distance even when another known instance has no LiDAR return.
            # One selected instruction per frame prevents template inflation.
            for o, description, selector in spatial_anchors(ps, word, cfg):
                if not numeric_ready([o], facts, cfg):
                    continue
                d = round(o["distance_m"], 1)
                values = sorted(
                    {
                        round(max(0.1, d + offset), 1)
                        for offset in [-4.7, -2.3, 2.1, 4.9, 7.3]
                        if abs(max(0.1, d + offset) - d) > 1.0
                    },
                    key=lambda x: stable([o["instance_id"], x]),
                )[:3]
                if len(values) == 3:
                    add(
                        "distance_qa",
                        f"当前观测视野中{description}距离雷达大约多少米？",
                        "",
                        {
                            "op": "identified_distance",
                            "class_id": c,
                            "instance_id": o["instance_id"],
                            "reference_selector": selector,
                            "distance_m": o["distance_m"],
                        },
                        classes=[c],
                        targets=[o["instance_id"]],
                        numeric=True,
                        correct=f"{d:.1f} m",
                        distractors=[f"{v:.1f} m" for v in values],
                    )
        if not numeric_ready(ps, facts, cfg):
            continue
        if len(ps) == 1 and not separate:
            o = ps[0]
            d = round(o["distance_m"], 1)
            # Use distinct alternatives safely outside the provisional 0.3m boundary margin.
            values = sorted(
                {
                    round(max(0.1, d + offset), 1)
                    for offset in [-4.7, -2.3, 2.1, 4.9, 7.3]
                    if abs(max(0.1, d + offset) - d) > 1.0
                },
                key=lambda x: stable([o["instance_id"], x]),
            )[:3]
            if len(values) == 3:
                add(
                    "distance_qa",
                    f"当前观测视野中唯一的{word}距离雷达大约多少米？",
                    "",
                    {
                        "op": "unique_distance",
                        "class_id": c,
                        "instance_id": o["instance_id"],
                        "distance_m": o["distance_m"],
                    },
                    classes=[c],
                    targets=ids(ps),
                    numeric=True,
                    correct=f"{d:.1f} m",
                    distractors=[f"{v:.1f} m" for v in values],
                )
        for cond in conditions:
            states = [
                interval(o["distance_m"], cond, cfg["distance_boundary_margin_m"])
                for o in ps
            ]
            if any(x is None for x in states):
                continue
            selected = [o for o, yes in zip(ps, states) if yes]
            if not selected:
                continue
            text = condition_text(cond)
            add(
                "distance_referring",
                f"请标记当前观测视野中{text}的所有{word}。",
                f"已标记{text}的所有{word}。<SEG>",
                {"op": "instance_distance", "class_id": c, "condition": cond},
                union(selected),
                [c],
                ids(selected),
                numeric=True,
            )
            for side in ["left", "right"]:
                boundary = 1 / 3 if side == "left" else 2 / 3
                if separate and any(
                    abs(o["centroid_uv"][0] - boundary) <= cfg["direction_buffer"]
                    for o in selected
                ):
                    continue
                spatial = (
                    [
                        o
                        for o in ps
                        if o["centroid_uv"][0] < 1 / 3 - cfg["direction_buffer"]
                    ]
                    if side == "left"
                    else [
                        o
                        for o in ps
                        if o["centroid_uv"][0] > 2 / 3 + cfg["direction_buffer"]
                    ]
                )
                chosen = [o for o in selected if o in spatial]
                # Both conditions must change the answer; avoid disguised one-clause questions.
                if (
                    not chosen
                    or set(ids(chosen)) == set(ids(selected))
                    or set(ids(chosen)) == set(ids(spatial))
                ):
                    continue
                label = "左侧" if side == "left" else "右侧"
                add(
                    "multi_condition_referring",
                    f"请标记位于当前观测视野{label}且{text}的所有{word}。",
                    f"已标记同时位于{label}且{text}的所有{word}。<SEG>",
                    {
                        "op": "direction_and_distance",
                        "class_id": c,
                        "side": side,
                        "condition": cond,
                    },
                    union(chosen),
                    [c],
                    ids(chosen),
                    numeric=True,
                )
        chosen = nearest_unique(ps, cfg)
        if chosen:
            add(
                "distance_reasoning",
                f"请找出当前观测视野所有{word}中距离雷达最近的一个，并标记其位置。",
                f"已标记最近的{word}，距离约{chosen['distance_m']:.1f}米。<SEG>",
                {
                    "op": "nearest",
                    "class_id": c,
                    "minimum_separation_m": cfg["distance_min_separation_m"],
                },
                union([chosen]),
                [c],
                ids([chosen]),
                numeric=True,
            )
    if not cfg.get("extended_relations", True):
        return result
    all_good = [o for c in [4, 7] if valid[c] for o in peers[c]]
    relation_cap = cfg["max_relation_instances"]
    if relation_cap and len(all_good) > relation_cap:
        return result
    for ac in [4, 7]:
        if not valid[ac]:
            continue
        ps = peers[ac]
        anchors = []
        if len(ps) == 1:
            anchors.append((ps[0], f"唯一的{NAMES[ac]}", False, "unique"))
        else:
            for side, which in [("最左侧", min), ("最右侧", max)]:
                anchor = which(ps, key=lambda o: o["centroid_uv"][0])
                rest = [o for o in ps if o is not anchor]
                if (
                    min(
                        abs(o["centroid_uv"][0] - anchor["centroid_uv"][0])
                        for o in rest
                    )
                    > cfg["relation_buffer"]
                ):
                    anchors.append(
                        (
                            anchor,
                            side + NAMES[ac],
                            False,
                            "leftmost" if which is min else "rightmost",
                        )
                    )
            if numeric_ready(ps, facts, cfg):
                anchor = nearest_unique(ps, cfg)
                if anchor:
                    anchors.append(
                        (anchor, "距离雷达最近的" + NAMES[ac], True, "nearest")
                    )
        if separate:
            for obj, description, selector in spatial_anchors(ps, NAMES[ac], cfg):
                if selector.startswith("grid_"):
                    anchors.append((obj, description, False, selector))
        for anchor, description, is_numeric, selector in anchors:
            for c in [4, 7]:
                if not valid[c]:
                    continue
                for side in ["left", "right"]:
                    sign = -1 if side == "left" else 1
                    if separate and any(
                        o["instance_id"] != anchor["instance_id"]
                        and abs(o["centroid_uv"][0] - anchor["centroid_uv"][0])
                        <= cfg["relation_buffer"]
                        for o in peers[c]
                    ):
                        continue
                    selected = [
                        o
                        for o in peers[c]
                        if o["instance_id"] != anchor["instance_id"]
                        and sign * (o["centroid_uv"][0] - anchor["centroid_uv"][0])
                        > cfg["relation_buffer"]
                    ]
                    if not selected:
                        continue
                    text = "左侧" if side == "left" else "右侧"
                    add(
                        "spatial_reasoning",
                        f"请找出当前观测视野中{description}{text}的所有{NAMES[c]}，并标记其位置。",
                        f"已标记该参考目标{text}的所有{NAMES[c]}。<SEG>",
                        {
                            "op": "relative",
                            "class_id": c,
                            "reference_class": ac,
                            "reference_selector": selector,
                            "side": side,
                        },
                        union(selected),
                        [c, ac],
                        ids(selected),
                        [anchor["instance_id"]],
                        is_numeric,
                    )
        if len(ps) < 2:
            continue
        ordered = sorted(ps, key=lambda o: o["centroid_uv"][0])
        left, right = ordered[0], ordered[-1]
        # Both extreme descriptions must identify a unique anchor.
        if (
            ordered[1]["centroid_uv"][0] - left["centroid_uv"][0]
            <= cfg["relation_buffer"]
            or right["centroid_uv"][0] - ordered[-2]["centroid_uv"][0]
            <= cfg["relation_buffer"]
        ):
            continue
        a = np.array(left["centroid_uv"])
        b = np.array(right["centroid_uv"])
        ab = b - a
        norm = float(ab @ ab)
        if norm <= 0.04:
            continue
        for c in [4, 7]:
            if not valid[c]:
                continue
            selected = []
            for o in peers[c]:
                if o["instance_id"] in [left["instance_id"], right["instance_id"]]:
                    continue
                p = np.array(o["centroid_uv"])
                t = float((p - a) @ ab / norm)
                distance = float(np.linalg.norm(p - (a + t * ab)))
                if 0.025 < t < 0.975 and distance < cfg["between_max_distance"]:
                    selected.append(o)
            if selected:
                add(
                    "multi_target_reasoning",
                    f"请找出当前观测视野中最左侧{NAMES[ac]}与最右侧{NAMES[ac]}之间的所有{NAMES[c]}，并标记其位置。",
                    f"已标记两指定参考目标之间的所有{NAMES[c]}。<SEG>",
                    {
                        "op": "between_extremes",
                        "class_id": c,
                        "reference_class": ac,
                        "endpoint_margin": 0.025,
                        "max_line_distance": cfg["between_max_distance"],
                    },
                    union(selected),
                    [c, ac],
                    ids(selected),
                    [left["instance_id"], right["instance_id"]],
                )
    return result


def multiple_choice(record, index, seed):
    distractors = record["distractors"] or []
    if record.get("subtask") == "direction_qa":
        distractors = sorted(
            (
                NAMES[c]
                for c in range(8)
                if c != 3 and NAMES[c] != record["correct_value"]
            ),
            key=lambda v: stable(
                [seed, "per-sample-direction", record["sample_id"], v]
            ),
        )[:3]
    options = [record["correct_value"], *distractors]
    if len(options) not in [2, 4] or len(set(options)) != len(options):
        raise ValueError("Invalid or ambiguous choices")
    others = sorted(options[1:], key=lambda x: stable([seed, record["sample_id"], x]))
    correct = index % len(options)
    others.insert(correct, options[0])
    letters = "ABCD"[: len(options)]
    result = {
        **record,
        "distractors": list(distractors),
        "options": [{"key": k, "text": v} for k, v in zip(letters, others)],
        "correct_option": letters[correct],
        "answer": letters[correct],
        "answer_value": options[0],
    }
    result["question"] = (
        record["question"]
        + "\n"
        + " ".join(f"{k}. {v}" for k, v in zip(letters, others))
        + "\n请只回答选项字母。"
    )
    return result
