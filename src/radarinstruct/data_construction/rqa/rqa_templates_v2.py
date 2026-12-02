"""Executable predicates and 20 candidate template families; velocity templates removed. No language model is used."""

import hashlib
import itertools
import math

import numpy as np

from .common import DIRECTIONS

RELATIONS = {
    "left": ("左方", -1, 0),
    "right": ("右方", 1, 0),
    "up": ("上方", 0, -1),
    "down": ("下方", 0, 1),
    "left_up": ("左上方", -1, -1),
    "right_up": ("右上方", 1, -1),
    "left_down": ("左下方", -1, 1),
    "right_down": ("右下方", 1, 1),
}
GRID_LOCATIONS = [
    "左上角",
    "上方中间",
    "右上角",
    "左侧中间",
    "中央",
    "右侧中间",
    "左下角",
    "下方中间",
    "右下角",
]
NATURAL_RELATIONS = {
    "left": "左侧",
    "right": "右侧",
    "up": "上方",
    "down": "下方",
    "left_up": "左上方",
    "right_up": "右上方",
    "left_down": "左下方",
    "right_down": "右下方",
}


def segmentation_class_ids(cfg):
    """Class 3 is retained in source maps but excluded from segmentation tasks."""
    return set(cfg.get("segmentation_class_ids", [0, 1, 2, 4, 5, 6, 7])) - {3}


def segmentation_allowed(candidate, cfg):
    if candidate["task"] == "radar_qa":
        return True
    p = candidate["predicate"]
    ids = p.get("class_ids", [p["class_id"]] if "class_id" in p else [])
    return set(ids) <= segmentation_class_ids(cfg)


def reference_predicate(anchor, facts=None, cfg=None):
    if facts is not None:
        base = {"op": "instances", "class_id": anchor["class_id"]}
        peers = execute(base, facts, cfg)
        if len(peers) == 1:
            return base
        for axis, which in [(0, "min"), (0, "max"), (1, "min"), (1, "max")]:
            p = {
                "op": "extreme",
                "base": base,
                "field": "centroid",
                "axis": axis,
                "which": which,
                "min_gap": cfg["relation_buffer"],
            }
            if [o["instance_id"] for o in execute(p, facts, cfg)] == [
                anchor["instance_id"]
            ]:
                return p
    return {
        "op": "instances",
        "class_id": anchor["class_id"],
        "direction": anchor["direction"],
    }


def reference_label(selector, anchor, cfg):
    noun = "那辆车" if anchor["class_id"] == 7 else "那名行人"
    base = {"op": "instances", "class_id": anchor["class_id"]}
    if selector == base:
        return "场景中唯一的" + cfg["class_names"][anchor["class_id"]]
    if selector == reference_predicate(anchor):
        if anchor["direction"] is None:
            raise ValueError("reference_has_no_grid_location")
        return "画面" + GRID_LOCATIONS[anchor["direction"]] + noun
    if (
        selector.get("op") == "extreme"
        and selector.get("base") == base
        and selector.get("field") == "centroid"
        and selector.get("min_gap") == cfg["relation_buffer"]
    ):
        label = {
            (0, "min"): "最左侧",
            (0, "max"): "最右侧",
            (1, "min"): "最上方",
            (1, "max"): "最下方",
        }.get((selector.get("axis"), selector.get("which")))
        if label is not None:
            return "画面" + label + noun
    raise ValueError("unsupported_reference_description")


def relation_issues(predicate, facts, cfg, require_both=True):
    """Check reference grounding and whether both clauses disambiguate the target."""
    op = predicate["op"]
    if op not in ["relative", "between", "relative_intersection"]:
        return []
    refs = predicate["reference_ids"]
    lookup = {o["instance_id"]: o for o in facts["instances"]}
    issues = []
    required = 1 if op == "relative" else 2
    if len(refs) != required or len(set(refs)) != required:
        return ["invalid_reference_count"]
    if any(i not in lookup for i in refs):
        return ["missing_reference_instance"]
    anchors = [lookup[i] for i in refs]
    if op == "relative_intersection" and (
        len(predicate.get("relations", [])) != 2
        or any(r not in RELATIONS for r in predicate["relations"])
    ):
        return ["invalid_relation_pair"]
    complete = facts["instance_inventory_complete"]
    if not complete.get(str(predicate["class_id"]), False):
        issues.append("incomplete_target_inventory")
    selectors = predicate.get("reference_predicates")
    if selectors is None:
        selectors = [reference_predicate(a) for a in anchors]
    if len(selectors) != required:
        return issues + ["invalid_reference_predicates"]
    for a, selector in zip(anchors, selectors):
        if not complete.get(str(a["class_id"]), False):
            issues.append("incomplete_reference_inventory")
        try:
            reference_label(selector, a, cfg)
        except ValueError:
            issues.append("reference_description_mismatch")
            continue
        if [o["instance_id"] for o in execute(selector, facts, cfg)] != [
            a["instance_id"]
        ]:
            issues.append("nonunique_reference_description")
    selected = execute(predicate, facts, cfg)
    if op == "between" and predicate.get("geometry_version") == "v2":
        if not selected:
            issues.append("empty_relational_target")
    elif len(selected) != 1:
        issues.append("nonunique_relational_target")
    if op == "relative_intersection" and require_both:
        # Use the same candidate universe in both ablations; references never become targets.
        objects = [
            o
            for o in facts["instances"]
            if o["class_id"] == predicate["class_id"] and o["instance_id"] not in refs
        ]
        sets = [
            {
                o["instance_id"]
                for o in objects
                if related(o, a, r, cfg["relation_buffer"])
            }
            for a, r in zip(anchors, predicate["relations"])
        ]
        if len(sets[0]) <= 1 or len(sets[1]) <= 1:
            issues.append("redundant_relation_clause")
    return sorted(set(issues))


def relational_text(template, predicate, facts, cfg):
    """Render only verified attributes; wording does not change target selection."""
    lookup = {o["instance_id"]: o for o in facts["instances"]}
    refs = []
    anchors = [lookup[iid] for iid in predicate["reference_ids"]]
    selectors = predicate.get(
        "reference_predicates", [reference_predicate(a) for a in anchors]
    )
    refs = [reference_label(p, a, cfg) for p, a in zip(selectors, anchors)]
    word = cfg["class_names"][predicate["class_id"]]
    singular = "一辆车" if predicate["class_id"] == 7 else "一名行人"
    specific = "那辆车" if predicate["class_id"] == 7 else "那名行人"
    if template == "R05":
        text = refs[0] + NATURAL_RELATIONS[predicate["relation"]]
        variants = [f"请标出{text}的{word}。", f"请找出{text}的{word}，并将其标出来。"]
        answer = f"已标记符合位置条件的{word}。[SEG]"
    elif template == "R07":
        all_targets = predicate.get("geometry_version") == "v2"
        text = (
            refs[0] + "和" + refs[1] + "之间的" + ("所有" if all_targets else "") + word
        )
        if (
            anchors[0]["class_id"] == anchors[1]["class_id"]
            and sum(o["class_id"] == anchors[0]["class_id"] for o in facts["instances"])
            == 2
        ):
            text = (
                ("两辆车" if anchors[0]["class_id"] == 7 else "两名行人")
                + "之间的"
                + ("所有" if all_targets else "")
                + word
            )
        variants = [
            f"请标出{text}。",
            f"请把{text}标出来。",
            f"请找出{text}，并将其标出来。",
        ]
        answer = (
            f"已标记两者之间的" + ("所有" if all_targets else "") + f"{word}。[SEG]"
        )
    elif template == "R08":
        ra, rb = [NATURAL_RELATIONS[r] for r in predicate["relations"]]
        variants = [
            f"请在{refs[0]}{ra}的{word}中，标出位于{refs[1]}{rb}的{specific}。",
            f"请标出这样{singular}：位于{refs[0]}{ra}，同时位于{refs[1]}{rb}。",
        ]
        answer = f"已标记同时满足两项位置条件的{word}。[SEG]"
    else:
        raise ValueError("not_a_relational_template:" + template)
    key = repr(
        (
            template,
            predicate["class_id"],
            predicate["reference_ids"],
            predicate.get("relations", predicate.get("relation")),
        )
    )
    variant = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % len(variants)
    return variants[variant], answer


def related(target, anchor, rel, buffer):
    _, sx, sy = RELATIONS[rel]
    dx = target["centroid_uv"][0] - anchor["centroid_uv"][0]
    dy = target["centroid_uv"][1] - anchor["centroid_uv"][1]
    return (not sx or sx * dx > buffer) and (not sy or sy * dy > buffer)


def interval_result(value, error, condition):
    if value is None or error is None:
        return None
    lo, hi = value - error, value + error
    op = condition["operator"]
    if op == "range":
        a, b = condition["lower"], condition["upper"]
        if lo > a and hi < b:
            return True
        if hi < a or lo > b:
            return False
    if op == "lt":
        if hi < condition["threshold"]:
            return True
        if lo > condition["threshold"]:
            return False
    if op == "gt":
        if lo > condition["threshold"]:
            return True
        if hi < condition["threshold"]:
            return False
    return None


def execute(predicate, facts, cfg):
    op = predicate["op"]
    objects = facts["instances"]
    lookup = {o["instance_id"]: o for o in objects}
    if op == "numeric_judgement":
        selected = execute(predicate["base"], facts, cfg)
        if len(selected) != 1:
            return []
        o = selected[0]
        field = predicate["field"]
        error = (
            "distance_uncertainty_m"
            if field == "distance_m"
            else "velocity_uncertainty_mps"
        )
        judgement = interval_result(o.get(field), o.get(error), predicate["condition"])
        return (
            selected
            if judgement is not None and judgement == predicate["answer"]
            else []
        )
    if op == "instances":
        selected = []
        for o in objects:
            if o["class_id"] != predicate["class_id"]:
                continue
            if "direction" in predicate and o["direction"] != predicate["direction"]:
                continue
            invalid = False
            for field, valid, error in [
                ("distance_m", "distance_valid", "distance_uncertainty_m")
            ]:
                if field in predicate:
                    if (
                        not o.get(valid)
                        or interval_result(o.get(field), o.get(error), predicate[field])
                        is not True
                    ):
                        invalid = True
            if invalid:
                continue
            selected.append(o)
        return selected
    if op == "extreme":
        base = execute(predicate["base"], facts, cfg)
        if len(base) < 2:
            return []
        field = predicate["field"]
        axis = predicate.get("axis")
        value = lambda o: (
            o["centroid_uv"][axis] if field == "centroid" else o.get(field)
        )
        if any(value(o) is None for o in base):
            return []
        order = sorted(base, key=value, reverse=predicate["which"] == "max")
        e = (
            sum(o.get("distance_uncertainty_m", 0) or 0 for o in order[:2])
            if field == "distance_m"
            else predicate["min_gap"]
        )
        if abs(value(order[0]) - value(order[1])) <= max(e, predicate["min_gap"]):
            return []
        return order[:1]
    if op in ["relative", "between", "relative_intersection"]:
        anchors = [lookup[i] for i in predicate["reference_ids"]]
        selected = []
        for o in objects:
            if (
                o["class_id"] != predicate["class_id"]
                or o["instance_id"] in predicate["reference_ids"]
            ):
                continue
            if op == "relative":
                match = related(
                    o, anchors[0], predicate["relation"], cfg["relation_buffer"]
                )
            elif op == "relative_intersection":
                match = all(
                    related(o, a, r, cfg["relation_buffer"])
                    for a, r in zip(anchors, predicate["relations"])
                )
            else:
                a, b, p = map(
                    np.asarray,
                    [
                        anchors[0]["centroid_uv"],
                        anchors[1]["centroid_uv"],
                        o["centroid_uv"],
                    ],
                )
                v = b - a
                vv = float(v @ v)
                if vv < 0.04:
                    continue
                t = float((p - a) @ v / vv)
                dist = float(np.linalg.norm(p - a - t * v))
                if predicate.get("geometry_version") == "v2":
                    margin = predicate["endpoint_margin"] / math.sqrt(vv)
                    match = (
                        margin < t < 1 - margin
                        and dist < predicate["max_line_distance"]
                    )
                else:
                    match = 0.1 < t < 0.9 and dist < cfg["between_max_distance"]
            if match:
                selected.append(o)
        return selected
    from .multi_target_templates_v3 import TEMPLATES, select

    if op in TEMPLATES.values():
        return select(predicate, facts, cfg)
    raise ValueError("unknown_predicate:" + op)


def numeric_conditions(cfg, kind):
    for a, b in cfg[kind + "_intervals"]:
        yield {"operator": "range", "lower": a, "upper": b}
    for t in cfg[kind + "_thresholds"]:
        for op in ["lt", "gt"]:
            yield {"operator": op, "threshold": t}


def condition_text(c, kind):
    name = "距离雷达" if kind == "distance" else "径向速度"
    unit = "米" if kind == "distance" else "m/s"
    if c["operator"] == "range":
        return f"{name}{c['lower']}～{c['upper']}{unit}"
    return (
        name
        + ("小于" if c["operator"] == "lt" else "大于")
        + str(c["threshold"])
        + unit
    )


def candidates(facts, semantic, cfg):
    names = cfg["class_names"]
    minpix = cfg["min_class_pixels"]
    counts = np.bincount(semantic.ravel(), minlength=8)
    present = [i for i in range(8) if counts[i] >= minpix]
    result = []
    complete = facts["instance_inventory_complete"]
    objects = facts["instances"]

    def add(
        template,
        subtask,
        task,
        question,
        answer,
        predicate,
        selected=None,
        classes=None,
        region=None,
        extra=None,
    ):
        result.append(
            {
                "template_id": template,
                "subtask": subtask,
                "task": task,
                "question": question,
                "answer": answer,
                "predicate": {"version": "v1", **predicate},
                "target_ids": [o["instance_id"] for o in selected or []],
                "reference_ids": predicate.get("reference_ids", []),
                "_classes": classes,
                "_region": region,
                "numeric_facts": extra or {},
            }
        )
        if template in ["R05", "R07", "R08"]:
            result[-1]["language_template_version"] = (
                "v3"
                if template == "R07" and predicate.get("geometry_version") == "v2"
                else "v2"
            )

    for cid in range(8):
        if 0 < counts[cid] < minpix:
            continue
        if cid in [4, 7] and not complete.get(str(cid), False):
            continue
        positive = bool(counts[cid] >= minpix)
        add(
            "Q01",
            "existence",
            "radar_qa",
            f"当前场景中是否存在{names[cid]}区域？",
            "存在。" if positive else "不存在。",
            {
                "op": "semantic_existence",
                "class_id": cid,
                "region": None,
                "present": positive,
            },
        )
    edges = [0, 53, 107, 160]
    for g in range(9):
        y, x = divmod(g, 3)
        region = semantic[edges[y] : edges[y + 1], edges[x] : edges[x + 1]]
        cc = np.bincount(region.ravel(), minlength=8)
        for cid in range(8):
            if 0 < cc[cid] < minpix:
                continue
            if cid in [4, 7] and not complete.get(str(cid), False):
                continue
            positive = bool(cc[cid] >= minpix)
            add(
                "Q02",
                "existence",
                "radar_qa",
                f"当前场景的{DIRECTIONS[g]}内是否存在{names[cid]}区域？",
                "存在。" if positive else "不存在。",
                {
                    "op": "semantic_existence",
                    "class_id": cid,
                    "region": g,
                    "present": positive,
                },
            )
        order = np.argsort(-cc)
        share = cc[order[0]] / region.size
        margin = (cc[order[0]] - cc[order[1]]) / region.size
        if share >= cfg["dominant_share"] and margin >= cfg["dominant_margin"]:
            add(
                "Q03",
                "direction_qa",
                "radar_qa",
                f"当前场景中的{DIRECTIONS[g]}主要是什么类别？",
                names[int(order[0])] + "。",
                {"op": "dominant_class", "region": g, "class_id": int(order[0])},
            )
    segmentation_present = [
        cid for cid in present if cid in segmentation_class_ids(cfg)
    ]
    for cid in segmentation_present:
        add(
            "S01",
            "semantic_single",
            "semantic_segmentation",
            f"请分割当前场景中的所有{names[cid]}区域。",
            f"已标记所有{names[cid]}区域。[SEG]",
            {"op": "semantic_classes", "class_ids": [cid]},
            classes=[cid],
        )
    for n in range(2, min(7, len(segmentation_present)) + 1):
        for classes in itertools.combinations(segmentation_present, n):
            words = "、".join(names[c] for c in classes)
            add(
                "S02",
                "semantic_multi",
                "semantic_segmentation",
                f"请标记当前场景中的所有{words}区域。",
                f"已标记所有{words}区域。[SEG]",
                {"op": "semantic_classes", "class_ids": list(classes)},
                classes=list(classes),
            )
    anchors = []
    for cid in [4, 7]:
        if not complete.get(str(cid), False):
            continue
        base = {"op": "instances", "class_id": cid}
        peers = execute(base, facts, cfg)
        word = names[cid]
        unit = "辆" if cid == 7 else "人"
        if len(peers) == 1:
            o = peers[0]
            if o["direction"] is not None:
                add(
                    "Q04",
                    "direction_qa",
                    "radar_qa",
                    f"当前场景中唯一的{word}位于哪个区域？",
                    DIRECTIONS[o["direction"]] + "。",
                    base,
                    [o],
                )
            if o.get("distance_valid"):
                add(
                    "Q05",
                    "distance_qa",
                    "radar_qa",
                    f"当前场景中唯一的{word}距离雷达大约多少米？",
                    f"{o['distance_m']:.1f} m。",
                    base,
                    [o],
                    extra={
                        "distance_m": o["distance_m"],
                        "definition": "median_visible_surface_range",
                    },
                )
                for condition in numeric_conditions(cfg, "distance"):
                    yes = interval_result(
                        o["distance_m"], o["distance_uncertainty_m"], condition
                    )
                    if yes is not None:
                        add(
                            "Q06",
                            "distance_qa",
                            "radar_qa",
                            f"当前场景中唯一的{word}是否满足{condition_text(condition, 'distance')}？",
                            "是。" if yes else "否。",
                            {
                                "op": "numeric_judgement",
                                "base": base,
                                "field": "distance_m",
                                "condition": condition,
                                "answer": yes,
                            },
                            [o],
                        )
        for g in range(9):
            predicate = {**base, "direction": g}
            selected = execute(predicate, facts, cfg)
            if len(selected) == 1:
                add(
                    "F01",
                    "direction_referring",
                    "referring_segmentation",
                    f"请标记{DIRECTIONS[g]}的{word}。",
                    f"已标记{DIRECTIONS[g]}的{word}。[SEG]",
                    predicate,
                    selected,
                )
                anchors.append(selected[0])
            elif len(selected) >= 2:
                add(
                    "F02",
                    "direction_referring",
                    "referring_segmentation",
                    f"请标记{DIRECTIONS[g]}的所有{word}。",
                    f"已标记{DIRECTIONS[g]}的所有{word}。[SEG]",
                    predicate,
                    selected,
                )
        # Complete numeric inventories are required even for interval selections: unknown values could satisfy a condition.
        for kind, field, valid in [("distance", "distance_m", "distance_valid")]:
            if not peers or not all(o.get(valid) for o in peers):
                continue
            for condition in numeric_conditions(cfg, kind):
                if any(
                    interval_result(
                        o[field],
                        o.get(
                            "distance_uncertainty_m"
                            if kind == "distance"
                            else "velocity_uncertainty_mps"
                        ),
                        condition,
                    )
                    is None
                    for o in peers
                ):
                    continue
                predicate = {**base, field: condition}
                selected = execute(predicate, facts, cfg)
                if not selected:
                    continue
                many = len(selected) > 1
                prefix = condition_text(condition, kind)
                template = (
                    ("F04" if many else "F03")
                    if kind == "distance"
                    else ("F06" if many else "F05")
                )
                text = f"{prefix}的" + ("所有" if many else "") + word
                answer = f"已标记{text}。[SEG]"
                if not many:
                    answer = (
                        f"已标记"
                        + (
                            f"距离雷达约{selected[0][field]:.1f}米"
                            if kind == "distance"
                            else f"径向速度为{selected[0][field]:+.1f}m/s"
                        )
                        + f"的{word}。[SEG]"
                    )
                add(
                    template,
                    kind + "_referring",
                    "referring_segmentation",
                    f"请标记{text}。",
                    answer,
                    predicate,
                    selected,
                )
        if len(peers) >= 2:
            for axis, which, description in [
                (0, "min", "最靠左"),
                (0, "max", "最靠右"),
                (1, "min", "最靠上"),
                (1, "max", "最靠下"),
            ]:
                predicate = {
                    "op": "extreme",
                    "base": base,
                    "field": "centroid",
                    "axis": axis,
                    "which": which,
                    "min_gap": cfg["relation_buffer"],
                }
                selected = execute(predicate, facts, cfg)
                if selected:
                    add(
                        "R06",
                        "spatial_reasoning",
                        "reasoning_segmentation",
                        f"请标记所有{word}中{description}的一{unit}。",
                        f"已标记{description}的{word}。[SEG]",
                        predicate,
                        selected,
                    )
            if all(o.get("distance_valid") for o in peers):
                conditions = [(base, "所有" + word, False)] + [
                    ({**base, "direction": g}, DIRECTIONS[g] + word, True)
                    for g in range(9)
                ]
                for cond in numeric_conditions(cfg, "distance"):
                    if all(
                        interval_result(
                            o["distance_m"], o["distance_uncertainty_m"], cond
                        )
                        is not None
                        for o in peers
                    ):
                        conditions.append(
                            (
                                {**base, "distance_m": cond},
                                condition_text(cond, "distance") + "的" + word,
                                True,
                            )
                        )
                for bp, description, filtered in conditions:
                    for which, name in [("min", "最近"), ("max", "最远")]:
                        predicate = {
                            "op": "extreme",
                            "base": bp,
                            "field": "distance_m",
                            "which": which,
                            "min_gap": 0.2,
                        }
                        selected = execute(predicate, facts, cfg)
                        if selected:
                            o = selected[0]
                            location = (
                                DIRECTIONS[o["direction"]]
                                if o["direction"] is not None
                                else ""
                            )
                            tid = (
                                ("R03" if which == "min" else "R04")
                                if filtered
                                else ("R01" if which == "min" else "R02")
                            )
                            add(
                                tid,
                                "distance_reasoning",
                                "reasoning_segmentation",
                                f"请标记{description}中距离雷达{name}的一{unit}。",
                                f"{name}的是{location}{word}，距离约{o['distance_m']:.1f}米。[SEG]",
                                predicate,
                                selected,
                            )
    # Anchors are described by a category + grid position that uniquely identifies them.
    for anchor in anchors:
        for cid in [4, 7]:
            if not complete.get(str(cid), False):
                continue
            for relation, (text, _, _) in RELATIONS.items():
                predicate = {
                    "op": "relative",
                    "class_id": cid,
                    "reference_ids": [anchor["instance_id"]],
                    "reference_predicates": [reference_predicate(anchor, facts, cfg)],
                    "relation": relation,
                }
                selected = execute(predicate, facts, cfg)
                if len(selected) == 1:
                    question, answer = relational_text("R05", predicate, facts, cfg)
                    add(
                        "R05",
                        "spatial_reasoning",
                        "reasoning_segmentation",
                        question,
                        answer,
                        predicate,
                        selected,
                    )
    if len(objects) > cfg["max_relation_instances"]:
        return result
    for a, b in itertools.combinations(anchors, 2):
        if a["instance_id"] == b["instance_id"]:
            continue
        for cid in [4, 7]:
            if not complete.get(str(cid), False):
                continue
            refs = [a["instance_id"], b["instance_id"]]
            selectors = [
                reference_predicate(a, facts, cfg),
                reference_predicate(b, facts, cfg),
            ]
            predicate = {
                "op": "between",
                "class_id": cid,
                "reference_ids": refs,
                "reference_predicates": selectors,
                "geometry_version": "v2",
                "endpoint_margin": cfg.get("between_endpoint_margin", 0.025),
                "max_line_distance": cfg["between_max_distance"],
            }
            selected = execute(predicate, facts, cfg)
            if selected:
                question, answer = relational_text("R07", predicate, facts, cfg)
                add(
                    "R07",
                    "multi_target_reasoning",
                    "reasoning_segmentation",
                    question,
                    answer,
                    predicate,
                    selected,
                )
            eligible = [
                o
                for o in objects
                if o["class_id"] == cid and o["instance_id"] not in refs
            ]
            left = {
                r: {
                    o["instance_id"]
                    for o in eligible
                    if related(o, a, r, cfg["relation_buffer"])
                }
                for r in RELATIONS
            }
            right = {
                r: {
                    o["instance_id"]
                    for o in eligible
                    if related(o, b, r, cfg["relation_buffer"])
                }
                for r in RELATIONS
            }
            for ra, rb in itertools.product(RELATIONS, repeat=2):
                if (
                    len(left[ra]) < 2
                    or len(right[rb]) < 2
                    or len(left[ra] & right[rb]) != 1
                ):
                    continue
                predicate = {
                    "op": "relative_intersection",
                    "class_id": cid,
                    "reference_ids": refs,
                    "reference_predicates": selectors,
                    "relations": [ra, rb],
                }
                selected = execute(predicate, facts, cfg)
                if len(selected) == 1 and not relation_issues(predicate, facts, cfg):
                    question, answer = relational_text("R08", predicate, facts, cfg)
                    add(
                        "R08",
                        "multi_target_reasoning",
                        "reasoning_segmentation",
                        question,
                        answer,
                        predicate,
                        selected,
                    )
    return result
