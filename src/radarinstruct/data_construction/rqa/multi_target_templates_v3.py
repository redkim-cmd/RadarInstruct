"""Additional grounded relations; semantic regions are never named instances."""

import hashlib
import itertools
from functools import lru_cache

import numpy as np

VERSION = "multi-target-diversity-v1"
LANGUAGE_VERSION = "multi-target-diversity-language-v2"
TEMPLATES = {
    "R09": "image_neighbor",
    "R10": "flanking_neighbors",
    "R11": "ordinal",
    "R12": "exclude_extreme",
    "R13": "semantic_span",
    "R14": "semantic_context",
    "R15": "relative_range",
    "R16": "range_between",
}


def peers(facts, cid):
    return [o for o in facts["instances"] if o["class_id"] == cid]


def ids(objects):
    return [o["instance_id"] for o in objects]


@lru_cache(maxsize=16)
def context_distances(data, points, cid):
    semantic = np.frombuffer(data, dtype="uint8").reshape(160, 160)
    yy, xx = np.where(semantic == cid)
    if len(xx) < 100:
        return None
    region = np.column_stack([(xx + 0.5) / 160, (yy + 0.5) / 160])
    return tuple(
        float(np.linalg.norm(region - np.array(p), axis=1).min()) for p in points
    )


def ordered(objects, values, gap):
    order = sorted(zip(values, objects), key=lambda v: (v[0], v[1]["instance_id"]))
    if len(order) < 2 or order[1][0] - order[0][0] <= gap:
        return []
    return [order[0][1]]


def select(p, facts, cfg, semantic=None):
    lookup = {o["instance_id"]: o for o in facts["instances"]}
    refs = p.get("reference_ids", [])
    objects = [
        o for o in peers(facts, p.get("class_id", -1)) if o["instance_id"] not in refs
    ]
    op = p["op"]
    gap = cfg["relation_buffer"]
    if op == "image_neighbor":
        a = np.array(lookup[refs[0]]["centroid_uv"])
        return ordered(
            objects,
            [float(np.linalg.norm(np.array(o["centroid_uv"]) - a)) for o in objects],
            gap,
        )
    if op == "flanking_neighbors":
        a = np.array(lookup[refs[0]]["centroid_uv"])
        result = []
        for sign in [-1, 1]:
            side = [o for o in objects if sign * (o["centroid_uv"][0] - a[0]) > gap]
            if not side:
                return []
            # Single candidate on a side is unambiguous; otherwise require a gap.
            chosen = (
                side
                if len(side) == 1
                else ordered(
                    side,
                    [
                        float(np.linalg.norm(np.array(o["centroid_uv"]) - a))
                        for o in side
                    ],
                    gap,
                )
            )
            if len(chosen) != 1:
                return []
            result += chosen
        return result
    if op in ["ordinal", "exclude_extreme"]:
        objects = peers(facts, p["class_id"])
        field = p.get("field", "centroid")
        if len(objects) < 3:
            return []
        if field == "distance_m":
            if not all(o.get("distance_valid") for o in objects):
                return []
            value = lambda o: o["distance_m"]
        else:
            value = lambda o: o["centroid_uv"][0]
        order = sorted(
            objects,
            key=lambda o: (value(o), o["instance_id"]),
            reverse=p["which"] == "max",
        )
        if op == "ordinal":
            k = p["rank"] - 1
            if not 0 < k < len(order) - 1:
                return []
            # Both neighboring ranks must remain distinct.
            for j in [k - 1, k]:
                if abs(value(order[j]) - value(order[j + 1])) <= gap:
                    return []
            return order[k : k + 1]
        margin = (
            gap
            if field == "centroid"
            else max(0.2, sum(o.get("distance_uncertainty_m", 0.3) for o in order[:2]))
        )
        if abs(value(order[0]) - value(order[1])) <= margin:
            return []
        return [o for o in objects if o["instance_id"] != order[0]["instance_id"]]
    if op == "relative_range":
        anchor = lookup[refs[0]]
        if not anchor.get("distance_valid") or not all(
            o.get("distance_valid") for o in objects
        ):
            return []
        chosen = []
        for o in objects:
            delta = o["distance_m"] - anchor["distance_m"]
            margin = o["distance_uncertainty_m"] + anchor["distance_uncertainty_m"]
            if abs(delta) <= margin:
                return []
            if (delta < 0) == (p["which"] == "nearer"):
                chosen.append(o)
        return chosen if chosen and len(chosen) < len(objects) else []
    if op == "range_between":
        anchors = [lookup[i] for i in refs]
        if not all(o.get("distance_valid") for o in objects + anchors):
            return []
        lower, upper = sorted(anchors, key=lambda o: o["distance_m"])
        chosen = []
        if (
            upper["distance_m"] - lower["distance_m"]
            <= lower["distance_uncertainty_m"] + upper["distance_uncertainty_m"]
        ):
            return []
        for o in objects:
            lo = o["distance_m"] - lower["distance_m"]
            hi = upper["distance_m"] - o["distance_m"]
            lm = o["distance_uncertainty_m"] + lower["distance_uncertainty_m"]
            hm = o["distance_uncertainty_m"] + upper["distance_uncertainty_m"]
            if abs(lo) <= lm or abs(hi) <= hm:
                return []
            if lo > lm and hi > hm:
                chosen.append(o)
        return chosen if chosen and len(chosen) < len(objects) else []
    if op == "semantic_span":
        return []
    if op == "semantic_context":
        if semantic is None:
            from PIL import Image

            semantic = np.asarray(Image.open(facts["source_semantic"]))
        points = tuple(tuple(o["centroid_uv"]) for o in objects)
        distances = [
            context_distances(
                np.asarray(semantic, dtype="uint8").tobytes(), points, cid
            )
            for cid in [p["near_class"], p["far_class"]]
        ]
        if any(d is None for d in distances):
            return []
        chosen = []
        for i, o in enumerate(objects):
            dist = [d[i] for d in distances]
            if abs(dist[0] - dist[1]) <= gap:
                return []
            if dist[0] < dist[1]:
                chosen.append(o)
        return chosen if chosen and len(chosen) < len(objects) else []
    raise ValueError("Unknown multi-target predicate: " + op)


def answer_mask(p, facts, arrays, cfg):
    if p["op"] == "semantic_span":
        lookup = {o["instance_id"]: o for o in facts["instances"]}
        a, b = sorted(
            [lookup[i] for i in p["reference_ids"]], key=lambda o: o["centroid_uv"][0]
        )
        lower = a["box_xyxy"][2] / 1920
        upper = b["box_xyxy"][0] / 1920
        # Inner box edges delimit the visible horizontal gap, not a 3-D corridor.
        if upper - lower < 0.10:
            return np.zeros((160, 160), bool)
        xx = (np.arange(160) + 0.5) / 160
        return (arrays["semantic"] == p["class_ids"][0]) & (
            (xx > lower) & (xx < upper)
        )[None, :]
    selected = select(p, facts, cfg, arrays["semantic"])
    mask = np.zeros((160, 160), bool)
    for o in selected:
        mask |= arrays[o["instance_id"]].astype(bool)
    return mask


def check(p, facts, cfg, semantic=None):
    from .rqa_templates_v2 import execute, reference_label

    lookup = {o["instance_id"]: o for o in facts["instances"]}
    complete = facts["instance_inventory_complete"]
    issues = []
    if p["op"] not in TEMPLATES.values():
        return ["unknown_relation"]
    expected = (
        2
        if p["op"] in ["semantic_span", "range_between"]
        else 1
        if p["op"] in ["image_neighbor", "flanking_neighbors", "relative_range"]
        else 0
    )
    if (
        len(p.get("reference_ids", [])) != expected
        or len(set(p.get("reference_ids", []))) != expected
    ):
        issues.append("invalid_reference_count")
    if "class_id" in p and not complete.get(str(p["class_id"]), False):
        issues.append("incomplete_target_inventory")
    for iid, selector in zip(
        p.get("reference_ids", []), p.get("reference_predicates", [])
    ):
        o = lookup[iid]
        if not complete.get(str(o["class_id"]), False) or not o["eligible_target"]:
            issues.append("ineligible_reference")
        if ids(execute(selector, facts, cfg)) != [iid]:
            issues.append("nonunique_reference")
        try:
            reference_label(selector, o, cfg)
        except ValueError:
            issues.append("unsupported_reference")
    if len(p.get("reference_ids", [])) != len(p.get("reference_predicates", [])):
        issues.append("missing_reference_predicates")
    if p["op"] != "semantic_span":
        selected = select(p, facts, cfg, semantic)
        if not selected:
            issues.append("empty_or_ambiguous_selection")
        if any(not o["eligible_target"] for o in selected):
            issues.append("ineligible_selected_target")
    return sorted(set(issues))


def candidates(facts, arrays, cfg):
    from .rqa_templates_v2 import execute, reference_label, reference_predicate

    semantic = arrays["semantic"]
    names = cfg["class_names"]
    objects = facts["instances"]
    result = []
    anchors = []
    if len(objects) > cfg["max_relation_instances"]:
        return []
    for o in objects:
        if (
            o["class_id"] not in [4, 7]
            or not o["eligible_target"]
            or not facts["instance_inventory_complete"].get(str(o["class_id"]), False)
        ):
            continue
        selector = reference_predicate(o, facts, cfg)
        if ids(execute(selector, facts, cfg)) != [o["instance_id"]]:
            continue
        try:
            label = reference_label(selector, o, cfg)
        except ValueError:
            continue
        anchors.append((o, selector, label))

    def add(tid, p, variants, answer, reference_objects=(), numeric=False):
        p = {"version": VERSION, **p}
        if check(p, facts, cfg, semantic):
            return
        selected = select(p, facts, cfg, semantic)
        mask = answer_mask(p, facts, arrays, cfg)
        if mask.sum() < cfg["min_instance_pixels"]:
            return
        if p["op"] == "semantic_span":
            total = int((semantic == p["class_ids"][0]).sum())
            if int(mask.sum()) < 75 or total - int(mask.sum()) < 75:
                return
        variant = int(
            hashlib.sha256(repr((facts["frame_uid"], tid, p)).encode()).hexdigest()[:8],
            16,
        ) % len(variants)
        result.append(
            {
                "template_id": tid,
                "subtask": "multi_target_reasoning",
                "task": "reasoning_segmentation",
                "question": variants[variant],
                "answer": answer + "[SEG]",
                "predicate": p,
                "target_ids": ids(selected),
                "reference_ids": p.get("reference_ids", []),
                "_classes": None,
                "_region": None,
                "language_template_version": LANGUAGE_VERSION,
                "relation_family": TEMPLATES[tid],
                "numeric_facts": {
                    "requires_lidar": True,
                    "definition": "median_visible_surface_range",
                }
                if numeric
                else {},
                "semantic_reference_class_ids": [p["near_class"], p["far_class"]]
                if tid == "R14"
                else [],
            }
        )

    for cid in [4, 7]:
        if not facts["instance_inventory_complete"].get(str(cid), False):
            continue
        ps = peers(facts, cid)
        word = names[cid]
        unit = "辆车" if cid == 7 else "名行人"
        if len(ps) >= 3:
            for which, start in [("min", "左"), ("max", "右")]:
                for rank in [2, 3]:
                    p = {"op": "ordinal", "class_id": cid, "which": which, "rank": rank}
                    text = (
                        f"从{start}往"
                        + ("右" if start == "左" else "左")
                        + f"数第{rank}{unit}"
                    )
                    add(
                        "R11",
                        p,
                        [
                            f"请标记画面中{text}。",
                            f"请按横向位置排序，找出{text}并标出来。",
                            f"从画面{start}边数起，请标记第{rank}{unit}。",
                            f"请找出画面里{text}，只标记这一个目标。",
                        ],
                        f"已标记第{rank}{unit}。",
                    )
            for field in ["centroid", "distance_m"]:
                for which in ["min", "max"]:
                    extreme = (
                        ("最左侧" if which == "min" else "最右侧")
                        if field == "centroid"
                        else ("距离雷达最近" if which == "min" else "距离雷达最远")
                    )
                    add(
                        "R12",
                        {
                            "op": "exclude_extreme",
                            "class_id": cid,
                            "field": field,
                            "which": which,
                        },
                        [
                            f"在所有{word}中，除{extreme}的一{unit}以外，请标记其余目标。",
                            f"请标记所有{word}，但不包括其中{extreme}的那个。",
                            f"从所有{word}中去掉{extreme}的一个，请分割剩下的全部目标。",
                            f"请排除{word}中{extreme}的一个，并标记其余{word}。",
                        ],
                        f"已标记其余所有{word}。",
                        numeric=field == "distance_m",
                    )
        for o, selector, label in anchors:
            refs = {
                "class_id": cid,
                "reference_ids": [o["instance_id"]],
                "reference_predicates": [selector],
            }
            if len([a for a in ps if a["instance_id"] != o["instance_id"]]) >= 2:
                target_word = ("其他" if o["class_id"] == cid else "") + word
                add(
                    "R09",
                    {"op": "image_neighbor", **refs},
                    [
                        f"请在画面中的{target_word}里，标出离{label}最近的一个。",
                        f"请标出画面中与{label}最接近的{target_word}。",
                        f"按图像中的位置，找出离{label}最近的{target_word}并分割。",
                        f"请比较画面里的位置，只标记最靠近{label}的{target_word}。",
                    ],
                    f"已标记画面中最接近参照目标的{word}。",
                )
                add(
                    "R10",
                    {"op": "flanking_neighbors", **refs},
                    [
                        f"请将{label}左右两侧各最近的一{unit}标出来，按画面位置判断。",
                        f"以{label}为参照，分别找出画面左侧和右侧离它最近的{word}，并一起分割。",
                        f"请标记画面中{label}两侧最近的{word}，左右各选一个。",
                        f"请分别标出{label}左边最近和右边最近的{word}，只比较画面位置。",
                    ],
                    f"已标记参照目标左右两侧各最近的{word}。",
                )
                for which, comparison in [("nearer", "更近"), ("farther", "更远")]:
                    add(
                        "R15",
                        {"op": "relative_range", **refs, "which": which},
                        [
                            f"请标出距离雷达比{label}{comparison}的所有{word}。",
                            f"以{label}的雷达距离为界，请分割距离{comparison}的全部{word}。",
                            f"哪些{word}到雷达的距离比{label}{comparison}？请全部标记。",
                            f"请比较各目标到雷达的距离，标记比{label}{comparison}的{word}。",
                        ],
                        f"已标记距离雷达比参照目标{comparison}的所有{word}。",
                        numeric=True,
                    )
        if len(ps) >= 2:
            for near, far in itertools.permutations([1, 2, 6], 2):
                add(
                    "R14",
                    {
                        "op": "semantic_context",
                        "class_id": cid,
                        "near_class": near,
                        "far_class": far,
                        "metric": "image_centroid_to_semantic_region",
                    },
                    [
                        f"从画面位置看，请标出比{names[far]}更靠近{names[near]}的{word}。",
                        f"请比较目标在图像中与{names[near]}、{names[far]}区域的间隔，标出更靠近{names[near]}的所有{word}。",
                        f"画面里哪些{word}离{names[near]}比离{names[far]}更近？请标出来。",
                        f"请按图像中的位置，分割靠近{names[near]}而非{names[far]}的{word}。",
                    ],
                    f"已标记画面中更靠近{names[near]}的{word}。",
                )
    # The target may be a semantic region; the two references remain actual instances.
    for aa, bb in itertools.combinations(anchors, 2):
        a, sa, la = aa
        b, sb, lb = bb
        if np.linalg.norm(np.array(a["centroid_uv"]) - b["centroid_uv"]) < 0.2:
            continue
        refs = {
            "reference_ids": [a["instance_id"], b["instance_id"]],
            "reference_predicates": [sa, sb],
        }
        description = la + "和" + lb
        if a["class_id"] == b["class_id"] and len(peers(facts, a["class_id"])) == 2:
            description = "两辆车" if a["class_id"] == 7 else "两名行人"
        for cid in [1, 2, 6]:
            add(
                "R13",
                {
                    "op": "semantic_span",
                    "class_ids": [cid],
                    **refs,
                    "geometry": "horizontal_gap_between_inner_box_edges",
                },
                [
                    f"请标出{description}之间横向范围内的{names[cid]}区域。",
                    f"以{description}为左右边界，请分割中间可见的{names[cid]}。",
                    f"请找出{description}横向间隔里的{names[cid]}，并标出来。",
                    f"请只标记横向位于{description}之间的{names[cid]}区域。",
                ],
                f"已标记两参照物之间横向范围内的{names[cid]}。",
            )
        for cid in [4, 7]:
            if not facts["instance_inventory_complete"].get(str(cid), False):
                continue
            word = names[cid]
            add(
                "R16",
                {"op": "range_between", "class_id": cid, **refs},
                [
                    f"请标出到雷达的距离介于{description}之间的所有{word}。",
                    f"以{description}到雷达的距离作为两端，请分割距离落在中间的{word}。",
                    f"哪些{word}的雷达距离处在{description}的距离之间？请全部标记。",
                    f"请比较到雷达的距离，只标记距离介于{description}之间的{word}。",
                ],
                f"已标记雷达距离介于两参照目标之间的所有{word}。",
                numeric=True,
            )
    # No paraphrase multiplication: one predicate/target set per family per frame.
    seen = set()
    unique = []
    for c in sorted(
        result, key=lambda c: hashlib.sha256(repr(c["predicate"]).encode()).hexdigest()
    ):
        mask = answer_mask(c["predicate"], facts, arrays, cfg)
        key = (c["template_id"], np.packbits(mask).tobytes())
        if key in seen:
            continue
        seen.add(key)
        unique.append(c)
    return unique
