from collections import Counter
from radarinstruct.data_construction.grt_instructions.direction_balance import (
    select_quartets,
    verify_text_balance,
)


COSTS = {"new_frame_cost": 2, "region_deviation_cost": 8, "seeded_order_cost": 0.3}


def candidates():
    result = []
    for i in range(24):
        for g in [0, 1]:
            c = (i + g) % 4
            result.append(
                {
                    "frame_uid": str(i),
                    "sequence": "s",
                    "radar_time": float(i),
                    "split": "test",
                    "predicate": {"region": g, "class_id": c},
                    "correct_value": ["地面", "建筑结构", "车辆", "植被"][c],
                    "question": f"区域{g}主要是什么类别？",
                }
            )
    return result


def test_joint_selection_preserves_unique_frames_and_text_ceiling():
    rows, report = select_quartets(
        candidates(), 16, bucket_seconds=0.75, seed=17, **COSTS
    )
    assert len({r["frame_uid"] for r in rows}) == 16
    assert report["quartets"] == 4
    assert Counter(r["answer"] for r in rows) == dict.fromkeys("ABCD", 4)
    assert verify_text_balance(rows)["full_prompt_text_only_ceiling"] == 0.25


def test_duplicate_candidates_do_not_create_extra_frame_capacity():
    data = candidates()
    rows, _ = select_quartets(data + data, 20, bucket_seconds=0.75, seed=17, **COSTS)
    assert len({r["frame_uid"] for r in rows}) == 20
    assert verify_text_balance(rows)["questions"] == 20


def test_region_balance_and_frame_reuse_follow_caller_costs():
    data = [dict(row, predicate=dict(row["predicate"])) for row in candidates()]
    # Keep regions on separate frames so one selection can reuse only old frames
    # and another can instead match the equal regional allocation.
    for i, row in enumerate(data):
        row.update(frame_uid=str(i), radar_time=float(i))
    old = {row["frame_uid"] for row in data if row["predicate"]["region"] == 0}

    def sample(region_cost, reuse_cost):
        rows, _ = select_quartets(
            data,
            8,
            old,
            bucket_seconds=0.75,
            seed=19,
            new_frame_cost=reuse_cost,
            region_deviation_cost=region_cost,
            seeded_order_cost=0,
        )
        return Counter(r["predicate"]["region"] for r in rows)

    assert sample(0, 3) == {0: 8}
    assert sample(7, 0) == {0: 4, 1: 4}
