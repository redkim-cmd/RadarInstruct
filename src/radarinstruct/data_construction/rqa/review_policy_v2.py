"""Separate automatic content acceptance from distance release certification."""

DISTANCE_TASKS = ("distance_qa", "distance_referring", "distance_reasoning")
TIME_ISSUE = "distance_at_radar_time_unvalidated"
POLICY_VERSION = "distance_time_advisory_v1"


def gate_assessment(cfg, record, judge=None):
    judge = judge or {}
    issues = list(
        dict.fromkeys(
            record.get("quality", {}).get("automatic_gate_issues", [])
            + judge.get("combined_gate_issues", [])
            + judge.get("reason_validation_issues", [])
            + judge.get("hard_gate_issues", [])
        )
    )
    numerical = record.get("subtask") in DISTANCE_TASKS or record.get(
        "numeric_facts", {}
    ).get("requires_lidar", False)
    advisory = (
        [TIME_ISSUE]
        if numerical
        and cfg.get("quality_policy", {}).get(
            "distance_time_check_blocks_auto_review", True
        )
        is False
        and TIME_ISSUE in issues
        else []
    )
    return {
        "policy_version": cfg.get(
            "automatic_review_policy_version", "original_measurement_gate"
        ),
        "blocking_issues": [x for x in issues if x not in advisory],
        "advisory_issues": advisory,
    }


def automatic_status(cfg, record, judge, review=None):
    if (review or {}).get("changes"):
        return "needs_rejudge"
    if judge.get("verdict") == "reject":
        return "failed"
    current = judge.get("sample_sha256") == record.get("sample_sha256")
    if (
        current
        and judge.get("parse_valid") is True
        and judge.get("model_evaluated", True)
        and judge.get("verdict") == "accept"
        and not gate_assessment(cfg, record, judge)["blocking_issues"]
    ):
        return "passed"
    return "needs_review"
