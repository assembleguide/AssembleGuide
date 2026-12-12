from assembleguide.e2e_evaluation import evaluate_events


def event(event_id, start, end, verdict):
    return {
        "event_id": event_id,
        "t_hand_in": start,
        "t_hand_out": end,
        "gt_verdict": verdict,
    }


def request(rid, start, end, verdict, before, after,
            action="hold_and_retry"):
    return {
        "request_id": rid,
        "request_time_s": start,
        "decision_video_time_s": end,
        "verdict": verdict,
        "step_before": before,
        "step_after": after,
        "action": action,
    }


def test_retry_wrong_advance_is_detected():
    events = [event("E1", 0, 1, "WRONG_BLOCK")]
    requests = [
        request(1, 1.1, 1.2, "WRONG_BLOCK", 1, 1),
        request(2, 1.5, 1.6, "CORRECT", 1, 2),
    ]

    summary, _, _ = evaluate_events(events, requests)

    assert summary["automatic_wrong_accepted"] == 0
    assert summary["all_attempts_automatic_wrong_events"] == 1
    assert summary["all_attempts_wrong_acceptance_rate"] == 1


def test_late_retry_is_detected():
    events = [event("E1", 0, 1, "WRONG_BLOCK")]
    requests = [
        request(1, 4, 4.1, "CORRECT", 1, 2),
    ]

    summary, _, _ = evaluate_events(events, requests)

    assert summary["missed"] == 1
    assert summary["all_attempts_automatic_wrong_events"] == 1


def test_boundary_crossing_requires_review():
    events = [
        event("E1", 0, 1, "WRONG_BLOCK"),
        event("E2", 2, 3, "CORRECT"),
    ]

    requests = [
        request(1, 1.5, 2.1, "CORRECT", 1, 2),
    ]

    summary, _, _ = evaluate_events(events, requests)

    assert summary["boundary_crossing_advances"] == 1
    assert summary["unattributed_advances"] == 1
    assert summary["advance_audit_requires_review"]


def test_manual_retry_wrong_advance():
    events = [event("E1", 0, 1, "WRONG_BLOCK")]
    requests = [
        request(1, 1.1, 1.2, "WRONG_BLOCK", 1, 1),
        request(
            2, 1.5, 1.6, "OPERATOR_SKIP",
            1, 2, "operator_skip"
        ),
    ]

    summary, _, _ = evaluate_events(events, requests)

    assert summary["all_attempts_manual_wrong_events"] == 1
    assert summary["all_attempts_automatic_wrong_events"] == 0


def test_wrong_event_counted_once():
    events = [event("E1", 0, 1, "WRONG_BLOCK")]
    requests = [
        request(1, 1.1, 1.2, "CORRECT", 1, 2),
        request(
            2, 1.5, 1.6, "OPERATOR_SKIP",
            2, 3, "operator_skip"
        ),
    ]

    summary, _, _ = evaluate_events(events, requests)

    assert summary["all_attempts_combined_wrong_events"] == 1
    assert summary["all_attempts_wrong_acceptance_rate"] == 1


def test_advance_during_hand_requires_review():
    events = [event("E1", 0, 1, "CORRECT")]
    requests = [
        request(1, 0.5, 0.6, "CORRECT", 1, 2),
    ]

    summary, _, _ = evaluate_events(events, requests)

    assert summary["unattributed_advances"] == 1
    assert summary["advance_audit_requires_review"]
