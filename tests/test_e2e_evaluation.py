import pytest

from assembleguide.e2e_evaluation import evaluate_events


def event(i, start, end, verdict="CORRECT"):
    return {
        "event_id": str(i),
        "t_hand_in": start,
        "t_hand_out": end,
        "gt_verdict": verdict,
    }


def request(i, t, verdict="CORRECT",
            action="advance", accepted=True):
    after = 0

    if accepted:
        after = 1

    return {
        "request_id": str(i),
        "request_time_s": t,
        "decision_video_time_s": t + 0.2,
        "verdict": verdict,
        "action": action,
        "step_before": 0,
        "step_after": after,
    }


def test_correct_and_wrong():
    gt = [
        event(1, 0, 1),
        event(2, 3, 4, "WRONG_LAYER"),
    ]

    requests = [
        request(1, 1.3),
        request(2, 4.3, "WRONG_LAYER",
                "hold_and_retry", False),
    ]

    s, d, u = evaluate_events(gt, requests)

    assert s["automatic_verdict_accuracy"] == 1
    assert s["correct_acceptance_rate"] == 1
    assert s["wrong_detection_rate"] == 1
    assert s["wrong_acceptance_rate"] == 0
    assert len(d) == 2
    assert not u


def test_unknown_in_denominator():
    gt = [event(1, 0, 1)]
    requests = [
        request(1, 1.2, "UNKNOWN",
                "hold_and_retry", False)
    ]

    s, _, _ = evaluate_events(gt, requests)

    assert s["automatic_verdict_accuracy"] == 0
    assert s["unknown_rate"] == 1


def test_missed_event():
    s, _, _ = evaluate_events(
        [event(1, 0, 1)], []
    )

    assert s["missed_rate"] == 1
    assert s["automatic_verdict_accuracy"] == 0


def test_wrong_accepted():
    s, _, _ = evaluate_events(
        [event(1, 0, 1, "WRONG_BLOCK")],
        [request(1, 1.3)],
    )

    assert s["wrong_acceptance_rate"] == 1
    assert s["wrong_detection_rate"] == 0


def test_duplicate_request_not_extra_event():
    s, _, u = evaluate_events(
        [event(1, 0, 1)],
        [request(1, 1.2), request(2, 1.4)],
    )

    assert s["matched"] == 1
    assert len(u) == 1


def test_early_request():
    s, _, _ = evaluate_events(
        [event(1, 0, 1)],
        [request(1, 0.5)],
    )

    assert s["early_requests"] == 1
    assert s["missed"] == 1


def test_next_event_boundary():
    gt = [event(1, 0, 1), event(2, 2, 3)]

    s, _, _ = evaluate_events(
        gt, [request(1, 2)]
    )

    assert s["matched"] == 0
    assert s["early_requests"] == 1


@pytest.mark.parametrize(
    "action", ["operator_confirm", "operator_skip"]
)
def test_manual_not_automatic(action):
    s, _, _ = evaluate_events(
        [event(1, 0, 1)],
        [request(1, 1.2, action=action)],
    )

    assert s["automatic_verdict_accuracy"] == 0
    assert s["manual_matched"] == 1


def test_wrong_category():
    s, _, _ = evaluate_events(
        [event(1, 0, 1, "WRONG_LAYER")],
        [request(1, 1.2, "WRONG_BLOCK",
                 "hold_and_retry", False)],
    )

    assert s["automatic_verdict_accuracy"] == 0
    assert s["wrong_detection_rate"] == 1


def test_overlapping_gt_rejected():
    with pytest.raises(ValueError):
        evaluate_events(
            [event(1, 0, 2), event(2, 1, 3)], []
        )


def test_duplicate_request_id_rejected():
    with pytest.raises(ValueError):
        evaluate_events(
            [event(1, 0, 1)],
            [request(1, 1.2), request(1, 1.4)],
        )


def test_empty_gt_rejected():
    with pytest.raises(ValueError):
        evaluate_events([], [])


def test_nan_rejected():
    with pytest.raises(ValueError):
        evaluate_events(
            [event(1, 0, float("nan"))], []
        )


def test_window_expired():
    s, _, _ = evaluate_events(
        [event(1, 0, 1)],
        [request(1, 2.6)],
    )

    assert s["missed"] == 1
    assert s["unmatched_requests"] == 1


def test_undefined_wrong_rate():
    s, _, _ = evaluate_events(
        [event(1, 0, 1)],
        [request(1, 1.2)],
    )

    assert s["wrong_detection_rate"] is None


def test_orientation_alias():
    s, _, _ = evaluate_events(
        [event(1, 0, 1, "WRONG_ROTATION")],
        [request(1, 1.2, "WRONG_ORIENTATION",
                 "hold_and_retry", False)],
    )

    assert s["automatic_verdict_accuracy"] == 1
    assert s["wrong_detection_rate"] == 1


def test_manual_wrong_acceptance():
    s, _, _ = evaluate_events(
        [event(1, 0, 1, "WRONG_LAYER")],
        [request(1, 1.2, action="operator_confirm")],
    )

    assert s["automatic_wrong_accepted"] == 0
    assert s["manual_wrong_accepted"] == 1
    assert s["combined_wrong_acceptance_rate"] == 1
    assert s["automatic_verdict_accuracy"] == 0


def test_invalid_prediction_rejected():
    with pytest.raises(ValueError):
        evaluate_events(
            [event(1, 0, 1)],
            [request(1, 1.2, "TYPO")],
        )


def test_invalid_step_transition():
    row = request(1, 1.2)
    row["step_after"] = 3

    with pytest.raises(ValueError):
        evaluate_events(
            [event(1, 0, 1)], [row]
        )
