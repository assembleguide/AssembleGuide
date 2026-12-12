"""Independent physical-event and automatic-verdict evaluation."""

import math
from collections import Counter
from statistics import mean


WRONG = {
    "WRONG_BLOCK",
    "WRONG_POSITION",
    "WRONG_ORIENTATION",
    "WRONG_LAYER",
    "MULTIPLE_ERRORS",
}


def normalize_verdict(verdict):
    if verdict == "WRONG_ROTATION":
        return "WRONG_ORIENTATION"

    return verdict


def is_wrong(verdict):
    return normalize_verdict(verdict) in WRONG


def number(value):
    result = float(value)

    if not math.isfinite(result):
        raise ValueError("Non-finite timestamp")

    return result


def ratio(numerator, denominator):
    if denominator == 0:
        return None

    return numerator / denominator


def validate_events(events):
    if not events:
        raise ValueError("No independent GT events")

    ids = set()
    previous_end = -1

    for event in events:
        event_id = str(event["event_id"])

        if not event_id or event_id in ids:
            raise ValueError("Invalid or duplicate event ID")

        ids.add(event_id)

        start = number(event["t_hand_in"])
        end = number(event["t_hand_out"])

        if start < 0 or end < start:
            raise ValueError("Invalid GT interval")

        if start < previous_end:
            raise ValueError("Overlapping GT intervals")

        previous_end = end

        verdict = event["gt_verdict"]

        if verdict != "CORRECT" and not is_wrong(verdict):
            raise ValueError(f"Unsupported GT verdict: {verdict}")


def validate_requests(requests):
    ids = set()
    previous = -1

    for request in requests:
        request_id = str(request["request_id"])

        if not request_id or request_id in ids:
            raise ValueError("Invalid or duplicate request ID")

        ids.add(request_id)

        start = number(request["request_time_s"])
        end = number(request["decision_video_time_s"])

        if start < 0 or start < previous or end < start:
            raise ValueError("Invalid request timing")

        previous = start

        pred = normalize_verdict(request["verdict"])

        if pred not in WRONG | {"CORRECT", "UNKNOWN", "NO_CHANGE"}:
            if request["action"] not in {"operator_confirm", "operator_skip"}:
                raise ValueError(f"Unsupported prediction: {pred}")

        before = int(request["step_before"])
        after = int(request["step_after"])

        if before < 0 or after < before or after > before + 1:
            raise ValueError("Invalid step transition")


def audit_all_advances(events, requests):
    automatic_wrong = set()
    manual_wrong = set()
    unattributed = 0
    boundary_crossing = 0
    advances = 0

    for request in requests:
        before = int(request["step_before"])
        after = int(request["step_after"])

        if after <= before:
            continue

        advances += 1
        start = number(request["request_time_s"])
        decision = number(request["decision_video_time_s"])
        event = None

        for i, candidate in enumerate(events):
            end = number(candidate["t_hand_out"])

            if i + 1 < len(events):
                next_start = number(events[i + 1]["t_hand_in"])
            else:
                next_start = math.inf

            if end <= start < next_start:
                if decision >= next_start:
                    boundary_crossing += 1
                else:
                    event = candidate
                break

        if event is None:
            unattributed += 1
            continue

        if not is_wrong(event["gt_verdict"]):
            continue

        event_id = str(event["event_id"])

        if request["action"] in {
            "operator_confirm", "operator_skip"
        }:
            manual_wrong.add(event_id)
        else:
            automatic_wrong.add(event_id)

    wrong_total = sum(
        is_wrong(e["gt_verdict"]) for e in events
    )

    combined = automatic_wrong | manual_wrong

    return {
        "all_advances": advances,
        "all_attempts_automatic_wrong_events": len(automatic_wrong),
        "all_attempts_manual_wrong_events": len(manual_wrong),
        "all_attempts_combined_wrong_events": len(combined),
        "all_attempts_wrong_acceptance_rate": ratio(
            len(combined), wrong_total
        ),
        "unattributed_advances": unattributed,
        "boundary_crossing_advances": boundary_crossing,
        "advance_audit_scope": (
            "All requests; stable interval attribution; "
            "unattributed advances require manual review"
        ),
        "advance_audit_requires_review": unattributed > 0,
    }


def evaluate_events(events, requests, *, window_s=1.5):
    window_s = number(window_s)

    if window_s <= 0:
        raise ValueError("Invalid matching window")

    validate_events(events)
    validate_requests(requests)

    used = set()
    details = []
    counts = Counter()
    delays = []

    for i, event in enumerate(events):
        end = number(event["t_hand_out"])
        deadline = end + window_s

        if i + 1 < len(events):
            next_start = number(events[i + 1]["t_hand_in"])
        else:
            next_start = math.inf

        gt = normalize_verdict(event["gt_verdict"])

        counts["events"] += 1

        if gt == "CORRECT":
            counts["correct_gt"] += 1
        else:
            counts["wrong_gt"] += 1

        matched = None

        for j, request in enumerate(requests):
            if j in used:
                continue

            t = number(request["request_time_s"])

            if end <= t <= deadline and t < next_start:
                matched = j
                break

        row = {
            "event_id": event["event_id"],
            "gt_verdict": gt,
            "request_id": "",
            "predicted_verdict": "",
            "action": "",
            "status": "MISSED",
            "exact_match": 0,
            "request_delay_s": "",
        }

        if matched is None:
            counts["missed"] += 1
            details.append(row)
            continue

        used.add(matched)

        request = requests[matched]
        pred = normalize_verdict(request["verdict"])
        action = request["action"]

        delay = number(request["request_time_s"]) - end

        row.update({
            "request_id": request["request_id"],
            "predicted_verdict": pred,
            "action": action,
            "request_delay_s": delay,
            "status": "MATCHED",
        })

        counts["matched"] += 1
        delays.append(delay)

        if action in {"operator_confirm", "operator_skip"}:
            counts["manual_matched"] += 1

            if is_wrong(gt):
                if int(request["step_after"]) > int(request["step_before"]):
                    counts["manual_wrong_accepted"] += 1

            row["status"] = "MANUAL"
            details.append(row)
            continue

        if pred == "UNKNOWN":
            counts["unknown"] += 1

        if pred == "NO_CHANGE":
            counts["no_change"] += 1

        if pred == gt:
            counts["exact"] += 1
            row["exact_match"] = 1

        accepted = (
            int(request["step_after"])
            > int(request["step_before"])
        )

        if gt == "CORRECT" and accepted and pred == "CORRECT":
            counts["correct_accepted"] += 1

        if is_wrong(gt):
            if is_wrong(pred):
                counts["wrong_detected"] += 1

            if accepted:
                counts["wrong_accepted"] += 1

        details.append(row)

    unmatched = []

    for j, request in enumerate(requests):
        if j in used:
            continue

        t = number(request["request_time_s"])
        reason = "UNMATCHED"

        for event in events:
            start = number(event["t_hand_in"])
            end = number(event["t_hand_out"])

            if start <= t < end:
                reason = "EARLY_DURING_HAND"
                break

        unmatched.append({
            **request,
            "unmatched_reason": reason,
        })

    summary = {
        "events": counts["events"],
        "requests": len(requests),
        "matched": counts["matched"],
        "missed": counts["missed"],
        "unmatched_requests": len(unmatched),
        "early_requests": sum(
            r["unmatched_reason"] == "EARLY_DURING_HAND"
            for r in unmatched
        ),
        "correct_gt": counts["correct_gt"],
        "wrong_gt": counts["wrong_gt"],
        "exact_matches": counts["exact"],
        "unknown": counts["unknown"],
        "no_change": counts["no_change"],
        "manual_matched": counts["manual_matched"],
        "manual_wrong_accepted": counts["manual_wrong_accepted"],
        "automatic_wrong_accepted": counts["wrong_accepted"],
        "operator_confirms": sum(
            r["action"] == "operator_confirm"
            for r in requests
        ),
        "operator_skips": sum(
            r["action"] == "operator_skip"
            for r in requests
        ),
        "automatic_verdict_accuracy": ratio(
            counts["exact"], counts["events"]
        ),
        "correct_acceptance_rate": ratio(
            counts["correct_accepted"], counts["correct_gt"]
        ),
        "wrong_detection_rate": ratio(
            counts["wrong_detected"], counts["wrong_gt"]
        ),
        "wrong_acceptance_rate": ratio(
            counts["wrong_accepted"], counts["wrong_gt"]
        ),
        "combined_wrong_acceptance_rate": ratio(
            counts["wrong_accepted"] + counts["manual_wrong_accepted"],
            counts["wrong_gt"]
        ),
        "unknown_rate": ratio(
            counts["unknown"], counts["events"]
        ),
        "missed_rate": ratio(
            counts["missed"], counts["events"]
        ),
        "independent_final_completion": "NOT_EVALUATED",
    }

    if delays:
        summary["mean_request_delay_s"] = mean(delays)
    else:
        summary["mean_request_delay_s"] = None

    assert counts["matched"] + counts["missed"] == len(events)
    assert counts["matched"] + len(unmatched) == len(requests)

    summary.update(audit_all_advances(events, requests))

    return summary, details, unmatched
