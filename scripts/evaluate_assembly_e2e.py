"""Evaluate one independently annotated assembly session."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from assembleguide.e2e_evaluation import evaluate_events


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=fields, extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_gt(path, session):
    rows = [
        r for r in read_csv(path)
        if r["session_id"] == session
    ]

    if not rows:
        raise ValueError("Session not found in GT")

    for row in rows:
        if row["review_status"].strip().lower() != "confirmed":
            raise ValueError("GT must be confirmed")

        if not row["reviewer"].strip():
            raise ValueError("Missing GT reviewer")

        if not row["design_id"].strip():
            raise ValueError("Missing design ID")

        if int(row["physical_step"]) < 1:
            raise ValueError("Invalid physical step")

        for prefix in ["actual", "expected"]:
            for field in [
                "block", "x", "y", "rotation", "layer"
            ]:
                key = f"{prefix}_{field}"

                if not row[key].strip():
                    raise ValueError(f"Missing GT field: {key}")

    if len({r["design_id"] for r in rows}) != 1:
        raise ValueError("Mixed designs in one session")

    return rows


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--session", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--window-s", type=float, default=1.5)

    args = parser.parse_args()

    prediction_path = args.run / "step_verdicts.csv"
    summary_path = args.run / "realtime_summary.json"

    gt = load_gt(args.gt, args.session)
    predictions = read_csv(prediction_path)

    runtime = json.loads(
        summary_path.read_text(encoding="utf-8-sig")
    )

    if "error" not in runtime:
        raise ValueError("Missing runtime error field")

    if runtime["error"]:
        raise ValueError("Runtime ended with an error")

    if runtime.get("design_id") != gt[0]["design_id"]:
        raise ValueError("GT and runtime design mismatch")

    if len(predictions) != int(runtime["requests"]):
        raise ValueError("Prediction count mismatch")

    summary, details, unmatched = evaluate_events(
        gt, predictions, window_s=args.window_s
    )

    summary.update({
        "session_id": args.session,
        "design_id": gt[0]["design_id"],
        "matching_window_s": args.window_s,
        "gt_sha256": sha256(args.gt),
        "predictions_sha256": sha256(prediction_path),
        "runtime_summary_sha256": sha256(summary_path),
        "session_binding": "operator_supplied",
        "evaluation_scope": "physical_event_verdict",
        "independent_gt_status": "reviewer_confirmed",
        "stop_reason": runtime.get("stop_reason"),
    })

    for row, event in zip(details, gt):
        row["physical_step"] = event["physical_step"]
        row["session_id"] = args.session

    args.output.mkdir(parents=True, exist_ok=False)

    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    write_csv(
        args.output / "event_details.csv",
        details,
        list(details[0]),
    )

    write_csv(
        args.output / "unmatched_requests.csv",
        unmatched,
        [
            "request_id",
            "request_time_s",
            "decision_video_time_s",
            "verdict",
            "action",
            "step_before",
            "step_after",
            "unmatched_reason",
        ],
    )

    print(json.dumps(summary, indent=2))
    print("OUTPUT:", args.output)
    print("E2E EVALUATION COMPLETE")


if __name__ == "__main__":
    main()
