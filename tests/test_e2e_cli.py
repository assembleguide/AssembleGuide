import csv
import json
import subprocess
import sys

import pytest


def save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@pytest.mark.parametrize(
    "mode, error",
    [
        ("normal", None),
        ("wrong_design", "GT and runtime design mismatch"),
        ("missing_error", "Missing runtime error field"),
        ("runtime_error", "Runtime ended with an error"),
        ("draft_gt", "GT must be confirmed"),
        ("wrong_count", "Prediction count mismatch"),
    ],
)
def test_e2e_cli(tmp_path, mode, error):
    run = tmp_path / "run"
    run.mkdir()

    event = {
        "session_id": "SYNTHETIC",
        "event_id": "E1",
        "design_id": "D01",
        "physical_step": 1,
        "t_hand_in": 0,
        "t_hand_out": 1,
        "gt_verdict": "CORRECT",
        "reviewer": "synthetic_test",
        "review_status": "confirmed",
    }

    for prefix in ["actual", "expected"]:
        event[f"{prefix}_block"] = "R2x4"
        event[f"{prefix}_x"] = 0
        event[f"{prefix}_y"] = 0
        event[f"{prefix}_rotation"] = 0
        event[f"{prefix}_layer"] = 1

    prediction = {
        "request_id": 1,
        "request_time_s": 1.3,
        "decision_video_time_s": 1.6,
        "verdict": "CORRECT",
        "action": "advance",
        "step_before": 0,
        "step_after": 1,
    }

    runtime = {
        "design_id": "D01",
        "requests": 1,
        "error": None,
        "stop_reason": "eof",
    }

    if mode == "wrong_design":
        runtime["design_id"] = "D02"
    elif mode == "missing_error":
        del runtime["error"]
    elif mode == "runtime_error":
        runtime["error"] = "synthetic failure"
    elif mode == "draft_gt":
        event["review_status"] = "draft"
    elif mode == "wrong_count":
        runtime["requests"] = 2

    gt = tmp_path / "gt.csv"
    output = tmp_path / "output"

    save_csv(gt, [event])
    save_csv(run / "step_verdicts.csv", [prediction])

    (run / "realtime_summary.json").write_text(
        json.dumps(runtime), encoding="utf-8"
    )

    result = subprocess.run(
        [
            sys.executable,
            "scripts/evaluate_assembly_e2e.py",
            "--gt", str(gt),
            "--run", str(run),
            "--session", "SYNTHETIC",
            "--output", str(output),
        ],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=15,
    )

    if error is not None:
        assert result.returncode != 0
        assert error in result.stderr
        assert not output.exists()
        return

    assert result.returncode == 0, result.stderr

    summary = json.loads(
        (output / "summary.json").read_text(encoding="utf-8")
    )

    assert summary["automatic_verdict_accuracy"] == 1
    assert summary["all_advances"] == 1
    assert summary["unattributed_advances"] == 0
    assert summary["design_id"] == "D01"

    assert (output / "event_details.csv").is_file()
    assert (output / "unmatched_requests.csv").is_file()
