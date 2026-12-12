import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def evaluate(folder):
    summary = json.loads(
        (folder / "realtime_summary.json").read_text(
            encoding="utf-8-sig"
        )
    )

    rows = read_csv(folder / "step_verdicts.csv")
    counts = Counter(r["verdict"] for r in rows)
    actions = Counter(r["action"] for r in rows)

    total = int(summary["total_steps"])
    accepted = int(summary["simulated_accepted_steps"])

    assert total > 0
    assert 0 <= accepted <= total
    assert len(rows) == summary["requests"]
    assert dict(counts) == summary["counts"]

    delays = []

    for row in rows:
        start = float(row["request_time_s"])
        end = float(row["decision_video_time_s"])

        assert end >= start
        delays.append(end - start)

    wrong = sum(
        n for verdict, n in counts.items()
        if verdict.startswith("WRONG_")
        or verdict == "MULTIPLE_ERRORS"
    )

    if delays:
        delay_ms = round(mean(delays) * 1000, 2)
    else:
        delay_ms = None

    return {
        "run": folder.name,
        "session": summary["video_pair"],
        "total_steps": total,
        "accepted_steps": accepted,
        "progress_pct": round(100 * accepted / total, 2),
        "requests": len(rows),
        "correct_verdicts": counts["CORRECT"],
        "wrong_verdicts": wrong,
        "unknown_verdicts": counts["UNKNOWN"],
        "no_change": counts["NO_CHANGE"],
        "retry_holds": actions["hold_and_retry"],
        "operator_confirms": actions["operator_confirm"],
        "operator_skips": actions["operator_skip"],
        "mean_video_delay_ms": delay_ms,
        "pairs_per_second": summary.get(
            "processed_pairs_per_second"
        ),
        "stop_reason": summary.get("stop_reason"),
        "runtime_error": summary.get("error"),
        "independent_accuracy": "NOT_EVALUATED",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    folders = sorted(
        p.parent
        for p in args.root.rglob("realtime_summary.json")
    )

    if not folders:
        raise SystemExit("No replay results found")

    results = [evaluate(folder) for folder in folders]

    args.output.parent.mkdir(parents=True, exist_ok=True)

    with args.output.open(
        "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(results[0])
        )
        writer.writeheader()
        writer.writerows(results)

    for row in results:
        print(
            row["session"],
            f'{row["accepted_steps"]}/{row["total_steps"]}',
            f'UNKNOWN={row["unknown_verdicts"]}',
            f'WRONG={row["wrong_verdicts"]}',
            f'FPS={row["pairs_per_second"]}',
        )

    print("Runs:", len(results))
    print("Saved:", args.output)
    print("Independent accuracy: NOT EVALUATED")
    print("DIAGNOSTIC SUMMARY PASS")


if __name__ == "__main__":
    main()
