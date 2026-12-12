"""Compare frozen runtime gates using identical TOP video inputs."""

import csv
import hashlib
import json
import subprocess
import time
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from statistics import mean

import cv2
import yaml

from assembleguide.common.video_source import Frame
from assembleguide.hand.gate import HandDetector, Motion
from assembleguide.hand.runtime_gate import RuntimeHandGate
from evaluate_exp1_test_gt import (
    SESSIONS,
    ELIGIBLE,
    read_csv,
    validated_intervals,
    evaluate,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(r"C:/AssembleGuide_data")
METHODS = ("settle", "v4")

SETTINGS = {
    "quiet_s": 0.41,
    "quiet_frames": 5,
    "max_gap_s": 0.15,
    "motion_arm_frames": 0,
}

MOTION_RATIO = 0.006
MOTION_DIFF = 25
HAND_CONF = 0.35


def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            digest.update(chunk)

    return digest.hexdigest()


def save_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    model = DATA / "models/hand_landmarker.task"
    calibration = ROOT / "configs/calibration/d2.yaml"

    cal = yaml.safe_load(
        calibration.read_text(encoding="utf-8")
    )

    top = cal["top"]
    roi = tuple(top["motion_roi"])
    native_wh = tuple(top["resolution_wh"])

    assert model.is_file()

    inputs = {}
    ground_truth = {}

    for session in SESSIONS:
        video = DATA / "d2_top" / f"{session}_TOP.mp4"
        gt = (
            ROOT / "results/exp1/test/gt"
            / f"{session}_TOP_hand_gt_manual.csv"
        )

        assert video.is_file(), video
        assert gt.is_file(), gt

        inputs[session] = video
        ground_truth[session] = validated_intervals(
            session, read_csv(gt)
        )

    n_gt = sum(
        item["action"] in ELIGIBLE
        for intervals in ground_truth.values()
        for item in intervals
    )

    assert n_gt == 39, n_gt

    out = (
        ROOT / "runs/runtime_hand_comparison"
        / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )

    out.mkdir(parents=True, exist_ok=False)

    metadata = {
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "script_sha256": sha256(Path(__file__)),
        "model_sha256": sha256(model),
        "calibration_sha256": sha256(calibration),
        "settings": SETTINGS,
        "motion_ratio": MOTION_RATIO,
        "motion_diff": MOTION_DIFF,
        "hand_confidence": HAND_CONF,
        "roi": roi,
        "native_wh": native_wh,
        "sessions": SESSIONS,
        "gt_count": n_gt,
        "input_scope": "TOP only",
        "evaluation_scope": "runtime gate timing only",
        "video_sha256": {
            s: sha256(p) for s, p in inputs.items()
        },
    }

    (out / "metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    summary = []
    all_events = []

    totals = {
        method: {
            "matched": 0,
            "unmatched": 0,
            "early": 0,
            "delays": [],
        }
        for method in METHODS
    }

    for session in SESSIONS:
        print(f"\nSTART {session}", flush=True)

        cap = cv2.VideoCapture(str(inputs[session]))

        if not cap.isOpened():
            raise RuntimeError(f"Cannot open {session}")

        fps = float(cap.get(cv2.CAP_PROP_FPS))
        expected = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        assert fps > 0

        gates = {
            method: RuntimeHandGate(
                method, SETTINGS, roi, native_wh
            )
            for method in METHODS
        }

        motion_detector = Motion(
            roi, native_wh, MOTION_DIFF
        )

        requests = {method: [] for method in METHODS}
        frame_rows = []
        count = 0
        started = time.perf_counter()

        try:
            with ExitStack() as stack:
                detector = HandDetector(
                    stack, model, HAND_CONF
                )

                while True:
                    ok, image = cap.read()

                    if not ok:
                        break

                    h, w = image.shape[:2]

                    if (w, h) != native_wh:
                        raise ValueError(
                            f"Resolution mismatch: {w}x{h}"
                        )

                    t = count / fps
                    frame = Frame(count, t, image)

                    hand_count, _ = detector.detect(frame)
                    tm = motion_detector.update(image)

                    hand = bool(hand_count)
                    motion = (
                        tm is None or tm >= MOTION_RATIO
                    )

                    row = {
                        "frame": count,
                        "time_s": t,
                        "hand_count": hand_count,
                        "motion_ratio": tm,
                    }

                    for method, gate in gates.items():
                        result = gate.update(
                            t, hand, motion,
                            top_hand=hand_count,
                            top_motion=tm,
                            image=image,
                        )

                        row[f"{method}_request"] = int(
                            result.request
                        )
                        row[f"{method}_reason"] = result.reason

                        if result.request:
                            assert not hand
                            assert not motion

                            requests[method].append({
                                "frame": count,
                                "time_s": t,
                                "source": result.reason,
                            })

                    frame_rows.append(row)
                    count += 1

                    if count % 300 == 0:
                        print(
                            f"  {count}/{expected} frames",
                            flush=True,
                        )
        finally:
            cap.release()

        assert count > 0

        frame_count_delta = count - expected

        if expected > 0 and abs(frame_count_delta) > 1:
            raise RuntimeError(
                f"{session}: decoded {count}/{expected}"
            )

        if expected > 0 and frame_count_delta != 0:
            print(
                f"WARNING: {session}: decoded "
                f"{count}/{expected}; delta={frame_count_delta}",
                flush=True,
            )

        duration = count / fps

        assert duration >= max(
            item["t_hand_out"]
            for item in ground_truth[session]
        )

        elapsed = time.perf_counter() - started

        folder = out / session
        folder.mkdir()

        save_csv(
            folder / "shared_frames.csv",
            frame_rows,
            list(frame_rows[0]),
        )

        gt = ground_truth[session]
        eligible = sum(
            item["action"] in ELIGIBLE for item in gt
        )

        for method in METHODS:
            name = "runtime_" + method

            save_csv(
                folder / f"{name}_requests.csv",
                requests[method],
                ["frame", "time_s", "source"],
            )

            matched, missed, delays, extra, events = evaluate(
                gt, requests[method], session, name
            )

            hits = sum(matched.values())
            misses = sum(missed.values())

            early = sum(
                e["type"] == "EARLY_DURING_HAND"
                for e in extra
            )

            assert hits + misses == eligible
            assert hits + len(extra) == len(requests[method])

            row = {
                "session": session,
                "method": name,
                "gt": eligible,
                "matched": hits,
                "missed": misses,
                "requests": len(requests[method]),
                "unmatched": len(extra),
                "early": early,
                "mean_delay_s": mean(delays) if delays else "",
                "frames": count,
                "metadata_frames": expected,
                "frame_count_delta": frame_count_delta,
                "shared_wall_s": elapsed,
            }

            summary.append(row)
            all_events.extend(events)

            total = totals[method]
            total["matched"] += hits
            total["unmatched"] += len(extra)
            total["early"] += early
            total["delays"].extend(delays)

            print(row, flush=True)

    save_csv(
        out / "session_summary.csv",
        summary,
        list(summary[0]),
    )

    save_csv(
        out / "events.csv",
        all_events,
        [
            "session", "method", "type", "step",
            "action", "time_s", "delay_s", "source",
        ],
    )

    aggregate = []

    print("\n=== FINAL RUNTIME COMPARISON ===")

    for method, total in totals.items():
        row = {
            "method": "runtime_" + method,
            "gt": n_gt,
            "matched": total["matched"],
            "missed": n_gt - total["matched"],
            "recall_pct": 100 * total["matched"] / n_gt,
            "unmatched": total["unmatched"],
            "early": total["early"],
            "mean_delay_s": (
                mean(total["delays"])
                if total["delays"] else ""
            ),
        }

        aggregate.append(row)
        print(row)

    save_csv(
        out / "aggregate.csv",
        aggregate,
        list(aggregate[0]),
    )

    print("OUTPUT:", out)
    print("NOT ASSEMBLY ACCURACY")
    print("RUNTIME COMPARISON COMPLETE")


if __name__ == "__main__":
    main()
