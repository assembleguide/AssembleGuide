import argparse
import sys
import os
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# Allow the desktop launcher to run directly without setting PYTHONPATH.
sys.path.insert(0, str(ROOT / "src"))

from assembleguide.recog.d1_paths import selected_d1_args
from live_camera import LatestCameraSource
from assembleguide.live_config import validate_calibration
from assembleguide.app import main as run_app


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    gui_mode = not argv or argv == ["--gui"]
    if gui_mode:
        from live_setup import launch_gui
        os.chdir(ROOT)
        argv = launch_gui()
        if not argv:
            return
    p = argparse.ArgumentParser(
        description="Integrated dual-camera launcher"
    )

    p.add_argument("--top-index", type=int, required=True)
    p.add_argument("--side-index", type=int, required=True)
    p.add_argument("--calibration", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--design", default="D01")
    p.add_argument(
        "--hand-version",
        choices=["settle", "v4"],
        default="settle",
    )
    data_group = p.add_mutually_exclusive_group()
    data_group.add_argument("--data-dir", type=Path)
    data_group.add_argument(
        "--choose-data-dir", action="store_true"
    )
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--parallel-hands", action="store_true", help="Experimental parallel hand detection")

    a = p.parse_args(argv)

    if min(a.top_index, a.side_index) < 0:
        p.error("Invalid camera index")

    if a.top_index == a.side_index:
        p.error("Choose distinct cameras")

    try:
        cal = validate_calibration(
            a.calibration,
            a.top_index,
            a.side_index,
        )
    except Exception as exc:
        p.error(f"Measured calibration required: {exc}")

    if not a.model.is_file():
        p.error(f"Hand model missing: {a.model}")

    if not (ROOT / "designs" / f"{a.design}.json").is_file():
        p.error("Unknown design")

    top = cal["top"]
    side = cal["side"]

    session = f"{a.design}_LIVE_{datetime.now():%Y%m%d_%H%M%S_%f}"

    args = [
        "--device", "webcam",
        "--hand-version", a.hand_version,
        "--design", a.design,
        "--top", session + "_TOP.mp4",
        "--side", session + "_SIDE.mp4",
        "--calibration", str(a.calibration.resolve()),
        "--model", str(a.model.resolve()),
        "--side-offset", "0",
        "--max-skew-ms", "40",
        "--confirm-empty-start",
        "--preview",
        "--output", str(ROOT / "runs/live_integrated" / session),
    ]

    if a.parallel_hands:
        args.append("--parallel-hands")

    try:
        args += selected_d1_args(
            explicit=a.data_dir,
            choose=a.choose_data_dir,
            initial=ROOT / "data/d1_fixed",
        )
    except (ValueError, OSError) as exc:
        p.error(str(exc))

    if a.check_only:
        print("LAUNCHER CONFIG CHECK OK")
        print("Camera capture not started")
        print("Recognition assets not verified")
        print(args)
        return

    source = LatestCameraSource(
        a.top_index,
        a.side_index,
        top_rotation=top["rotation_deg"],
        side_rotation=side["rotation_deg"],
        top_wh=top["resolution_wh"],
        side_wh=side["resolution_wh"],
        max_skew_ms=40,
        max_age_ms=250,
    )

    try:
        run_app(args, frames=source, live_mode=True)
    except (RuntimeError, ValueError) as exc:
        if gui_mode:
            from live_setup import show_startup_error
            show_startup_error(exc)
        raise


if __name__ == "__main__":
    main()
