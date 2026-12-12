import math
from live_camera import load_live_calibration


def validate_calibration(path, top_index, side_index):
    cal = load_live_calibration(path, top_index, side_index)
    side = cal["side"]
    width, height = side["resolution_wh"]

    for key, limit in (
        ("base_x", width),
        ("reference_edge_y", height),
    ):
        value = side.get(key)

        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not 0 <= value < limit
        ):
            raise ValueError(f"Invalid measured SIDE value: {key}")

    if side["reference_edge_y"] <= side["base_y"]:
        raise ValueError("Invalid SIDE reference geometry")

    return cal


def live_runtime_config(cfg):
    from copy import deepcopy

    cfg = deepcopy(cfg)
    rt = cfg["realtime"]

    rt["hand_gate"].update(
        quiet_s=0.60,
        quiet_frames=5,
        max_gap_s=0.35,
    )

    rt["window"].update(
        duration_s=1.2,
        gap_s=0.35,
        lookback_on_interrupt=False,
    )

    rt["operator_confirm"] = False
    rt["operator_skip"] = False

    return cfg
