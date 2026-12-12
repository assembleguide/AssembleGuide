from copy import deepcopy
from unittest.mock import patch

import pytest

from assembleguide.live_config import (
    live_runtime_config,
    validate_calibration,
)


def calibration():
    return {
        "side": {
            "resolution_wh": [1280, 720],
            "base_x": 660.0,
            "base_y": 389.0,
            "reference_edge_y": 427.5,
        }
    }


def test_valid_calibration():
    cal = calibration()

    with patch(
        "assembleguide.live_config.load_live_calibration",
        return_value=cal,
    ):
        assert validate_calibration("unused", 0, 1) == cal


@pytest.mark.parametrize(
    "key,value",
    [
        ("base_x", None),
        ("base_x", -1),
        ("base_x", 1280),
        ("base_x", float("nan")),
        ("reference_edge_y", None),
        ("reference_edge_y", 720),
        ("reference_edge_y", 380),
    ],
)
def test_invalid_calibration(key, value):
    cal = calibration()
    cal["side"][key] = value

    with patch(
        "assembleguide.live_config.load_live_calibration",
        return_value=cal,
    ):
        with pytest.raises(ValueError):
            validate_calibration("unused", 0, 1)


def test_live_config_isolation():
    cfg = {
        "realtime": {
            "hand_gate": {"quiet_s": 0.41},
            "window": {
                "duration_s": 0.4,
                "lookback_on_interrupt": True,
            },
            "operator_confirm": True,
            "operator_skip": True,
        }
    }

    original = deepcopy(cfg)
    live = live_runtime_config(cfg)

    assert cfg == original
    assert live["realtime"]["hand_gate"]["quiet_s"] == 0.60
    assert live["realtime"]["window"]["duration_s"] == 1.2
    assert not live["realtime"]["window"]["lookback_on_interrupt"]
    assert not live["realtime"]["operator_confirm"]
    assert not live["realtime"]["operator_skip"]
