from pathlib import Path

import yaml

from assembleguide.app import main
from assembleguide.live_config import live_runtime_config


def test_main_docstring():
    assert main.__doc__


def test_real_config_live_settings():
    path = Path("configs/default.yaml")
    cfg = yaml.safe_load(
        path.read_text(encoding="utf-8-sig")
    )

    live = live_runtime_config(cfg)
    rt = live["realtime"]

    assert rt["hand_gate"]["quiet_s"] == 0.60
    assert rt["hand_gate"]["quiet_frames"] == 5
    assert rt["hand_gate"]["max_gap_s"] == 0.35
    assert rt["window"]["duration_s"] == 1.2
    assert rt["window"]["gap_s"] == 0.35
    assert not rt["window"]["lookback_on_interrupt"]
    assert not rt["operator_confirm"]
    assert not rt["operator_skip"]

    assert cfg["realtime"]["window"]["duration_s"] == 0.4
