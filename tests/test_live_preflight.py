from pathlib import Path

import pytest
import yaml

from live_camera import LatestCameraSource
from assembleguide.live_config import validate_calibration


def test_actual_camera_constructor():
    source = LatestCameraSource(
        0,
        1,
        top_rotation=0,
        side_rotation=0,
        top_wh=[1280, 720],
        side_wh=[1280, 720],
        max_skew_ms=40,
        max_age_ms=250,
    )

    assert not source.threads


def test_template_requires_measurement():
    path = Path("configs/calibration/live.example.yaml")
    cal = yaml.safe_load(path.read_text(encoding="utf-8"))

    assert cal["status"] == "unmeasured"
    assert cal["side"]["base_x"] is None
    assert cal["side"]["reference_edge_y"] is None

    with pytest.raises(ValueError):
        validate_calibration(path, 0, 1)
