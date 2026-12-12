"""경사 확인(recog/slope.py) 테스트: 가짜 크롭(스터드 동그라미 4개 vs 2개 + 매끈한 절반)."""

import cv2
import numpy as np
import pytest

from assembleguide.recog.slope import pick_by_slope, slope_score, twin_of

CFG = {"shrink": 0.12, "canny": [40, 100], "hue_tol": 15}
COLOR = {"sat_min": 80, "val_min": 50, "ignore_hue": [35, 85]}
BLOCKS = {
    "R2x2": {"color": "R", "w": 2, "h": 2, "shape": "brick"},
    "R2x2S": {"color": "R", "w": 2, "h": 2, "shape": "slope"},
    "R2x2C": {"color": "R", "w": 2, "h": 2, "shape": "round"},
    "R2x4": {"color": "R", "w": 2, "h": 4, "shape": "brick"},
    "B2x2": {"color": "B", "w": 2, "h": 2, "shape": "brick"},
}
PAIRS = [["brick", "slope"]]


def fake(studs: list[tuple[int, int]], rot: int = 0) -> np.ndarray:
    """판 초록 위 빨간 2x2 블록 윗면 + 스터드(어두운 테두리 동그라미)."""
    img = np.full((120, 120, 3), (40, 160, 40), np.uint8)
    img[20:100, 20:100] = (30, 30, 210)
    for cx, cy in studs:
        cv2.circle(img, (cx, cy), 11, (20, 20, 120), 2)
    return np.ascontiguousarray(np.rot90(img, rot))


FLAT = [(40, 40), (80, 40), (40, 80), (80, 80)]
SLOPE = [(40, 40), (40, 80)]  # 왼쪽 반만 스터드, 오른쪽 반은 매끈


@pytest.mark.parametrize("rot", [0, 1, 2, 3])
def test_score_flat_vs_slope(rot):
    assert slope_score(fake(FLAT, rot), CFG, COLOR) > 0.5
    assert slope_score(fake(SLOPE, rot), CFG, COLOR) < 0.2


def test_no_block_is_nan():
    assert np.isnan(slope_score(np.full((50, 50, 3), (40, 160, 40), np.uint8), CFG, COLOR))


def test_twin_of():
    assert twin_of("R2x2", ["R2x2", "R2x2S"], BLOCKS, PAIRS) == "R2x2S"
    assert twin_of("R2x2S", ["R2x2S", "R2x2"], BLOCKS, PAIRS) == "R2x2"
    assert twin_of("R2x2", ["R2x2", "R2x2C"], BLOCKS, PAIRS) is None  # round 는 해당 없음
    assert twin_of("R2x2", ["R2x2", "R2x4"], BLOCKS, PAIRS) is None  # 크기 다름
    assert twin_of("R2x2", ["R2x2"], BLOCKS, PAIRS) is None


def test_pick_by_slope():
    assert pick_by_slope("R2x2", "R2x2S", 0.05, BLOCKS, 0.3) == "R2x2S"
    assert pick_by_slope("R2x2S", "R2x2", 0.8, BLOCKS, 0.3) == "R2x2"
    assert pick_by_slope("R2x2S", "R2x2", float("nan"), BLOCKS, 0.3) == "R2x2S"
