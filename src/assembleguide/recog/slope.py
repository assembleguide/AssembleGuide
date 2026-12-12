"""경사 확인: 블록 윗면 절반이 매끈한지(스터드 없음) 재서 일반 ↔ 경사 쌍둥이를 가른다.

위에서 본 경사 2x2 는 절반이 스터드, 절반이 매끈한 경사면이다. 일반 2x2 는 어느 쪽 절반에도 스터드가 있다.
  1. 블록 픽셀(크롭의 주된 색상 ± hue_tol, 흰 종이·그림자·판 초록 제외) 중 가장 큰 덩어리의 상자
  2. 상자를 안쪽으로 shrink 만큼 줄여 옆면·테두리를 뺌 → 윗면
  3. Canny 엣지 → 위/아래/왼쪽/오른쪽 반쪽 4개의 엣지 밀도
  4. 점수 = 가장 빈 반쪽 / 가장 찬 반쪽. 일반 ≈ 1, 경사 ≈ 0 (경사면 방향과 무관)
학습·등록 사진이 필요 없다. 백본 특징은 화면 전체를 평균 내 스터드 배치가 흐려진다 (README 7.12).
설정: configs/default.yaml recog.slope_check
"""

from __future__ import annotations

import cv2
import numpy as np


def slope_score(crop_bgr: np.ndarray, cfg: dict, color_cfg: dict) -> float:
    """BGR 크롭 → 반쪽 엣지 밀도 비 (0~1, 작을수록 경사). 블록을 못 찾으면 nan."""
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = (hsv[..., i].astype(np.int16) for i in range(3))
    lo, hi = color_cfg["ignore_hue"]
    ok = (s >= color_cfg["sat_min"]) & (v >= color_cfg["val_min"]) & ~((h >= lo) & (h <= hi))
    if ok.sum() < 20:
        return float("nan")
    ang = h[ok] / 180.0 * 2 * np.pi  # 주된 색상 (빨강이 0·179 양 끝이라 각도 평균)
    main = (np.degrees(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) / 2) % 180
    d = np.abs(h - main)
    ok &= np.minimum(d, 180 - d) <= cfg["hue_tol"]
    mask = cv2.morphologyEx(ok.astype(np.uint8) * 255, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return float("nan")
    x, y, w, hh = st[1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])), :4]
    dx, dy = int(w * cfg["shrink"]), int(hh * cfg["shrink"])
    roi = crop_bgr[y + dy : y + hh - dy, x + dx : x + w - dx]
    if roi.shape[0] < 8 or roi.shape[1] < 8:
        return float("nan")
    gray = cv2.GaussianBlur(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    e = cv2.Canny(gray, *cfg["canny"]) > 0
    H, W = e.shape
    halves = [e[: H // 2].mean(), e[H // 2 :].mean(), e[:, : W // 2].mean(), e[:, W // 2 :].mean()]
    return float(min(halves) / (max(halves) + 1e-6))


def twin_of(best: str, cand: list[str], blocks: dict, pairs: list[list[str]]) -> str | None:
    """best 와 같은 색·같은 크기에 모양만 다른(pairs 의 일반↔경사) 블록이 후보에 있으면 그 ID."""
    b = blocks.get(best)
    if b is None:
        return None
    for n in cand:
        o = blocks.get(n)
        if n == best or o is None:
            continue
        same = o["color"] == b["color"] and sorted((o["w"], o["h"])) == sorted((b["w"], b["h"]))
        if same and any({b["shape"], o["shape"]} == set(p) for p in pairs):
            return n
    return None


def pick_by_slope(best: str, twin: str, score: float, blocks: dict, threshold: float) -> str:
    """경사 점수로 best·twin 중 하나. 점수를 모르면(nan) best 그대로."""
    if not np.isfinite(score):
        return best
    want = "slope" if score < threshold else "brick"
    for n in (best, twin):
        if blocks[n]["shape"] == want:
            return n
    return best
