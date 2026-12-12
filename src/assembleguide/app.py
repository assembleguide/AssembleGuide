"""AssembleGuide 실시간 앱 (녹화 영상 재생, HD 화면 + AR 안내).

실행: python -m assembleguide.app (인자 없으면 영상 고르는 창) 또는
      python -m assembleguide.app --top {세션}_TOP.mp4 --side {세션}_SIDE.mp4 --confirm-empty-start

메인 루프: 손 검출 → 손 빠지고 조용하면 판정 요청 → K프레임 모아 변화 검출·인식·층 → 다수결 → 다음 단계.
판정 숫자는 configs/default.yaml(judge·realtime·layer·recog), 카메라 값은 configs/calibration/*.yaml.

12/8 app_realtime_ui_hd.py(김두은) 를 옮겨 옴. 같은 계열 옛 앱(app_realtime*.py)은 git 기록에만 남김.
All approvals are simulated and server verdicts remain pending. No automatic rollback,
no full-board verification, no live webcam validation.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # 레포 루트 (src/assembleguide/app.py 기준)
DEFAULT_CALIBRATION = ROOT / "configs/calibration/d2.yaml"


class StableWindow:
    """Causal sampling after a judge request; no future frame lookup."""

    def __init__(self, start, index, count=5, spacing=0.06, duration=0.4, gap=0.15):
        self.start = start
        self.last_t = start
        self.last_index = index - 1
        self.count, self.spacing, self.duration, self.gap = count, spacing, duration, gap
        self.samples = []

    def feed(self, pair, safe, new_request=False):
        t, i = pair.time_s, pair.top.index
        if not safe:
            return "hand_or_motion"
        if i != self.last_index + 1 or t - self.last_t > self.gap or (new_request and self.samples):
            return "gap_or_new_request"
        if t - self.start > self.duration + 1e-9:
            return "window_end"
        self.last_index, self.last_t = i, t
        if not self.samples or t - self.samples[-1].time_s >= self.spacing - 1e-9:
            self.samples.append(pair)
        return "sample_limit" if len(self.samples) == self.count else None


def lookback_fill(lookback, samples, count, spacing):
    """끊긴 판정 창 채우기: 요청 전 조용했던 프레임(lookback)을 뒤에서부터 spacing 간격으로 붙여 count 장.
    못 채우면 None (트러블슈팅 41). 조용한 프레임만 들어 있으므로 손 가림 기준은 그대로다.
    """
    out = list(samples)
    for pair in reversed(lookback):
        if len(out) >= count:
            break
        if not out or out[0].time_s - pair.time_s >= spacing - 1e-9:
            out.insert(0, pair)
    return out if len(out) >= count else None


def mask_confirmed_blocks(crop_rgb, block_mask, footprints_mm, grid, pad_px, mcfg, plate_hue):
    """인식 크롭에서 이미 확정된 블록 자리를 판 초록으로 칠함 (등록 사진처럼 '혼자 놓인 블록', 트러블슈팅 42).

    block_mask: 펴진 영상 크기의 새 블록 마스크. footprints_mm: 확정 블록 (x0, y0, x1, y1) 판 mm.
    새 블록 마스크(+keep_mm)는 안 칠함 → 2층이면 아래 블록 중 새 블록 밖으로 나온 부분만 지워짐.
    """
    import cv2
    import numpy as np

    pts = cv2.findNonZero(block_mask.astype(np.uint8))
    if pts is None or not footprints_mm:
        return crop_rgb
    x, y, _, _ = cv2.boundingRect(pts)
    ox, oy = max(0, x - pad_px), max(0, y - pad_px)
    h, w = crop_rgb.shape[:2]
    paint = np.zeros((h, w), bool)
    g = float(mcfg.get("grow_mm", 1.0))
    for x0, y0, x1, y1 in footprints_mm:
        u0, v0 = grid.mm_to_px(x0 - g, y0 - g)
        u1, v1 = grid.mm_to_px(x1 + g, y1 + g)
        c0, r0 = max(0, int(u0) - ox), max(0, int(v0) - oy)
        c1, r1 = min(w, int(np.ceil(u1)) - ox), min(h, int(np.ceil(v1)) - oy)
        if c1 > c0 and r1 > r0:
            paint[r0:r1, c0:c1] = True
    keep = int(round(float(mcfg.get("keep_mm", 2.0)) * grid.px_per_mm))
    own = block_mask[oy : oy + h, ox : ox + w].astype(np.uint8)
    if keep > 0:
        own = cv2.dilate(own, np.ones((2 * keep + 1, 2 * keep + 1), np.uint8))
    hsv = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2HSV)
    lo, hi = plate_hue
    is_plate = (hsv[..., 0] >= lo) & (hsv[..., 0] <= hi)
    colored = ~is_plate & (hsv[..., 1] >= int(mcfg.get("sat_min", 70)))
    # 확정 칸(+원근으로 기운 윗면 여유) 안의 블록 색 픽셀만. 판 초록·흰 종이·새 블록은 그대로
    paint &= colored & ~own.astype(bool)
    if not paint.any():
        return crop_rgb
    plate = is_plate & ~paint & ~own.astype(bool)
    out = crop_rgb.copy()
    if plate.sum() >= 20:
        out[paint] = np.median(crop_rgb[plate], axis=0).astype(np.uint8)
    else:
        out[paint] = np.asarray(mcfg.get("fallback_rgb", [60, 120, 60]), np.uint8)
    return out


def guard_is_minor(n_obs, n_guarded, min_votes, min_frac, enabled=True):
    """변화 경고(가드) 걸린 프레임이 소수면 True: 깨끗한 프레임만으로 다수결 조건(표 수·비율)을 채움."""
    clear = n_obs - n_guarded
    return bool(enabled and n_guarded and clear >= min_votes and clear / max(1, n_obs) >= min_frac)


def retry_action(can_accept, no_change, guard_clear, interrupted):
    """Never promote a reference on an unresolved or interrupted observation."""
    if interrupted or not guard_clear:
        return "hold_and_retry"
    if can_accept:
        return "simulated_accept"
    if no_change:
        return "keep_reference_no_change"
    return "hold_and_retry"


def block_color_mask(img, color_cfg):
    """판 초록이 아닌 '블록 색' 픽셀 (change.color 기준과 같음)."""
    import cv2

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    lo, hi = color_cfg["plate_hue"]
    return (sat >= color_cfg["sat_min"]) & (val >= color_cfg["val_min"]) & ~((h >= lo) & (h <= hi))


def reverse_is_occlusion(reverse, primary, rcfg, px_per_mm, cur_rect=None, color_cfg=None):
    """사라진 영역이 작거나, 지금 프레임에서 다른 블록이 덮고 있으면 True (적층·옆면 가림, 트러블슈팅 35).
    진짜로 블록을 뺐으면 그 자리에 판 초록이 드러나므로 '덮임'이 아니다.
    """
    if not rcfg or not rcfg.get("ignore_occluded", False):
        return False
    import cv2
    import numpy as np

    rev = reverse.region
    area = getattr(rev, "area_mm2", None)
    if area is not None and area < float(rcfg["min_area_mm2"]):
        return True
    rmask = rev.mask.astype(bool)
    if not rmask.any():
        return False
    frac = float(rcfg["covered_frac"])
    if cur_rect is not None and color_cfg is not None and cur_rect.shape[:2] == rmask.shape:
        covered = block_color_mask(cur_rect, color_cfg)
        if float((rmask & covered).sum()) / float(rmask.sum()) >= frac:
            return True
    if primary is None:
        return False
    fmask = primary.region.mask.astype(np.uint8)
    if rmask.shape != fmask.shape:
        return False
    k = max(1, int(round(float(rcfg["adjacent_mm"]) * px_per_mm)))
    near = cv2.dilate(fmask, np.ones((2 * k + 1, 2 * k + 1), np.uint8)).astype(bool)
    return float((rmask & near).sum()) / float(rmask.sum()) >= frac


def change_guard(
    ref_rect, cur_rect, observe, reverse_cfg=None, px_per_mm=1.0, color_cfg=None, extra_cfg=None
):
    """Reuse A's directional detector; reverse flags possible accepted loss.
    Residual check flags a second disconnected addition. Neither proves integrity.
    The candidate mask is taken from the same rectified coordinate system.
    reverse_cfg(change.reverse) 가 켜져 있으면 새 블록에 덮이거나 아주 작은 '사라짐'은 무시한다.
    extra_cfg(change.extra) 가 켜져 있으면 새 블록을 지운 뒤 남은 변화가 min_area_mm2 미만일 때 무시한다
    (2층 블록이 아래 블록에 드리운 그림자 띠, 트러블슈팅 50).
    """
    if ref_rect is None or cur_rect is None or ref_rect.shape != cur_rect.shape:
        return "board_unavailable"
    reverse = observe(cur_rect, ref_rect)
    primary = observe(ref_rect, cur_rect)
    if reverse is not None and not reverse_is_occlusion(
        reverse, primary, reverse_cfg, px_per_mm, cur_rect, color_cfg
    ):
        return "reverse_change_review"
    if primary is None:
        return "clear"
    if primary.region.touches_edge:
        return "edge_review"
    mask = primary.region.mask.astype(bool)
    if mask.shape != cur_rect.shape[:2] or not mask.any():
        return "mask_review"
    residual = cur_rect.copy()
    residual[mask] = ref_rect[mask]
    extra = observe(ref_rect, residual)
    if extra is None:
        return "clear"
    if extra_cfg and extra_cfg.get("enabled", False):
        area = getattr(extra.region, "area_mm2", None)
        if area is not None and area < float(extra_cfg["min_area_mm2"]):
            return "clear"
        # 두께(bbox 짧은 변)가 블록 반 칸보다 얇은 띠 = 확정 블록 윗변이 ref 와 몇 mm 어긋난 자국 (트러블슈팅 57)
        thin = float(extra_cfg.get("min_thickness_mm", 0) or 0)
        box = getattr(extra.region, "bbox_mm", None)
        if thin > 0 and box is not None and min(box[2] - box[0], box[3] - box[1]) < thin:
            return "clear"
    return "extra_change_review"


def self_test():
    from types import SimpleNamespace as N

    from assembleguide.verify.placement import can_advance

    def pair(i):
        return N(time_s=i / 30, top=N(index=i))

    w = StableWindow(1 / 30, 1)
    ends = [w.feed(pair(i), True) for i in range(1, 10)]
    assert ends[-1] == "sample_limit" and [p.top.index for p in w.samples] == [1, 3, 5, 7, 9]
    w = StableWindow(1 / 30, 1)
    w.feed(pair(1), True)
    assert w.feed(pair(2), False) == "hand_or_motion"
    w = StableWindow(1 / 30, 1)
    w.feed(pair(1), True)
    assert w.feed(pair(3), True) == "gap_or_new_request"
    w = StableWindow(1 / 30, 1)
    w.feed(pair(1), True)
    assert w.feed(pair(2), True, True) == "gap_or_new_request"
    w = StableWindow(1 / 30, 1, duration=0.04)
    w.feed(pair(1), True)
    w.feed(pair(2), True)
    assert w.feed(pair(3), True) == "window_end"
    assert can_advance("CORRECT", 3, 5, 3)
    assert not can_advance("UNKNOWN", 5, 5, 5)
    assert not can_advance("CORRECT", 2, 5, 2)
    assert not can_advance("CORRECT", 3, 5, 2)
    # Retry sequence: accept first, reject next, retry same reference, then accept.
    accepted = 0
    ref = 0
    for ok, nc, guard, intr, index, expected_state in [
        (True, False, True, False, 10, (1, 10)),
        (False, False, True, False, 20, (1, 10)),
        (True, False, False, False, 30, (1, 10)),
        (False, True, True, False, 40, (1, 10)),
        (True, False, True, True, 50, (1, 10)),
        (True, False, True, False, 60, (2, 60)),
    ]:
        if retry_action(ok, nc, guard, intr) == "simulated_accept":
            accepted += 1
            ref = index
        assert (accepted, ref) == expected_state
    import numpy as np

    def fake_observe(ref, cur):
        mask = (cur > ref).any(axis=-1)
        if not mask.any():
            return None
        # test double emits first connected component (each active pixel separate here)
        coords = np.argwhere(mask)
        m = np.zeros_like(mask)
        m[tuple(coords[0])] = True
        return N(region=N(mask=m, touches_edge=False))

    empty = np.zeros((4, 4, 3), dtype=np.uint8)
    one = empty.copy()
    one[1, 1] = 100
    two = one.copy()
    two[3, 3] = 100
    assert change_guard(empty, one, fake_observe) == "clear"
    assert change_guard(one, empty, fake_observe) == "reverse_change_review"
    assert change_guard(empty, two, fake_observe) == "extra_change_review"
    assert change_guard(one, one, fake_observe) == "clear"
    assert change_guard(None, one, fake_observe) == "board_unavailable"
    rcfg = dict(ignore_occluded=True, min_area_mm2=0, adjacent_mm=1, covered_frac=0.5)
    under = one.copy()
    under[1, 1] = (0, 0, 50)  # 아래 블록이 다른 색 새 블록에 덮임: 사라짐+생김이 같은 칸
    under[1, 2] = (0, 0, 200)
    assert change_guard(one, under, fake_observe) == "reverse_change_review"
    assert change_guard(one, under, fake_observe, rcfg) != "reverse_change_review"
    assert change_guard(one, empty, fake_observe, rcfg) == "reverse_change_review"

    def sized(ref, cur):  # 영역 면적(mm²) = 픽셀 수
        o = fake_observe(ref, cur)
        if o is not None:
            o.region.area_mm2 = float(o.region.mask.sum())
        return o

    # 남은 변화(1 px)가 문턱 미만이면 무시, 이상이면 그대로 보류 (트러블슈팅 50)
    assert change_guard(empty, two, sized, extra_cfg=dict(enabled=True, min_area_mm2=2)) == "clear"
    assert (
        change_guard(empty, two, sized, extra_cfg=dict(enabled=True, min_area_mm2=1))
        == "extra_change_review"
    )
    def banded(ref, cur):  # 남은 변화를 가로로 긴 얇은 띠(폭 100, 두께 3 mm)로 보고
        o = sized(ref, cur)
        if o is not None:
            o.region.bbox_mm = (0.0, 0.0, 100.0, 3.0)
        return o

    xcfg = dict(enabled=True, min_area_mm2=1)
    assert change_guard(empty, two, banded, extra_cfg=xcfg) == "extra_change_review"
    assert change_guard(empty, two, banded, extra_cfg=dict(xcfg, min_thickness_mm=8)) == "clear"
    assert change_guard(empty, two, banded, extra_cfg=dict(xcfg, min_thickness_mm=2)) == "extra_change_review"
    assert guard_is_minor(5, 1, 3, 0.6) and not guard_is_minor(5, 3, 3, 0.6)
    assert not guard_is_minor(5, 1, 3, 0.6, enabled=False) and not guard_is_minor(5, 0, 3, 0.6)
    print("SELF TEST OK: 29 checks (window, retry, reference retention, change guard)")


class StageTimes:
    def __init__(self):
        self.seconds = Counter()
        self.calls = Counter()

    @contextmanager
    def measure(self, name):
        t = time.perf_counter()
        try:
            yield
        finally:
            self.seconds[name] += time.perf_counter() - t
            self.calls[name] += 1

    def report(self):
        return {
            k: {"seconds": v, "calls": self.calls[k], "mean_ms": 1000 * v / self.calls[k]}
            for k, v in sorted(self.seconds.items(), key=lambda kv: -kv[1])
        }

    def call(self, name, func, *args, **kwargs):
        with self.measure(name):
            return func(*args, **kwargs)

    def iterate(self, source):
        it = iter(source)
        while True:
            try:
                with self.measure("video_decode_pair"):
                    pair = next(it)
            except StopIteration:
                return
            yield pair


def hand_frame(frame, max_side):
    if not max_side:
        return frame
    import cv2

    h, w = frame.image.shape[:2]
    if max(h, w) <= max_side:
        return frame
    scale = max_side / max(h, w)
    return replace(
        frame,
        image=cv2.resize(
            frame.image,
            (max(1, round(w * scale)), max(1, round(h * scale))),
            interpolation=cv2.INTER_AREA,
        ),
    )


@contextmanager
def parallel_hand_detectors(factory, model):
    """TOP on calling thread, SIDE on a dedicated single worker.

    Create, invoke and close each MediaPipe tracker on its own thread.
    Wait for both views of a pair before advancing, so no frame reordering.
    Exceptions propagate; never replace a failed detection with no-hand.
    """
    with (
        ExitStack() as top_stack,
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="side-hand") as worker,
    ):
        top = factory(top_stack, model)
        side_stack = ExitStack()
        try:
            side = worker.submit(factory, side_stack, model).result()

            def detect(top_frame, side_frame):
                side_future = worker.submit(side.detect, side_frame)
                try:
                    tr = top.detect(top_frame)
                finally:
                    wait([side_future])
                return tr, side_future.result()

            yield detect
        finally:
            # Queued after any in-flight SIDE inference, even on interrupt.
            worker.submit(side_stack.close).result()


def parallel_self_test():
    import threading

    barrier = threading.Barrier(2, timeout=5)
    created, closed = [], []

    class Fake:
        def __init__(self, stack, model):
            self.owner = threading.get_ident()
            self.frames = []
            self.role = len(created)
            created.append(self)

            def close():
                assert threading.get_ident() == self.owner
                closed.append(self.role)

            stack.callback(close)

        def detect(self, frame):
            assert threading.get_ident() == self.owner
            self.frames.append(frame)
            barrier.wait()
            if frame == "fail":
                raise RuntimeError("injected detector failure")
            return frame, self.role

    with parallel_hand_detectors(Fake, None) as detect:
        assert detect(1, 11) == ((1, 0), (11, 1))
        assert detect(2, 12) == ((2, 0), (12, 1))
        assert created[0].owner != created[1].owner
        try:
            detect(3, "fail")
        except RuntimeError as exc:
            assert str(exc) == "injected detector failure"
        else:
            raise AssertionError("SIDE error must propagate")
    assert created[0].frames == [1, 2, 3] and created[1].frames == [11, 12, "fail"]
    assert sorted(closed) == [0, 1]
    print("PARALLEL SELF TEST OK: overlap, thread ownership, ordering, error propagation, cleanup")


def should_render(snapshot, preview, n, stride):
    return snapshot or (preview and n % stride == 0)


def compare_runs(old, new):
    keys = (
        "request_id",
        "step_before",
        "step_after",
        "reference_top_before",
        "reference_top_after",
        "samples",
        "votes",
        "verdict",
        "errors",
        "window_stop",
        "guard_review",
        "action",
        "assembly_verdict",
    )

    def rows(p):
        with (p / "step_verdicts.csv").open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    def load(p):
        return json.loads((p / "realtime_summary.json").read_text(encoding="utf-8-sig"))

    a, b = rows(old), rows(new)
    x, y = load(old), load(new)
    diffs = []
    for i in range(max(len(a), len(b))):
        if i >= len(a) or i >= len(b):
            diffs.append({"row": i + 1, "reason": "missing row"})
            continue
        d = {k: [a[i].get(k), b[i].get(k)] for k in keys if a[i].get(k) != b[i].get(k)}
        for k in ("request_time_s", "decision_video_time_s"):
            av, bv = a[i].get(k), b[i].get(k)
            if av != bv and (not av or not bv or abs(float(av) - float(bv)) > 1e-6):
                d[k] = [av, bv]
        if d:
            diffs.append({"row": i + 1, "differences": d})
    summary_keys = (
        "video_pair",
        "processed_pairs",
        "requests",
        "simulated_accepted_steps",
        "counts",
        "side_offset_s",
        "plate_surface_z_mm",
        "initial_pair",
        "calibration_status",
        "assembly_verdict",
    )
    sd = {k: [x.get(k), y.get(k)] for k in summary_keys if x.get(k) != y.get(k)}
    complete = all(z.get("stop_reason") == "eof" and z.get("error") is None for z in (x, y))
    fps0, fps1 = x.get("processed_pairs_per_second"), y.get("processed_pairs_per_second")
    result = dict(
        completed_both=complete,
        decision_trace_equal=complete and not diffs and not sd,
        summary_differences=sd,
        decision_differences=diffs,
        baseline_fps=fps0,
        new_fps=fps1,
        speedup=fps1 / fps0 if fps0 and fps1 else None,
        limitation="Same trace on this recording is not proof of general accuracy or live performance.",
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return result


WINDOW = "AssembleGuide | demo"
VIEW_W, VIEW_H = 1280, 800
TOP_BOX = (32, 118, 544, 382)
DEFAULT_VIEW_SIZE = (1600, 1000)
BUTTONS = {
    "pause": (400, 737, 550, 782),
    "restart": (565, 737, 715, 782),
    "stop": (730, 737, 880, 782),
    "blink": (1080, 737, 1256, 782),
}


def dpi_aware():
    """Avoid Windows bitmap scaling; must run before creating any windows."""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        if ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
            return
    except (AttributeError, OSError):
        pass
    try:
        import ctypes

        ctypes.windll.user32.SetProcessDPIAware()
    except (AttributeError, OSError):
        pass


def view_size_for(width, height):
    scale = min(width / VIEW_W, height / VIEW_H, 2.0)
    # Keep the original 8:5 aspect ratio with integer pixel dimensions.
    units = max(1, round(scale * 160))
    return 8 * units, 5 * units


class DisplayCV:
    """Draw UI primitives at native display resolution, in logical coordinates."""

    def __init__(self, canvas):
        import cv2

        self.cv = cv2
        self.s = canvas.shape[1] / VIEW_W

    def __getattr__(self, name):
        return getattr(self.cv, name)

    def pt(self, p):
        return tuple(round(v * self.s) for v in p)

    def thick(self, t):
        return max(1, round(t * self.s)) if t > 0 else t

    def rectangle(self, im, p, q, c, t=1, *a, **kw):
        return self.cv.rectangle(im, self.pt(p), self.pt(q), c, self.thick(t), *a, **kw)

    def circle(self, im, p, r, c, t=1, *a, **kw):
        return self.cv.circle(im, self.pt(p), max(1, round(r * self.s)), c, self.thick(t), *a, **kw)

    def line(self, im, p, q, c, t=1, *a, **kw):
        return self.cv.line(im, self.pt(p), self.pt(q), c, self.thick(t), *a, **kw)

    def arrowedLine(self, im, p, q, c, t=1, *a, **kw):
        return self.cv.arrowedLine(im, self.pt(p), self.pt(q), c, self.thick(t), *a, **kw)

    def ellipse(self, im, p, axes, angle, start, end, c, t=1, *a, **kw):
        return self.cv.ellipse(
            im, self.pt(p), self.pt(axes), angle, start, end, c, self.thick(t), *a, **kw
        )

    def fillConvexPoly(self, im, pts, c, *a, **kw):
        import numpy as np

        return self.cv.fillConvexPoly(im, np.rint(pts * self.s).astype(np.int32), c, *a, **kw)

    def putText(self, im, text, p, font, sz, c, t=1, *a, **kw):
        return self.cv.putText(im, text, self.pt(p), font, sz * self.s, c, self.thick(t), *a, **kw)

    def getTextSize(self, text, font, sz, t):
        (w, h), base = self.cv.getTextSize(text, font, sz * self.s, self.thick(t))
        return (round(w / self.s), round(h / self.s)), round(base / self.s)


def rounded_rect(canvas, x, y, w, h, color, radius=10):
    cv2 = DisplayCV(canvas)
    r = max(0, min(radius, w // 2, h // 2))
    cv2.rectangle(canvas, (x + r, y), (x + w - r, y + h), color, -1)
    cv2.rectangle(canvas, (x, y + r), (x + w, y + h - r), color, -1)
    for cx, cy in ((x + r, y + r), (x + w - r, y + r), (x + r, y + h - r), (x + w - r, y + h - r)):
        cv2.circle(canvas, (cx, cy), r, color, -1, cv2.LINE_AA)


def fit_rect(shape, box):
    h, w = shape[:2]
    x, y, bw, bh = box
    scale = min(bw / w, bh / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    return x + (bw - nw) // 2, y + (bh - nh) // 2, nw, nh


def warning_kind(held, verdict, tracked, target):
    if not (held and tracked and target is not None):
        return None
    if verdict.startswith("WRONG_") or verdict == "MULTIPLE_ERRORS":
        return "wrong"
    return "review"


def warning_polygon(frame, pose, target, camera, height, z, max_error, stud_mm=16.0):
    """UI-only projection, following geometry.render_guidance's 3D/2D fallback."""
    import cv2
    import numpy as np

    if target is None or not pose.ok or pose.stale:
        return None, None
    pose3d = None
    poly = None
    if camera is not None:
        from assembleguide.ar.overlay3d import placement_polygon_3d
        from assembleguide.board.pose3d import estimate_pose3d

        pose3d = estimate_pose3d(frame, camera)
        err = pose3d.reprojection_error_px
        if pose3d.ok and err is not None and np.isfinite(err) and err <= max_error:
            try:
                poly = placement_polygon_3d(
                    target, pose3d, camera, block_height_mm=height, plate_surface_z_mm=z
                )
            except ValueError:
                pass
    if poly is None:
        x, y, sx, sy = target.x, target.y, target.sx, target.sy
        mm = np.float32([[x, y], [x + sx, y], [x + sx, y + sy], [x, y + sy]]) * stud_mm
        try:
            poly = cv2.perspectiveTransform(mm.reshape(1, -1, 2), np.linalg.inv(pose.H))[0]
        except (ValueError, np.linalg.LinAlgError, cv2.error):
            return None, pose3d
    poly = np.asarray(poly, dtype=float).reshape(-1, 2)
    if len(poly) < 3 or not np.isfinite(poly).all():
        return None, pose3d
    return poly, pose3d


def warning_color(kind, seconds, blink=True):
    if kind == "wrong":
        return (38, 45, 255) if not blink or int(seconds * 2) % 2 == 0 else (24, 29, 148)
    if kind == "review":
        return (42, 170, 255)
    return None


class TargetStrokeCV:
    """Isolated cv2 facade for the existing A overlay. Change only the color
    argument of a matching target outline, never thickness, points or line type.
    No global cv2 monkey patch; other threads / inference are unaffected.
    """

    def __init__(self, polygon, color):
        import cv2
        import numpy as np

        self.cv = cv2
        self.poly = np.asarray(polygon, dtype=float).reshape(-1, 2)
        self.color = color
        self.hits = 0

    def __getattr__(self, name):
        return getattr(self.cv, name)

    def matches(self, points):
        import numpy as np

        p = np.asarray(points, dtype=float).reshape(-1, 2)
        q = self.poly
        if len(p) == len(q) + 1 and np.linalg.norm(p[0] - p[-1]) <= 2.0:
            p = p[:-1]
        if len(p) != len(q):
            return False
        # Tolerate integer truncation and reversed / cyclic vertex ordering.
        for v in (q, q[::-1]):
            for shift in range(len(q)):
                if np.max(np.abs(p - np.roll(v, shift, axis=0))) <= 2.5:
                    return True
        return False

    def edge_matches(self, p1, p2):
        import numpy as np

        p = np.asarray([p1, p2], dtype=float)
        q = self.poly
        return any(
            np.max(np.abs(p - v)) <= 2.5 or np.max(np.abs(p - v[::-1])) <= 2.5
            for v in (np.asarray([q[i], q[(i + 1) % len(q)]]) for i in range(len(q)))
        )

    def polylines(self, img, pts, isClosed, color, thickness=1, lineType=8, shift=0):
        import numpy as np

        if isClosed and thickness > 0:
            # Each original contour keeps its original coordinates, width and AA.
            contours = list(pts) if not (isinstance(pts, np.ndarray) and pts.ndim == 2) else [pts]
            matched = [self.matches(np.asarray(p, dtype=float) / (1 << shift)) for p in contours]
            if any(matched):
                for p, hit in zip(contours, matched):
                    self.hits += int(hit)
                    self.cv.polylines(
                        img, [p], isClosed, self.color if hit else color, thickness, lineType, shift
                    )
                return img
        return self.cv.polylines(img, pts, isClosed, color, thickness, lineType, shift)

    def line(self, img, pt1, pt2, color, thickness=1, lineType=8, shift=0):
        import numpy as np

        if thickness > 0 and self.edge_matches(
            np.asarray(pt1) / (1 << shift), np.asarray(pt2) / (1 << shift)
        ):
            color = self.color
            self.hits += 1
        return self.cv.line(img, pt1, pt2, color, thickness, lineType, shift)

    def rectangle(self, img, pt1, pt2, color, thickness=1, lineType=8, shift=0):
        import numpy as np

        x, y = pt1
        u, v = pt2
        if thickness > 0 and self.matches(
            np.asarray([[x, y], [u, y], [u, v], [x, v]]) / (1 << shift)
        ):
            color = self.color
            self.hits += 1
        return self.cv.rectangle(img, pt1, pt2, color, thickness, lineType, shift)


def clone_with_cv(draw, proxy):
    """Copy the overlay's function globals, including same-module helpers.
    The installed overlay.py itself is never modified.
    """
    from types import FunctionType

    import cv2

    env = dict(draw.__globals__)
    for key, value in tuple(env.items()):
        if value is cv2:
            env[key] = proxy
        elif any(value is getattr(cv2, n) for n in ("polylines", "line", "rectangle")):
            name = next(n for n in ("polylines", "line", "rectangle") if value is getattr(cv2, n))
            env[key] = getattr(proxy, name)
    for key, value in tuple(env.items()):
        if isinstance(value, FunctionType) and value.__globals__ is draw.__globals__:
            fn = FunctionType(
                value.__code__, env, value.__name__, value.__defaults__, value.__closure__
            )
            fn.__kwdefaults__ = value.__kwdefaults__
            env[key] = fn
    fn = FunctionType(draw.__code__, env, draw.__name__, draw.__defaults__, draw.__closure__)
    fn.__kwdefaults__ = draw.__kwdefaults__
    return fn


def render_warning_variant(renderer, frame, obs, target, total, kwargs, polygon, color):
    """Run A's original renderer with its original stroke, changing color only.
    Fail closed to normal guidance if the installed overlay is not compatible.
    """
    from types import FunctionType

    draw = renderer.__globals__.get("draw")
    if not isinstance(draw, FunctionType) or polygon is None:
        return None
    proxy = TargetStrokeCV(polygon, color)
    env = dict(renderer.__globals__)
    env["draw"] = clone_with_cv(draw, proxy)
    fn = FunctionType(
        renderer.__code__, env, renderer.__name__, renderer.__defaults__, renderer.__closure__
    )
    fn.__kwdefaults__ = renderer.__kwdefaults__
    result = fn(frame, obs, target, total, **kwargs)
    return result if proxy.hits else None


def top_display_height(image, raw_shape, pose):
    """Display-only trim of unused lower background; retain board and margin.
    If geometry or renderer shape is uncertain, preserve the complete image.
    """
    import cv2
    import numpy as np

    rh, rw = raw_shape[:2]
    oh, ow = image.shape[:2]
    if not pose.ok or pose.stale or ow != rw or oh < rh:
        return oh
    try:
        mm = np.float32([[[0, 0], [192, 0], [192, 96], [0, 96]]])
        corners = cv2.perspectiveTransform(mm, np.linalg.inv(pose.H))[0]
        if not np.isfinite(corners).all() or corners[:, 1].min() < 0 or corners[:, 1].max() >= rh:
            return oh
        end = max(round(0.70 * rh), round(corners[:, 1].max() + 0.20 * rh)) + (oh - rh)
        return end if end < 0.90 * oh else oh
    except (ValueError, np.linalg.LinAlgError, cv2.error):
        return oh


def draw_controls(canvas, paused=False, blink=True, final=False):
    cv2 = DisplayCV(canvas)
    display = canvas.copy()
    names = {
        "pause": "Resume" if paused else "Pause",
        "restart": "Restart",
        "stop": "Close" if final else "Stop",
        "blink": "Flash: ON [B]" if blink else "Flash: OFF [B]",
    }
    for key, (x, y, x2, y2) in BUTTONS.items():
        color = (71, 58, 45) if key != "blink" else (57, 48, 38)
        fg = (240, 237, 232) if not (key == "pause" and final) else (130, 126, 120)
        rounded_rect(display, x, y, x2 - x, y2 - y, color, 8)
        text = names[key]
        sz = 0.60 if key != "blink" else 0.50
        tw = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, sz, 1)[0][0]
        if key != "blink":
            tx = x + (x2 - x - tw - 25) // 2
            cx = tx + 8
            cy = y + 22
            if key == "pause":
                cv2.circle(display, (cx, cy), 9, fg, 1, cv2.LINE_AA)
                if paused:
                    cv2.fillConvexPoly(
                        display,
                        __import__("numpy").array(
                            [[cx - 3, cy - 5], [cx + 5, cy], [cx - 3, cy + 5]], dtype="int32"
                        ),
                        fg,
                        cv2.LINE_AA,
                    )
                else:
                    for dx in (-2, 2):
                        cv2.line(display, (cx + dx, cy - 4), (cx + dx, cy + 4), fg, 2, cv2.LINE_AA)
            elif key == "restart":
                cv2.ellipse(display, (cx, cy), (8, 8), 0, -70, 235, fg, 1, cv2.LINE_AA)
                cv2.line(display, (cx - 5, cy - 7), (cx - 9, cy - 8), fg, 1, cv2.LINE_AA)
                cv2.line(display, (cx - 9, cy - 8), (cx - 8, cy - 2), fg, 1, cv2.LINE_AA)
            else:
                cv2.rectangle(display, (cx - 6, cy - 6), (cx + 6, cy + 6), fg, 1, cv2.LINE_AA)
            tx += 25
        else:
            tx = x + (x2 - x - tw) // 2
        cv2.putText(display, text, (tx, y + 29), cv2.FONT_HERSHEY_SIMPLEX, sz, fg, 1, cv2.LINE_AA)
    return display


def build_user_view(
    top_image,
    side_image,
    *,
    accepted,
    total,
    target,
    anchored,
    state,
    verdict,
    held,
    review,
    tracked,
    time_s,
    final=False,
    plan=(),
    fps=None,
    view_size=(VIEW_W, VIEW_H),
    design_id="D01",
    confirmable=False,
    skippable=False,
):
    """Display only; never mutates inference frames or decisions."""
    import numpy as np

    vw, vh = view_size
    canvas = np.full((vh, vw, 3), (40, 30, 23), np.uint8)
    cv2 = DisplayCV(canvas)
    white = (247, 242, 238)
    muted = (194, 181, 164)
    blue = (246, 193, 85)
    green = (140, 211, 105)
    amber = (65, 180, 255)
    red = (96, 96, 255)
    panel_color = (66, 52, 41)
    inset = (53, 43, 33)
    brick_colors = {
        "R": (55, 65, 224),
        "B": (224, 120, 48),
        "Y": (32, 207, 245),
        "G": (82, 165, 65),
    }

    def label(text, x, y, size=0.60, color=white, thick=1):
        cv2.putText(
            canvas, str(text), (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, thick, cv2.LINE_AA
        )

    def panel(x, y, w, h):
        rounded_rect(canvas, x, y, w, h, panel_color, 12)

    def fit(im, box):
        x, y, w, h = fit_rect(im.shape, tuple(round(v * cv2.s) for v in box))
        interpolation = cv2.INTER_AREA if w <= im.shape[1] and h <= im.shape[0] else cv2.INTER_CUBIC
        canvas[y : y + h, x : x + w] = cv2.resize(im, (w, h), interpolation=interpolation)

    def brick(p, x, y, w, h, rotated=False):
        sx, sy = int(p.sx), int(p.sy)
        if rotated:
            sx, sy = sy, sx
        cell = min(w / max(sx, 1), h / max(sy, 1))
        bw, bh = round(sx * cell), round(sy * cell)
        x += int((w - bw) / 2)
        y += int((h - bh) / 2)
        col = brick_colors.get(p.block[0], muted)
        cv2.rectangle(canvas, (x, y), (x + bw, y + bh), col, -1)
        for j in range(sy):
            for i in range(sx):
                pos = (round(x + (i + 0.5) * cell), round(y + (j + 0.5) * cell))
                rad = max(2, round(cell * 0.30))
                cv2.circle(canvas, pos, rad, tuple(min(255, k + 32) for k in col), -1, cv2.LINE_AA)
                cv2.circle(canvas, pos, rad, tuple(max(0, k - 45) for k in col), 1, cv2.LINE_AA)

    label("AssembleGuide", 24, 41, 1.04, white, 2)
    label(f"{design_id}  /  RECORDED DEMO  /  NOT LIVE", 480, 38, 0.64, amber)
    label(f"{fps:.2f} pairs/s" if fps is not None else "-- pairs/s", 1082, 38, 0.58, muted)
    panel(24, 65, 560, 443)
    panel(600, 65, 656, 284)
    panel(600, 361, 656, 147)
    label("01  TOP / AR GUIDE", 40, 96, 0.69, white, 2)
    label(
        "Board tracked" if tracked else "Board not tracked - guide hidden",
        40,
        117,
        0.48,
        green if tracked else amber,
    )
    fit(top_image, TOP_BOX)
    if side_image is not None:
        label("02  SIDE / HEIGHT VIEW", 616, 96, 0.69, white, 2)
        fit(side_image, (616, 108, 624, 229))
    else:  # 트랙 2 (폰 상단만): 층은 상단 겹침 규칙
        label("02  TOP ONLY (PHONE)", 616, 96, 0.69, white, 2)
        label("No side camera: layer from top overlap", 616, 140, 0.55, muted)
        label("Layer 1 assembly recommended", 616, 170, 0.55, amber)
    label("03  REQUIRED BLOCK", 616, 386, 0.58, white, 2)
    label("04  TARGET ASSEMBLY", 1000, 386, 0.52, white, 2)
    if target is not None:
        brick(target, 620, 399, 104, 92)
        label(f"STEP {min(accepted+1,total)} / {target.block}", 738, 429, 0.77, blue, 2)
        label(
            (
                f"Grid ({target.x}, {target.y})  L{target.layer}  {target.rot} deg"
                if anchored
                else "Suggested first position"
            ),
            738,
            455,
            0.48,
            muted,
        )
        label("Place one block at a time", 738, 480, 0.48, muted)
    else:
        label("All steps simulated", 622, 451, 0.75, green, 2)
    # Target schematic (12x6 plate), matching TOP camera orientation.
    gx, gy, cell = 1120, 396, 8
    cv2.rectangle(canvas, (gx, gy), (gx + 6 * cell, gy + 12 * cell), (67, 116, 46), -1)
    for p in plan:
        x0 = gx + p.y * cell
        y0 = gy + (12 - p.x - p.sx) * cell
        x1 = x0 + p.sy * cell
        y1 = y0 + p.sx * cell
        col = brick_colors.get(p.block[0], muted)
        cv2.rectangle(canvas, (x0, y0), (x1 - 1, y1 - 1), col, -1)
        cv2.rectangle(canvas, (x0, y0), (x1 - 1, y1 - 1), (23, 24, 25), 1)
    label("Schematic", 1002, 489, 0.43, muted)
    # Full-width progress cards: completed / current / waiting.
    panel(24, 520, 1232, 106)
    label("Assembly progress", 42, 549, 0.68, white, 2)
    count = f"{accepted} / {total}"
    tw = cv2.getTextSize(count, cv2.FONT_HERSHEY_SIMPLEX, 0.73, 2)[0][0]
    label(count, 1237 - tw, 549, 0.73, white, 2)
    width = 1196 / max(1, total)
    for i in range(total):
        x = 42 + round(i * width)
        end = 42 + round((i + 1) * width) - 7
        col = (64, 87, 37) if i < accepted else (145, 86, 49) if i == accepted else (81, 69, 57)
        rounded_rect(canvas, x, 561, end - x, 52, col, 7)
        cx = (x + end) // 2
        cy = 575
        fg = (176, 225, 155) if i < accepted else (242, 235, 224)
        if i <= accepted:
            cv2.circle(canvas, (cx, cy), 8, fg, 1, cv2.LINE_AA)
            if i < accepted:
                cv2.line(canvas, (cx - 4, cy), (cx - 1, cy + 3), fg, 2, cv2.LINE_AA)
                cv2.line(canvas, (cx - 1, cy + 3), (cx + 4, cy - 4), fg, 2, cv2.LINE_AA)
            else:
                cv2.arrowedLine(
                    canvas, (cx - 4, cy), (cx + 4, cy), fg, 1, cv2.LINE_AA, tipLength=0.45
                )
        else:
            cv2.circle(canvas, (cx, cy), 7, fg, -1, cv2.LINE_AA)
        tag = plan[i].block if i < len(plan) else str(i + 1)
        tw = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)[0][0]
        label(tag, cx - tw // 2, 602, 0.50, white)
    kind = warning_kind(held, verdict, tracked, target)
    if final:
        heading = "VIDEO ENDED" if state == "EOF" else "SESSION STOPPED"
        hint = (
            "Simulation complete."
            if accepted == total
            else "Unresolved steps remain. Review diagnostic logs."
        )
        tint = green if state == "EOF" and accepted == total else amber
    elif held:
        heading = verdict.replace("_", " ") if kind == "wrong" else "REVIEW / RETRY"
        hint = (
            "Previous step not confirmed. Check it, then lift your hand."
            if "previous_step" in review
            else (
                "Restore last accepted board."
                if "reverse_change" in review
                else (
                    "Remove extra changes; retry one block."
                    if "extra_change" in review
                    else (
                        (
                            f'Move the { {"B":"blue","R":"red","Y":"yellow"}.get(target.block[0],"required") } block to the highlighted target.'
                            if target is not None
                            else "Move block to the highlighted target."
                        )
                        if verdict == "WRONG_POSITION"
                        else (
                            (
                                "Block looks similar. If correct, press C to confirm."
                                if confirmable
                                else "Use the required block."
                            )
                            if verdict == "WRONG_BLOCK"
                            else (
                                "Check the required layer."
                                if verdict == "WRONG_LAYER"
                                else (
                                    "Rotate block to the guided angle."
                                    if verdict == "WRONG_ORIENTATION"
                                    else "Check block, position and height; retry."
                                )
                            )
                        )
                    )
                )
            )
        )
        if skippable and not confirmable:
            hint += " S: skip step."
        tint = red if kind == "wrong" else amber
    elif not tracked:
        heading = "BOARD NOT TRACKED"
        hint = "Keep board markers visible."
        tint = amber
    elif target is None:
        heading = "SIMULATED COMPLETION"
        hint = "Full board not independently verified."
        tint = green
    elif state.upper() == "HAND_IN":
        heading = "HAND DETECTED"
        hint = "Move hands away after placing the block."
        tint = blue
    elif state.upper() == "SETTLING":
        heading = "STABILIZING"
        hint = "Keep the board still."
        tint = blue
    elif state.upper() == "JUDGING":
        heading = "CHECKING BLOCK"
        hint = "Wait for the multi-frame decision."
        tint = blue
    elif verdict == "CORRECT":
        heading = "PREVIOUS STEP ACCEPTED"
        hint = "Place the next block and move hands away."
        tint = green
    else:
        heading = "FOLLOW THE GUIDE"
        hint = "Place one block, then move hands away."
        tint = blue
    # Full-width status card, visually separate from controls.
    alert_bg = (
        (44, 39, 65)
        if held and kind == "wrong" and not final
        else (44, 54, 63) if tint == amber else (54, 62, 40) if tint == green else inset
    )
    rounded_rect(canvas, 24, 638, 1232, 82, alert_bg, 10)
    cv2.circle(canvas, (48, 659), 9, tint, 1, cv2.LINE_AA)
    label("!" if tint in (red, amber) else "i", 45, 664, 0.48, tint, 1)
    label(heading, 66, 664, 0.70, tint, 2)
    label(hint, 42, 690, 0.57, white)
    label(f"Last: {verdict}  |  Gate: {state.upper()}", 42, 709, 0.40, muted)
    label(f"Video {time_s:.2f}s", 24, 755, 0.48, muted)
    label("Result: PENDING", 24, 775, 0.43, muted)
    return canvas


class PreviewControls:
    """OpenCV UI only. Pause never feeds extra frames into the AI pipeline."""

    def __init__(self):
        self.paused = False
        self.live_mode = False
        self.live_pause_requested = False
        self.blink = True
        self.restart = False
        self.stop = False
        self.confirm_requested = False  # 작업자 '맞음' 확인 (c 키, 트러블슈팅 38)
        self.skip_requested = False  # 작업자 '넘어가기' (s 키, 트러블슈팅 40)
        self.canvas = None
        self.alternate = None
        self.kind = None
        self.final = False
        self.signature = None
        self.builder = None
        self.warning_start = time.monotonic()

    def open(self):
        import cv2

        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        size = DEFAULT_VIEW_SIZE
        if sys.platform == "win32":
            try:
                import ctypes

                u = ctypes.windll.user32
                size = view_size_for(u.GetSystemMetrics(0) * 0.95, u.GetSystemMetrics(1) * 0.86)
            except (AttributeError, OSError):
                pass
        cv2.resizeWindow(WINDOW, *size)
        cv2.moveWindow(WINDOW, 20, 20)
        cv2.setMouseCallback(WINDOW, self.mouse)

    def mouse(self, event, x, y, flags, param):
        import cv2

        if event != cv2.EVENT_LBUTTONUP or self.canvas is None:
            return
        x = x * VIEW_W / self.canvas.shape[1]
        y = y * VIEW_H / self.canvas.shape[0]
        for key, (x0, y0, x1, y1) in BUTTONS.items():
            if x0 <= x <= x1 and y0 <= y <= y1:
                self.action(key)
                break

    def action(self, key):
        if key == "pause" and not self.final:
            if self.live_mode:
                self.live_pause_requested = True
                self.stop = True
                print(
                    "Live pause: stopped safely. Relaunch to continue.",
                    flush=True,
                )
            else:
                self.paused = not self.paused
        elif key == "restart":
            self.restart = True
            self.stop = True
        elif key == "stop":
            self.stop = True
        elif key == "confirm":
            self.confirm_requested = True
        elif key == "skip":
            self.skip_requested = True
        elif key == "blink":
            self.blink = not self.blink

    def native_size(self):
        import cv2

        try:
            _, _, w, h = cv2.getWindowImageRect(WINDOW)
            if w >= 320 and h >= 200:
                return view_size_for(w, h)
        except (AttributeError, cv2.error):
            pass
        return DEFAULT_VIEW_SIZE

    def update(self, canvas, alternate, kind, final=False, builder=None):
        if kind != self.kind:
            self.warning_start = time.monotonic()
        self.canvas, self.alternate, self.kind, self.final = canvas, alternate, kind, final
        self.builder = builder
        if final:
            self.paused = False
        self.signature = None

    def display(self, force=False):
        import cv2

        if self.canvas is None:
            return
        if self.builder is not None and (self.paused or self.final):
            size = self.native_size()
            if size != self.canvas.shape[1::-1]:
                self.canvas, self.alternate = self.builder(size)
                self.signature = None
        elapsed = time.monotonic() - self.warning_start
        # Blink stays static when paused/final, and can be disabled with B.
        animate = self.blink and not self.paused and not self.final
        phase = int(elapsed * 2) % 2 if animate and self.kind == "wrong" else 0
        sig = (phase, self.paused, self.blink, self.final)
        if force or self.signature != sig:
            canvas = self.alternate if phase and self.alternate is not None else self.canvas
            cv2.imshow(WINDOW, draw_controls(canvas, self.paused, self.blink, self.final))
            self.signature = sig

    def poll(self):
        import cv2

        if self.canvas is None:
            return self.stop
        while not self.stop:
            self.display()
            key = cv2.waitKey(50 if self.paused or self.final else 1) & 255
            if key in (ord("q"), ord("Q"), 27):
                self.action("stop")
            elif key == 32:
                self.action("pause")
            elif key in (ord("r"), ord("R")):
                self.action("restart")
            elif key in (ord("b"), ord("B")):
                self.action("blink")
            elif key in (ord("c"), ord("C")):
                self.action("confirm")
            elif key in (ord("s"), ord("S")):
                self.action("skip")
            try:
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    self.stop = True
            except cv2.error:
                self.stop = True
            if not (self.paused or self.final):
                break
        return self.stop


def ui_self_test():
    from types import SimpleNamespace as N

    import numpy as np

    top = np.zeros((192, 108, 3), np.uint8)
    side = np.zeros((108, 192, 3), np.uint8)
    target = N(block="B2x2", x=5, y=1, sx=2, sy=2, layer=1, rot=0)
    args = dict(
        accepted=1,
        total=5,
        target=target,
        anchored=True,
        state="idle",
        verdict="CORRECT",
        held=False,
        review="",
        tracked=True,
        time_s=4.0,
        plan=[target],
    )
    good = build_user_view(top, side, **args)
    assert good.shape == (VIEW_H, VIEW_W, 3) and good.dtype == np.uint8
    bad = build_user_view(top, side, **dict(args, held=True, verdict="WRONG_POSITION"))
    assert not np.array_equal(good, bad)
    assert not np.array_equal(
        good,
        build_user_view(top, side, **dict(args, final=True, state="EOF", accepted=5, target=None)),
    )
    assert not top.any() and not side.any()
    assert warning_kind(True, "WRONG_POSITION", True, target) == "wrong"
    assert warning_kind(True, "MULTIPLE_ERRORS", True, target) == "wrong"
    assert warning_kind(True, "UNKNOWN", True, target) == "review"
    assert warning_kind(False, "CORRECT", True, target) is None
    assert warning_kind(True, "WRONG_POSITION", False, target) is None
    assert warning_kind(True, "WRONG_POSITION", True, None) is None
    assert warning_color("wrong", 0) != warning_color("wrong", 0.51)
    assert warning_color("wrong", 0, False) == warning_color("wrong", 0.51, False)
    assert warning_color("review", 0) == warning_color("review", 0.51)
    poly, _ = warning_polygon(top, N(ok=True, stale=False, H=np.eye(3)), target, None, 19.2, 0, 2)
    assert np.allclose(poly, [[80, 16], [112, 16], [112, 48], [80, 48]])
    assert warning_polygon(top, N(ok=False, stale=False), target, None, 19.2, 0, 2) == (None, None)
    # Same source outline, different color arguments; no extra border pixels.
    import cv2

    q = np.int32([[20, 20], [75, 20], [75, 75], [20, 75]])
    original = np.zeros((100, 100, 3), np.uint8)
    bright = original.copy()
    dim = original.copy()
    cv2.polylines(original, [q], True, (255, 255, 0), 2, cv2.LINE_8)
    for im, color in ((bright, warning_color("wrong", 0)), (dim, warning_color("wrong", 0.51))):
        proxy = TargetStrokeCV(q, color)
        proxy.polylines(im, [q], True, (255, 255, 0), 2, cv2.LINE_8)
        assert proxy.hits == 1
        assert np.array_equal(im.any(axis=2), original.any(axis=2))
    assert not np.array_equal(bright, dim)
    assert not np.array_equal(bright, original)
    proxy = TargetStrokeCV(q, warning_color("wrong", 0))
    other = np.zeros_like(original)
    proxy.polylines(other, [q + 10], True, (255, 255, 0), 2, cv2.LINE_8)
    assert proxy.hits == 0
    assert view_size_for(1600, 1000) == (1600, 1000)
    hd = build_user_view(top, side, **args, view_size=(1600, 1000))
    assert hd.shape == (1000, 1600, 3)
    assert draw_controls(hd).shape == hd.shape
    # Test actual native-resolution mouse coordinate mapping.
    ctrl = PreviewControls()
    ctrl.canvas = hd
    ctrl.mouse(cv2.EVENT_LBUTTONUP, round(475 * 1.25), round(760 * 1.25), 0, None)
    assert ctrl.paused
    # Test projection failure preserves full video.
    assert top_display_height(top, top.shape, N(ok=False, stale=False)) == top.shape[0]
    assert not np.array_equal(draw_controls(good, False), draw_controls(good, True))
    c = PreviewControls()
    c.action("pause")
    assert c.paused
    c.action("pause")
    assert not c.paused
    c.action("blink")
    assert not c.blink
    c.action("restart")
    assert c.stop and c.restart
    assert BUTTONS["pause"][0] + BUTTONS["stop"][2] == VIEW_W
    assert all(y >= 730 and y2 < VIEW_H for x, y, x2, y2 in BUTTONS.values())
    assert TOP_BOX[1] + TOP_BOX[3] < 520
    assert not np.array_equal(good[638:720], bad[638:720])
    print("HD UI SELF TEST OK: original-stroke color only, native layout, resize and controls")


def later_step_block(obs, plan, accepted: int) -> bool:
    """K프레임에서 가장 많이 본 블록이 지금 단계 블록이 아니라 뒤 단계 블록인지 (연쇄 오류 방지용)."""
    ids = Counter(o.brick_id for o in obs if o.change_detected and o.brick_id)
    if not ids or accepted >= len(plan):
        return False
    seen = ids.most_common(1)[0][0]
    return seen != plan[accepted].block and seen in {q.block for q in plan[accepted + 1 :]}


def pick_support(meta_rows: list[dict], block_id: str, shots: int) -> list[dict]:
    """D1 meta 행 중 블록의 앞쪽 놓기 shots 번에서 크롭 1장씩 (실험 2 'K번 놓기 등록'과 같은 단위)."""
    picked, seen = [], set()
    for row in meta_rows:
        if row["block_id"] != block_id or row["placement"] in seen:
            continue
        seen.add(row["placement"])
        picked.append(row)
        if len(picked) == shots:
            break
    return picked


def register_blocks(
    model, blocks: dict, d1_dir: Path, shots: int, read_image, use_registry: bool = True
) -> dict:
    """현장형 등록: 기존 블록은 미리 등록 파일(load_registry), 나머지(새 블록)는 D1 사진 + 실측 면적.

    → {블록 ID: '등록 방법'}. 실험 2 최종 구성(condition base_full)과 같은 방식.
    """
    from assembleguide.recog.d1_paths import (
        read_d1_meta, resolve_d1_image,
    )

    # use_registry=False: 기존 블록도 d1_dir 사진으로 등록 (예: 웹캠 크롭, 카메라가 바뀐 현장)
    done = {name: "registry" for name in model.load_registry()} if use_registry else {}
    meta = read_d1_meta(d1_dir)
    for block_id in blocks:
        if block_id in done:
            continue
        rows = pick_support(meta, block_id, shots)
        if len(rows) != shots:
            raise ValueError(f"{block_id}: D1 등록 사진이 {shots}번 놓기만큼 없음 ({len(rows)})")
        images = [
            read_image(resolve_d1_image(d1_dir, r["path"]))
            for r in rows
        ]
        model.register(block_id, images, [float(r["area_mm2"]) for r in rows])
        done[block_id] = f"d1_{shots}shot"
    return done


def live_support(meta_rows: list[dict], block_id: str, shots: int, min_shots: int) -> list[dict]:
    """현장 등록(폰 앱에서 찍은) 사진 중 최근 shots 장. min_shots 장 미만이면 [] (= 기존 등록 유지)."""
    rows = [r for r in meta_rows if r["block_id"] == block_id][-shots:]
    return rows if len(rows) >= min_shots else []


def register_live(model, blocks: dict, live_dir: Path, shots: int, min_shots: int, read_image) -> dict:
    """현장 등록 사진이 있는 블록은 그 사진으로 다시 등록 (덮어씀, 재학습 없음, 트러블슈팅 56).

    → {블록 ID: 'live_N장'}. 폴더나 meta.csv 가 없으면 {} (예전 그대로).
    """
    from assembleguide.recog.d1_paths import resolve_d1_image

    meta = Path(live_dir) / "meta.csv"
    if not meta.is_file():
        return {}
    with meta.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    done = {}
    for block_id in blocks:
        use = live_support(rows, block_id, shots, min_shots)
        if not use:
            continue
        images = [read_image(resolve_d1_image(live_dir, r["path"])) for r in use]
        model.register(block_id, images, [float(r["area_mm2"]) for r in use])
        done[block_id] = f"live_{len(use)}shot"
    return done


LIVE_BLOCKS_FILE = "blocks_live.yaml"
LIVE_BLOCK_ID = re.compile(r"^([RBYWK])(\d)x(\d)([SC]?)$")
LIVE_SHAPES = {"": "brick", "S": "slope", "C": "round"}


def parse_block_id(block_id: str) -> dict:
    """현장 추가 블록 ID → 블록 정보 (ID 규칙 {색}{짧은변}x{긴변}{형태}, 판 초록 G 제외). 틀리면 ValueError."""
    m = LIVE_BLOCK_ID.match(block_id or "")
    if not m:
        raise ValueError(f"ID 규칙 {{색 R/B/Y/W/K}}{{짧은변}}x{{긴변}}{{형태 없음/S/C}} 아님: {block_id!r} (예 R2x3S)")
    color, a, b, form = m.groups()
    w, h = int(a), int(b)
    if not (1 <= w <= h <= 8):
        raise ValueError(f"크기는 짧은변 x 긴변, 1~8칸: {block_id}")
    return {"id": block_id, "color": color, "w": w, "h": h, "shape": LIVE_SHAPES[form], "role": "live"}


def load_live_blocks(live_dir: Path) -> dict:
    """폰 앱에서 새로 추가한 블록 (live_dir/blocks_live.yaml, 없으면 {})."""
    import yaml

    path = Path(live_dir) / LIVE_BLOCKS_FILE
    if not path.is_file():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {b["id"]: parse_block_id(b["id"]) for b in data.get("blocks") or []}


def session_of(top_path: Path, side_path: Path) -> str:
    """{세션}_TOP.mp4 · {세션}_SIDE.mp4 → 세션 ID. 이름이 짝이 안 맞으면 ValueError."""
    top_path, side_path = Path(top_path), Path(side_path)
    if not top_path.name.endswith("_TOP.mp4"):
        raise ValueError(f"상단 영상 이름은 {{세션}}_TOP.mp4 여야 함: {top_path.name}")
    session = top_path.name.removesuffix("_TOP.mp4")
    if side_path.name != session + "_SIDE.mp4":
        raise ValueError(
            f"측면 영상이 같은 세션이 아님: {side_path.name} (기대 {session}_SIDE.mp4)"
        )
    return session


def target_corners_px(H, target, stud_mm: float) -> list[list[float]] | None:
    """다음 블록 자리(판 mm 사각형) → 영상 픽셀 꼭짓점 4개 (H = 영상 픽셀 → 판 mm)."""
    import cv2
    import numpy as np

    if H is None:
        return None
    x0, y0 = target.x * stud_mm, target.y * stud_mm
    x1, y1 = (target.x + target.sx) * stud_mm, (target.y + target.sy) * stud_mm
    mm = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]).reshape(-1, 1, 2)
    px = cv2.perspectiveTransform(mm, np.linalg.inv(H)).reshape(-1, 2)
    return [[round(float(u), 1), round(float(v), 1)] for u, v in px]


def top_session(top_path: Path) -> str:
    """{세션}_TOP.mp4 → 세션 ID (상단만 쓰는 트랙 2)."""
    name = Path(top_path).name
    if not name.endswith("_TOP.mp4"):
        raise ValueError(f"상단 영상 이름은 {{세션}}_TOP.mp4 여야 함: {name}")
    return name.removesuffix("_TOP.mp4")


def open_source(top_path: Path, side_path: Path | None, offset: float, max_skew_ms: float):
    """영상 입력: 측면이 있으면 상단·측면 짝, 없으면 상단만(트랙 2, pair.side = None)."""
    from assembleguide.common.video_source import PairedFileSource, TopOnlyFileSource

    if side_path is None:
        return TopOnlyFileSource(top_path)
    return PairedFileSource(top_path, side_path, offset, max_skew_ms)


def lifted_overlap(mask, grid, pose, pose3d, camera, height_mm, footprints_mm, n_points=400):
    """펴진 영상의 블록 마스크를 '윗면이 height_mm 높이'라고 보고 원근을 되돌린 뒤 확정 블록 발자국 안에 든 비율.

    2층 블록은 카메라에 가까워 펴진 영상에서 바깥쪽(카메라 바로 아래에서 먼 쪽)으로 밀려 보인다 → 평면 그대로
    겹침을 재면 아래 블록 밖으로 삐져나온 것처럼 보여 1층으로 판정됨 (트러블슈팅 44, D02_P3_01 6단계 0.41).
    """
    import numpy as np

    from assembleguide.ar.overlay import project_points
    from assembleguide.board.pose3d import pixel_to_board

    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return 0.0
    idx = np.linspace(0, len(xs) - 1, min(n_points, len(xs))).astype(int)
    pts = np.array([grid.px_to_mm(u, v) for u, v in zip(xs[idx], ys[idx])], dtype=np.float64)
    pix = project_points(pts, pose)
    xy = np.array([pixel_to_board(tuple(q), height_mm, pose3d, camera) for q in pix])
    inside = np.zeros(len(xy), bool)
    for x0, y0, x1, y1 in footprints_mm:
        inside |= (xy[:, 0] >= x0) & (xy[:, 0] < x1) & (xy[:, 1] >= y0) & (xy[:, 1] < y1)
    return float(inside.mean())


def load_calibration(path: Path) -> dict:
    """카메라 보정 YAML 읽기."""
    import yaml

    return yaml.safe_load(Path(path).read_text(encoding="utf-8-sig"))


def default_side_offset(cal: dict, session: str) -> float | None:
    """보정 파일 side_offset_s 표에서 세션의 측면 시간 차이(초). 없으면 None."""
    value = (cal.get("side_offset_s") or {}).get(session)
    return None if value is None else float(value)


def launch_gui():
    """Select one recording pair; inspect first synchronized pair before start."""
    import base64
    import tkinter as tk
    from datetime import datetime
    from tkinter import filedialog, messagebox, ttk

    import cv2

    from assembleguide.common.video_source import PairedFileSource

    root = tk.Tk()
    root.title("AssembleGuide | 조립 안내 데모")
    root.geometry("760x340")
    root.minsize(660, 320)
    fields = ttk.Frame(root, padding=20)
    fields.pack(fill="both", expand=True)
    fields.columnconfigure(1, weight=1)
    cal = load_calibration(DEFAULT_CALIBRATION)
    top = tk.StringVar(value=os.getenv("FIX_TOP", os.getenv("TOP", "")))
    side = tk.StringVar(value=os.getenv("FIX_SIDE", os.getenv("SIDE", "")))
    offset = tk.StringVar(value="")

    def fill_offset(top_name):
        session = Path(top_name).name.removesuffix("_TOP.mp4")
        known = default_side_offset(cal, session)
        offset.set("" if known is None else f"{known:.2f}")

    fill_offset(top.get())
    result = []
    ttk.Label(fields, text="AssembleGuide", font=("Segoe UI", 22, "bold")).grid(
        row=0, column=0, columnspan=3, sticky="w"
    )
    ttk.Label(fields, text="녹화 영상 기반 조립 안내 · 실제 웹캠 모드 아님").grid(
        row=1, column=0, columnspan=3, sticky="w", pady=(2, 16)
    )

    def choose(var, is_top):
        name = filedialog.askopenfilename(
            parent=root, filetypes=[("MP4 video", "*.mp4"), ("All files", "*.*")]
        )
        if name:
            var.set(name)
            if is_top:
                fill_offset(name)

    for r, (name, var) in enumerate((("TOP 영상", top), ("SIDE 영상", side)), 2):
        ttk.Label(fields, text=name).grid(row=r, column=0, sticky="w", pady=7, padx=(0, 10))
        ttk.Entry(fields, textvariable=var).grid(row=r, column=1, sticky="ew")
        ttk.Button(fields, text="찾기", command=lambda v=var, it=r == 2: choose(v, it)).grid(
            row=r, column=2, padx=(8, 0)
        )
    ttk.Label(fields, text="SIDE 보정(초)").grid(row=4, column=0, sticky="w", pady=7)
    ttk.Entry(fields, textvariable=offset, width=14).grid(row=4, column=1, sticky="w")
    ttk.Label(
        fields,
        text="같은 세션의 {세션}_TOP.mp4 / _SIDE.mp4 · 임시 보정값 사용 (보정값 없는 세션은 직접 입력)",
    ).grid(row=5, column=0, columnspan=3, sticky="w", pady=8)

    def inspect():
        try:
            tp, sp = Path(top.get()).resolve(), Path(side.get()).resolve()
            session = session_of(tp, sp)
            if not offset.get().strip():
                raise ValueError(
                    f"SIDE 보정(초)이 비어 있습니다. {session} 은 보정 파일 표에 값이 없으니 직접 입력하세요.\n"
                    "(추정: python scripts/estimate_side_offset.py --session " + session + ")"
                )
            off = float(offset.get())
            if not tp.is_file() or not sp.is_file() or not math.isfinite(off):
                raise ValueError("영상 경로 및 보정값을 확인하세요.")
            with PairedFileSource(tp, sp, off, 40.0) as source:
                first = next(iter(source), None)
            if first is None or first.time_s >= 2.0:
                raise ValueError("사용 가능한 초기 프레임이 없습니다.")
            view = tk.Toplevel(root)
            view.title("초기 조립판 확인")
            view.transient(root)
            view.grab_set()
            ttk.Label(view, text="두 영상의 조립판이 모두 비어 있는지 확인하세요.").pack(
                padx=15, pady=10
            )
            pics = ttk.Frame(view)
            pics.pack(padx=15)
            for col, (name, frame) in enumerate((("TOP", first.top), ("SIDE", first.side))):
                h, w = frame.image.shape[:2]
                s = min(360 / w, 340 / h)
                im = cv2.resize(
                    frame.image, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA
                )
                ok, buf = cv2.imencode(".png", im)
                if not ok:
                    raise RuntimeError("초기 이미지 변환 실패")
                photo = tk.PhotoImage(data=base64.b64encode(buf.tobytes()).decode("ascii"))
                ttk.Label(pics, text=f"{name}  {frame.time_s:.2f}s").grid(row=0, column=col)
                pic = ttk.Label(pics, image=photo)
                pic.image = photo
                pic.grid(row=1, column=col, padx=8)

            def confirm():
                out = (
                    ROOT
                    / "runs/realtime"
                    / (
                        "ui_"
                        + tp.name.removesuffix("_TOP.mp4")
                        + "_"
                        + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                    )
                )
                result.extend(
                    [
                        "--top",
                        str(tp),
                        "--side",
                        str(sp),
                        "--side-offset",
                        str(off),
                        "--plate-surface-z-mm",
                        "0",
                        "--confirm-empty-start",
                        "--preview",
                        "--preview-stride",
                        "5",
                        "--hand-max-side",
                        "720",
                        "--parallel-hands",
                        "--output",
                        str(out),
                    ]
                )
                root.destroy()

            ttk.Button(view, text="두 조립판이 비어 있습니다 — 시작", command=confirm).pack(pady=12)
            ttk.Button(view, text="취소", command=view.destroy).pack(pady=(0, 12))
        except Exception as exc:
            messagebox.showerror("시작할 수 없습니다", str(exc), parent=root)

    ttk.Button(fields, text="초기 조립판 확인 및 시작", command=inspect).grid(
        row=6, column=0, columnspan=3, sticky="ew", pady=12
    )
    root.mainloop()
    return result


def main(argv: list[str] | None = None, frames=None, on_event=None, *, live_mode=False):
    """실시간 앱. 서버(트랙 2)는 argv·source(프레임 줄)·on_event(결과 콜백)를 넘겨 같은 판정 코드를 쓴다.

    source: FramePair 를 내는 반복자 (with 지원). None 이면 --top/--side 영상 파일.
    on_event(dict): 프레임마다 {'type': 'frame', ...}, 판정마다 {'type': 'verdict', ...}.
    """

    window_class = StableWindow

    if live_mode:
        if frames is None:
            raise ValueError("Live mode requires a camera source")

        from assembleguide.live_window import LiveStableWindow

        window_class = LiveStableWindow

    dpi_aware()
    if argv is None and len(sys.argv) == 1:
        args = launch_gui()
        if not args:
            return
        sys.argv.extend(args)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true")
    p.add_argument(
        "--ui-self-test",
        action="store_true",
        help="Test only the display composition without AI dependencies",
    )
    p.add_argument(
        "--preview-stride",
        type=int,
        default=5,
        help="Render preview every N pairs; always render event snapshots",
    )
    p.add_argument(
        "--hand-max-side",
        type=int,
        default=0,
        help="Experimental hand detector resize only; 0 preserves original",
    )
    p.add_argument(
        "--parallel-hands",
        action="store_true",
        help="Experimental: TOP and SIDE on separate threads, no skipped frames",
    )
    p.add_argument("--compare", nargs=2, type=Path, metavar=("BASELINE", "NEW"))
    p.add_argument("--top", default=os.getenv("TOP"), help="{세션}_TOP.mp4")
    p.add_argument("--side", default=os.getenv("SIDE"), help="{세션}_SIDE.mp4")
    p.add_argument(
        "--design", default=None, help="설계 ID (예 D02). 없으면 세션 이름 앞부분(D01_P1_01 → D01)"
    )
    p.add_argument(
        "--side-offset",
        type=float,
        default=None,
        help="측면 시간 차이(초). 없으면 보정 파일 side_offset_s 표에서",
    )
    p.add_argument("--max-skew-ms", type=float, default=40.0)
    p.add_argument("--plate-surface-z-mm", type=float, default=None)
    p.add_argument(
        "--device",
        default=None,
        help="장치 설정 configs/device_{장치}.yaml (webcam = 트랙 1, phone = 트랙 2). "
        "헤드·등록 파일·보정·층 판정 방식을 장치에 맞춤. 없으면 default.yaml 그대로",
    )
    p.add_argument(
        "--calibration",
        type=Path,
        default=None,
        help="기본: 장치 설정 또는 configs/calibration/d2.yaml",
    )
    p.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    p.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="새 블록 등록 사진 (크롭 폴더). 기본: 장치 설정 new_block_dir 또는 data/d1",
    )
    p.add_argument(
        "--no-registry",
        action="store_true",
        help="기존 블록 미리 등록 파일을 안 쓰고 --data-dir 사진으로 전부 등록 (카메라가 바뀐 경우)",
    )
    p.add_argument(
        "--model", type=Path, default=Path.home() / ".cache/assembleguide/hand_landmarker.task"
    )
    p.add_argument(
        "--output", type=Path, default=None, help="결과 폴더 (기본 runs/realtime/{세션}_{시각})"
    )
    p.add_argument(
        "--inspect-start",
        type=Path,
        help="Save first paired images as one JPG and exit before model loading",
    )
    p.add_argument(
        "--confirm-empty-start",
        action="store_true",
        help="Manually verified first paired frame is empty",
    )
    p.add_argument("--preview", action="store_true")
    p.add_argument(
        "--auto-confirm",
        action="store_true",
        help="평가용: '맞음' 버튼이 열리면 작업자가 바로 누른 것으로 침 (operator_confirm 로 기록)",
    )
    p.add_argument(
        "--auto-skip",
        action="store_true",
        help="평가용: 오류 판정(WRONG_*·MULTIPLE_ERRORS), 같은 단계 보류 2번, 앞 단계 미확정 보류에서 "
        "작업자가 '넘어가기'를 누른 것으로 침",
    )
    p.add_argument(
        "--auto-skip-mode",
        choices=["wrong", "stuck"],
        default="wrong",
        help="--auto-skip 이 언제 넘길지. wrong = 오류 판정이 나오면 바로 (작업자가 오류를 그대로 두는 세션, 예전 동작). "
        "stuck = 오류 판정엔 기다리고(작업자가 고치면 다시 판정), 같은 단계 보류 2번·앞 단계 미확정일 때만 "
        "(12/11 촬영처럼 '틀리면 바로 고치기' 세션, 트러블슈팅 49)",
    )
    # 교수 멘토링(11/2): AR 은 2D 오버레이로 충분 → 기본 2d. 3d 는 높이 반영 윤곽(임시 보정값 사용)
    p.add_argument("--ar-mode", choices=["2d", "3d"], default="2d")
    p.add_argument("--upload", action="store_true")
    p.add_argument("--api", default=os.getenv("ASSEMBLEGUIDE_API", "http://127.0.0.1:8001"))
    p.add_argument(
        "--hand-version",
        choices=["settle", "v4"],
        default="settle",
    )
    a = p.parse_args(argv)
    if a.device in ("phone", "phone_live") and a.hand_version == "v4":
        p.error("Hand v4 is not validated for phone mode")
    from assembleguide.common.config import load_config

    try:
        full_cfg = load_config(a.config, a.device)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        p.error(str(exc))
    dev = full_cfg["device"] or {}
    if a.calibration is None:
        a.calibration = ROOT / dev["calibration"] if dev else DEFAULT_CALIBRATION
    if a.compare:
        compare_runs(*a.compare)
        return
    if a.ui_self_test:
        ui_self_test()
        return
    if a.self_test:
        self_test()
        from dataclasses import dataclass

        import numpy as np

        @dataclass
        class Dummy:
            image: object
            index: int
            time_s: float

        f = Dummy(np.zeros((192, 108, 3), np.uint8), 3, 0.1)
        assert hand_frame(f, 0) is f
        g = hand_frame(f, 96)
        assert g.image.shape == (96, 54, 3) and g.index == 3 and g.time_s == 0.1
        assert (
            should_render(True, False, 1, 5)
            and should_render(False, True, 5, 5)
            and not should_render(False, True, 4, 5)
        )
        t = StageTimes()
        assert list(t.iterate([1, 2])) == [1, 2] and t.calls["video_decode_pair"] == 3
        assert t.call("test", sum, [1, 2]) == 3 and t.calls["test"] == 1
        print("PERFORMANCE SELF TEST OK: 5 additional checks")
        parallel_self_test()
        ui_self_test()
        return
    if a.preview_stride < 1 or a.hand_max_side < 0:
        p.error("Invalid preview stride or hand max side")
    perf = StageTimes()
    top_only = bool(dev.get("top_only"))
    if top_only and a.hand_version == "v4":
        p.error("Hand v4 is not validated for TOP-only mode")
    if not a.top or not (a.side or top_only):
        p.error("--top 과 --side 영상이 필요함 (상단만 = --device phone)")
    if top_only and a.side:
        p.error(f"장치 {a.device} 는 상단만 씀 → --side 빼기")
    if top_only and full_cfg["layer"]["source"] != "top":
        p.error("상단만 쓰는 장치는 layer.source: top 이어야 함 (측면 층 판정 불가)")
    top_path = Path(a.top).resolve()
    side_path = None if top_only else Path(a.side).resolve()
    try:
        session = session_of(top_path, side_path) if side_path else top_session(top_path)
    except ValueError as exc:
        p.error(str(exc))
    if top_only:
        a.side_offset = 0.0
    if a.side_offset is None:
        a.side_offset = default_side_offset(load_calibration(a.calibration), session)
    if a.side_offset is None or not math.isfinite(a.side_offset):
        p.error(f"{session} 의 측면 시간 차이가 보정 파일에 없음 → --side-offset 으로 직접 주기")
    if not a.inspect_start and not a.confirm_empty_start:
        p.error("Inspect first paired frame, then use --confirm-empty-start")
    if not a.inspect_start and not a.model.is_file():
        p.error(f"Model missing: {a.model}")
    import cv2
    import numpy as np

    from assembleguide.board.pose import RectifyGrid, estimate_pose, rectify
    from assembleguide.board.pose3d import CameraIntrinsics, estimate_pose3d, layer_top_height
    from assembleguide.change.block import (
        extract_geometry,
        find_stacked_block,
        fit_footprint,
        observe_new_block,
    )
    from assembleguide.change.correction import correct_block_geometry
    from assembleguide.common.api_client import request
    from assembleguide.common.design import STUD_MM, footprint, load_blocks, load_design, resolve
    from assembleguide.common.imageio import read_image, save_frame
    from assembleguide.geometry import GeometryObservation, observe_geometry, render_guidance
    from assembleguide.hand.gate import HandDetector, HandGate, Motion
    from assembleguide.layer.estimate import (
        LayerConfig,
        combine_layers,
        layer_from_overlap,
        overlap_fraction,
    )
    from assembleguide.recog.recognizer import Recognizer
    from assembleguide.verify.core import (
        ExpectedStep,
        Observation,
        Verdict,
        verify_frame,
        verify_majority,
    )
    from assembleguide.verify.placement import can_advance, orientation, snap

    if live_mode and (a.inspect_start or a.upload):
        raise ValueError(
            "Live diagnostic does not support file inspection or API upload"
        )

    if a.inspect_start:
        from assembleguide.common.imageio import save_jpg, tile

        with open_source(top_path, side_path, a.side_offset, a.max_skew_ms) as source:
            first = next(iter(source), None)
            if first is None:
                raise RuntimeError("No paired frames")
            if first.time_s >= 2.0:
                raise RuntimeError("First pair is too late for the known empty start")
            target = a.inspect_start.resolve()
            target.parent.mkdir(parents=True, exist_ok=True)
            tiles = [tile(first.top.image, f"TOP {first.top.time_s:.3f}s f{first.top.index}")]
            if first.side is not None:
                tiles.append(
                    tile(first.side.image, f"SIDE {first.side.time_s:.3f}s f{first.side.index}")
                )
            image = np.hstack(tiles)
            save_jpg(target, image)
            print("INSPECT EMPTY START:", target)
            return
    if a.output is None:
        from datetime import datetime

        a.output = ROOT / "runs/realtime" / f"{session}_{datetime.now():%y%m%d_%H%M%S}"
    out = a.output.resolve()
    from assembleguide.recog.d1_paths import find_d1_dir

    data = find_d1_dir(
        ROOT,
        dev.get("new_block_dir", "data/d1"),
        explicit=a.data_dir,
    )
    a.data_dir = data
    print("D1 DATA:", data, flush=True)
    calpath = a.calibration.resolve()
    cfgpath = a.config.resolve()
    a.model = a.model.resolve()
    if out.exists():
        raise FileExistsError(f"Output exists: {out}; choose --output NEW_PATH")
    os.chdir(ROOT)
    cal = load_calibration(calpath)
    top, side = cal["top"], cal["side"]
    z = a.plate_surface_z_mm if a.plate_surface_z_mm is not None else cal["plate_surface_z_mm"]
    if z is None or not math.isfinite(z):
        p.error("Explicit provisional --plate-surface-z-mm 0 needed")
    camera = CameraIntrinsics(
        matrix=np.asarray(top["camera_matrix"], dtype=np.float64),
        dist_coeffs=np.asarray(top["dist_coeffs"], dtype=np.float64),
    )
    cfg = full_cfg  # default.yaml + (--device 면) configs/device_{장치}.yaml
    from assembleguide.layer.initialize import initialize_side_layer

    if live_mode:
        from assembleguide.live_config import live_runtime_config

        cfg = live_runtime_config(cfg)

        if a.auto_confirm or a.auto_skip:
            raise ValueError("Automatic operator intervention is disabled in live mode")

    jcfg, rt = cfg["judge"], cfg["realtime"]
    lcfg = dict(cfg["layer"])
    lcfg.update(cal.get("layer_overrides") or {})
    layer_cfg = LayerConfig.from_config(side, lcfg)
    auto_calibration = {"status": "not_started"}
    roi = tuple(map(int, side["roi"]))
    wside, hside = side["resolution_wh"]
    if not (0 <= roi[0] < roi[2] <= wside and 0 <= roi[1] < roi[3] <= hside):
        raise ValueError("Invalid side ROI")
    board = cfg["board"]
    grid = RectifyGrid.from_config(board, board_path=board["config"])
    rcfg = cfg["recog"]
    design_id = a.design or session.split("_")[0]
    design = load_design(ROOT / f"designs/{design_id}.json")
    blocks = load_blocks(ROOT / "configs/blocks.yaml")
    w, h = design["plate"]
    model = Recognizer(rcfg, "cpu")
    registered = register_blocks(
        model, blocks, data, int(rcfg["shots"]), read_image, use_registry=not a.no_registry
    )
    if dev.get("live_register_dir"):  # 폰 앱 현장 등록 (server/register.py)
        live = Path(dev["live_register_dir"])
        live = live if live.is_absolute() else ROOT / live
        blocks = {**load_live_blocks(live), **blocks}  # 앱에서 새로 추가한 블록 (기존 ID 는 그대로)
        registered.update(
            register_live(
                model,
                blocks,
                live,
                int(rcfg["shots"]),
                int(dev.get("live_register_min_shots", 3)),
                read_image,
            )
        )
    print(
        f"REGISTER OK | device={a.device or 'default'} | {rcfg['backbone']} head={rcfg['use_head']} "
        f"color={rcfg['use_color']} area={rcfg['use_area']} | {registered}",
        flush=True,
    )
    out.mkdir(parents=True, exist_ok=False)
    unknown = Observation(None, None, None, None, None, None, None)
    min_conf = float(rt["min_confidence"])
    min_votes = int(rt["min_agreeing_frames"])
    min_frac = float(rt["min_agreement"])
    window_kw = dict(
        count=int(jcfg["judge_frames"]),
        spacing=float(rt["window"]["spacing_s"]),
        duration=float(rt["window"]["duration_s"]),
        gap=float(rt["window"]["gap_s"]),
    )

    # 판정 창이 손·움직임으로 끊겼을 때만, 요청 전 조용히 기다린 프레임으로 채움 (손 빠른 작업자, 트러블슈팅 41)
    lookback_on = bool(rt["window"].get("lookback_on_interrupt", False))
    quiet_buf = deque(maxlen=max(1, int(rt["window"].get("lookback_max_frames", 30))))

    ref_rect_cache = {}  # 한 판정 안에서 기준 프레임은 같음 → 펴진 기준 영상을 한 번만 계산

    def stack_target():
        """이번 단계가 '같은 색 블록 위에 같은 색 쌓기'면 예상 칸 (x, y, sx, sy), 아니면 None."""
        active = plan or default_plan
        if accepted >= len(active):
            return None
        t = active[accepted]
        if t.layer < 2:
            return None
        cells = set(t.cells())
        below = [q for q in active[:accepted] if q.layer == t.layer - 1 and cells & set(q.cells())]
        if any(blocks[q.block]["color"] == blocks[t.block]["color"] for q in below):
            return (t.x, t.y, t.sx, t.sy)
        return None

    def change_cfg():
        """이번 단계용 변화 검출 설정. merge.layer2_only 면 1층 단계에선 조각 합치기를 끔 (트러블슈팅 44):
        1층에 같은 색 블록 둘을 붙여 놓은 실수가 한 덩어리로 합쳐져 extra_change_review 를 놓치지 않게."""
        ccfg = cfg["change"]
        mcfg = ccfg.get("merge") or {}
        if not (mcfg.get("enabled", False) and mcfg.get("layer2_only", False)):
            return ccfg
        active = plan or default_plan
        layer = active[accepted].layer if accepted < len(active) else 1
        return ccfg if layer >= 2 else {**ccfg, "merge": {**mcfg, "enabled": False}}

    def detect_block(ref_rect, cur_rect):
        """새 블록 찾기. 같은 색 적층 단계에서 색 차분이 블록 크기의 일부만 잡으면 윤곽 차이로 다시 찾음."""
        o = observe_new_block(ref_rect, cur_rect, grid, change_cfg())
        scfg = cfg["change"].get("same_color_stack") or {}
        cells = stack_target() if scfg.get("enabled", False) else None
        if cells is None:
            return o
        need = cells[2] * cells[3] * STUD_MM**2 * float(scfg["min_area_frac"])
        if o is not None and o.region.area_mm2 >= need:
            return o
        r = find_stacked_block(ref_rect, cur_rect, grid, cells, scfg, STUD_MM)
        if r is None:
            return o
        return extract_geometry(
            cur_rect, r, grid, crop_margin_mm=float(cfg["change"].get("crop_margin_mm", 0.0))
        )

    # 디버그·현장 재등록용: 환경변수 ASSEMBLEGUIDE_CROP_DUMP=폴더 면 인식기에 넣은 크롭을 그대로 저장 (트러블슈팅 56).
    # 끄면(기본) 아무것도 안 함
    dump_dir = os.environ.get("ASSEMBLEGUIDE_CROP_DUMP")
    dump_dir = Path(dump_dir) if dump_dir else None

    def dump_crop(crop_bgr, area, index, pred):
        if dump_dir is None:
            return
        from assembleguide.common.imageio import save_jpg

        dump_dir.mkdir(parents=True, exist_ok=True)
        name = f"{session}_{index:05d}_{len(list(dump_dir.glob('*.jpg'))):04d}.jpg"
        save_jpg(dump_dir / name, crop_bgr, 95)
        log = dump_dir / "dump.csv"
        new = not log.exists()
        with log.open("a", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["file", "session", "top_index", "area_mm2", "pred", "score"])
            w.writerow([name, session, index, area, pred.block_id, pred.score])

    def observe(ref, cur):
        def rect(im):
            pose = estimate_pose(
                im,
                min_markers=board["min_markers"],
                pad_px=board["pad_px"],
                board_path=board["config"],
            )
            return rectify(im, pose, grid) if pose.ok and not pose.stale else None

        def ref_rect():
            key = ref.top.index
            if key not in ref_rect_cache:
                ref_rect_cache.clear()
                ref_rect_cache[key] = rect(ref.top.image)
            return ref_rect_cache[key]

        with perf.measure("change_guard"):
            guard = change_guard(
                ref_rect(),
                rect(cur.top.image),
                lambda r, c: observe_new_block(r, c, grid, change_cfg()),
                reverse_cfg=cfg["change"].get("reverse"),
                px_per_mm=grid.px_per_mm,
                color_cfg=cfg["change"]["color"],
                extra_cfg=cfg["change"].get("extra"),
            )
        if guard != "clear" and dump_dir is not None:  # 디버그: 경고 난 기준·현재 펴진 영상 저장 (트러블슈팅 56)
            from assembleguide.common.imageio import save_jpg

            dump_dir.mkdir(parents=True, exist_ok=True)
            for tag, img in (("ref", ref_rect()), ("cur", rect(cur.top.image))):
                if img is not None:
                    save_jpg(dump_dir / f"{session}_{cur.top.index:05d}_{guard}_{tag}.jpg", img, 95)
        if guard != "clear":
            return unknown, dict(
                guard=guard,
                geometry_reason=guard,
                geometry_ok=False,
                height_mm=None,
                observed_block=None,
                similarity_score=None,
                x=None,
                y=None,
                layer=None,
                orientation=None,
            )
        layer_frame[:] = [cur.top.image]
        o = perf.call(
            "geometry",
            observe_geometry,
            ref.top.image,
            cur.top.image,
            None if ref.side is None else ref.side.image,
            None if cur.side is None else cur.side.image,
            layer_cfg=layer_cfg,
            camera=camera,
            grid=grid,
            side_roi=roi,
            plate_surface_z_mm=z,
            max_reprojection_error_px=float(cal["max_reprojection_error_px"]),
            resolve_layer=None if lcfg["source"] == "side" else resolve_layer,
            detect=detect_block,
        )
        height = getattr(o.layer_result, "height_mm", None)
        result = dict(
            guard=guard,
            geometry_reason=o.reason,
            geometry_ok=bool(o.ok),
            height_mm=height,
            layer_reason=o.layer_reason or "side",
            area_mm2=None,
            observed_block=None,
            similarity_score=None,
            x=None,
            y=None,
            layer=None,
            orientation=None,
        )
        if o.block is None:
            return (
                Observation(False, None, None, None, None, None, None)
                if o.reason == "no_new_block"
                else unknown
            ), result
        if o.block.region.touches_edge:
            result["geometry_reason"] = "edge_touch_review"
            return unknown, result
        area = recog_area(o)
        crop = o.block.crop
        mcfg = rcfg.get("mask_confirmed") or {}
        active = plan or default_plan
        # layer1_only: 2층 단계는 아래 블록이 칠해져 나빠짐(12/10, 24 → 22/33) → 1층 단계에서만 (트러블슈팅 56)
        layer_ok = not mcfg.get("layer1_only", False) or (
            accepted < len(active) and active[accepted].layer < 2
        )
        if mcfg.get("enabled", False) and accepted > 0 and layer_ok:
            crop = mask_confirmed_blocks(
                crop,
                o.block.region.mask,
                [
                    (q.x * STUD_MM, q.y * STUD_MM, (q.x + q.sx) * STUD_MM, (q.y + q.sy) * STUD_MM)
                    for q in active[:accepted]
                ],
                grid,
                round(float(cfg["change"].get("crop_margin_mm", 0.0)) * grid.px_per_mm),
                mcfg,
                cfg["change"]["color"]["plate_hue"],
            )
        crop_bgr = cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)
        pred = perf.call("fewshot", model.predict, crop_bgr, area)
        dump_crop(crop_bgr, area, cur.top.index, pred)
        bid = pred.block_id if pred.block_id in blocks else None
        score = float(pred.score)
        if not math.isfinite(score) or not 0 <= score <= 1 or bid is None:
            score = None
        x = y = rot = layer = None
        if o.ok and o.center_mm is not None and bid is not None:
            layer = o.layer
            rot, fr = orientation(
                getattr(o, "corrected_angle_deg", None), blocks[bid], float(jcfg["rot_tol_deg"])
            )
            if fr is not None:
                sx, sy = footprint(blocks[bid], fr)
                center = fitted_center(o, sx, sy)
                if center is None:
                    result["geometry_reason"] = "footprint_fit_low"
                    x = y = None
                else:
                    x, y = snap(*center, sx, sy, STUD_MM, float(rt["snap_tol"]))
                if x is not None and not (0 <= x and 0 <= y and x + sx <= w and y + sy <= h):
                    x = y = None
        result.update(
            area_mm2=area,
            observed_block=bid,
            similarity_score=score,
            x=x,
            y=y,
            layer=layer,
            orientation=rot,
        )
        conf = score
        uniq = rt.get("unique_candidate_min_confidence")
        if (
            uniq is not None
            and conf is not None
            and conf < min_conf
            and conf >= float(uniq)
            and list(pred.candidates) == [bid]
        ):
            # 색·면적으로 남은 후보가 이 블록 하나뿐 → 헷갈릴 블록이 없음. 점수가 낮은 건 '평소와 다른 모습'
            # (2층·회전·옆 블록) 탓이라 판정엔 쓴다 (트러블슈팅 45). 로그 similarity_score 는 원래 점수 그대로.
            conf = min_conf
        return Observation(True, x, y, layer, bid, conf, rot), result

    def fitted_center(o, sx, sy):
        """칸 맞출 중심 (보정된 mm). 영역이 인식된 블록 크기보다 확 크면 블록 크기 틀이 가장 잘 차는 자리로
        (트러블슈팅 44: 합치기가 옆면까지 붙여 영역 88×41 mm 인데 R2x4 는 64×32). 틀이 min_fill 만큼
        안 차면 None = 위치 모름(보류). 꺼져 있거나 영역이 블록 크기면 기존대로 영역 중심."""
        fcfg = cfg["change"].get("footprint_fit") or {}
        if not fcfg.get("enabled", False):
            return o.center_mm
        bx0, by0, bx1, by1 = o.block.region.bbox_mm
        # 2층은 카메라에 가까워 평면 영상에서 크게 보임 → 평면 크기 / 보정 크기 비율로 틀도 키움
        k = 1.0
        if o.corrected_size_mm and o.block.size_mm and o.corrected_size_mm[0] > 0:
            k = o.block.size_mm[0] / o.corrected_size_mm[0]
        w_mm, h_mm = sx * STUD_MM * k, sy * STUD_MM * k
        extra = float(fcfg["trigger_mm"])
        if bx1 - bx0 <= w_mm + extra and by1 - by0 <= h_mm + extra:
            return o.center_mm
        fit = fit_footprint(o.block.region.mask, grid, w_mm, h_mm)
        if fit is None or fit[1] < float(fcfg["min_fill"]):
            return None
        (fx, fy), (px, py) = fit[0], o.block.center_mm
        return o.center_mm[0] + (fx - px) / k, o.center_mm[1] + (fy - py) / k

    layer_frame = []  # resolve_layer 가 원근 되돌릴 때 쓸 지금 상단 프레임 (observe 가 채움)

    def resolve_layer(block, side_result):
        """설정 layer.source 에 따라 상단 겹침 규칙과 측면 결과를 합침."""
        side_layer = side_result.layer if side_result is not None else None
        active = plan or default_plan
        footprints = [
            (q.x * STUD_MM, q.y * STUD_MM, (q.x + q.sx) * STUD_MM, (q.y + q.sy) * STUD_MM)
            for q in active[:accepted]
            if q.layer == 1
        ]
        frac = overlap_fraction(block.region.mask, footprints, grid.px_per_mm, grid.margin_mm)
        if lcfg.get("top_overlap_perspective", False) and layer_frame and footprints:
            # 2층이라 치고 원근을 되돌려서 다시 잼. 3D 자세를 못 구하면 평면 값 그대로
            img = layer_frame[0]
            pose = estimate_pose(
                img, min_markers=board["min_markers"], pad_px=board["pad_px"], board_path=board["config"]
            )
            p3 = estimate_pose3d(img, camera)
            if pose.ok and not pose.stale and p3.ok:
                h2 = layer_top_height(2, layer_cfg.block_height_mm, z)
                frac = lifted_overlap(block.region.mask, grid, pose, p3, camera, h2, footprints)
        top_layer = layer_from_overlap(frac, float(lcfg["top_overlap_min"]))
        return combine_layers(lcfg["source"], side_layer, top_layer)

    def recog_area(o):
        """인식에 넘길 면적. 등록 면적(D1)은 '1층 블록을 판 평면으로 편 면적'이라 같은 기준으로 맞춤.

        2층은 카메라에 가까워 크게 보이므로 원근 보정 비율(1층 가정 / 2층 가정)로 1층 기준 환산.
        층을 모르면 1층으로 보고 그대로 넘긴다.
        """
        planar = o.area_mm2
        if planar is None or o.layer in (None, 1) or not o.ok or o.corrected_area_mm2 is None:
            return planar
        try:
            as_l1 = correct_block_geometry(
                o.block, grid, 1, o.pose, o.pose3d, camera, layer_cfg.block_height_mm, z
            ).area_mm2
        except ValueError:
            return None
        return planar * o.corrected_area_mm2 / as_l1 if as_l1 else None

    def expected(place):
        return ExpectedStep(
            place.step,
            place.block,
            place.x,
            place.y,
            place.layer,
            None if place.sx == place.sy else place.rot % 180,
        )

    def first_anchor(obs):
        s = design["steps"][0]
        square = blocks[s["block"]]["w"] == blocks[s["block"]]["h"]
        votes = Counter(
            (o.stud_x, o.stud_y)
            for o in obs
            if o.change_detected is True
            and o.brick_id == s["block"]
            and o.layer == s.get("layer", 1)
            and o.confidence is not None
            and o.confidence >= min_conf
            and o.stud_x is not None
            and o.stud_y is not None
            and (square or o.orientation == s.get("rot", 0) % 180)
        )
        if not votes:
            return None
        (x, y), n = votes.most_common(1)[0]
        if n < min_votes or n / len(obs) < min_frac:
            return None
        plan = resolve(design, blocks, start=(x, y))
        if any(not (0 <= q.x and 0 <= q.y and q.x + q.sx <= w and q.y + q.sy <= h) for q in plan):
            return None
        return plan

    frame_fields = [
        "request_id",
        "step",
        "reference_top_index",
        "top_index",
        "side_index",
        "time_s",
        "guard",
        "geometry_reason",
        "geometry_ok",
        "height_mm",
        "layer_reason",
        "area_mm2",
        "observed_block",
        "similarity_score",
        "x",
        "y",
        "layer",
        "orientation",
        "frame_verdict",
    ]
    verdict_fields = [
        "request_id",
        "step_before",
        "step_after",
        "reference_top_before",
        "reference_top_after",
        "request_time_s",
        "decision_video_time_s",
        "samples",
        "votes",
        "verdict",
        "errors",
        "details",
        "window_stop",
        "guard_review",
        "action",
        "assembly_verdict",
    ]
    accepted = 0
    plan = None
    default_plan = resolve(design, blocks)
    halted = False
    review_reason = ""
    results = []
    ref = None
    initial_pair = None
    trial = None

    if live_mode:
        from experiment_log import TrialLog

        trial = TrialLog(
            out,
            design_id,
            "diagnostic",
            len(design["steps"]),
        )
    pending = None
    rid = 0
    n = 0
    last = "START"
    stop = "eof"
    source = None
    # 작업자 확인 버튼: 직전 보류가 '블록 종류만' 갈린 경우에만 열림 (위치·회전·층은 맞음)
    confirm_on = bool(rt.get("operator_confirm", False))
    confirm_ctx = None
    # 넘어가기 버튼: 보류 중인 단계를 시스템 정답 없이 넘김 (오류 확인 후 계속 조립, skip 으로 기록)
    skip_on = bool(rt.get("operator_skip", False))
    skip_ctx = None
    last_pair = None
    hg = rt["hand_gate"]
    from assembleguide.hand.runtime_gate import RuntimeHandGate

    gate = RuntimeHandGate(
        a.hand_version,
        hg,
        top["motion_roi"],
        top["resolution_wh"],
    )
    motion_diff = int(rt["motion_diff"])
    mt = Motion(tuple(top["motion_roi"]), tuple(top["resolution_wh"]), motion_diff)
    ms = Motion(roi, tuple(side["resolution_wh"]), motion_diff)
    # 손에 든 폰: 원본 화면 차분은 카메라 흔들림을 '움직임'으로 봄 → 마커로 편 판 영상에서 잼 (트러블슈팅 55).
    # 꺼져 있으면(기본) 예전 그대로. 판 자세를 못 잡은 프레임은 None = 움직임(보수적)
    stabilize = bool(rt.get("motion_stabilize", False))
    mt_rect = Motion((0, 0, *grid.size), grid.size, motion_diff)

    def top_motion(image):
        if not stabilize:
            return mt.update(image)
        p = estimate_pose(
            image,
            min_markers=board["min_markers"],
            pad_px=board["pad_px"],
            board_path=board["config"],
        )
        if not p.ok or p.stale:
            mt_rect.previous = None
            return None
        return mt_rect.update(rectify(image, p, grid))

    sid = None
    records = []
    readback = False
    error = None
    start = time.perf_counter()
    base = a.api.rstrip("/")

    def save_receipt():
        (out / "api_receipt.json").write_text(
            json.dumps(
                dict(
                    session_id=sid,
                    records=records,
                    readback_ok=readback,
                    assembly_verdict="pending",
                ),
                indent=2,
                allow_nan=False,
            ),
            encoding="utf-8",
        )

    def upload(result, details, pairs, support):
        if not a.upload:
            return
        k = support[-1] if result["action"] == "simulated_accept" else len(details) - 1
        d = details[k] if k >= 0 else {}
        # No mm coordinates: the observed x/y are stud indices.
        e = dict(
            session_id=sid,
            method="final",
            step=result["step_before"],
            t=result["decision_video_time_s"],
            state="judge",
            hand_present=False,
            pred_block=d.get("observed_block"),
            pred_score=d.get("similarity_score"),
            pred_x_mm=None,
            pred_y_mm=None,
            pred_rot=d.get("orientation") if d.get("geometry_ok") else None,
            pred_layer=d.get("layer") if d.get("geometry_ok") else None,
            verdict="pending",
            error_type=None,
            latency_s=None,
        )
        response = request(base, f"/sessions/{sid}/steps", e)
        if response["session_id"] != sid:
            raise RuntimeError("API session mismatch")
        records.append(
            dict(
                event_id=response["event_id"],
                event=e,
                diagnostic_verdict=result["verdict"],
                request_id=result["request_id"],
            )
        )
        save_receipt()

    def finish(win, why, decision_pair, fw, vw, ff, vf):
        nonlocal accepted, plan, ref, halted, last, review_reason, confirm_ctx, skip_ctx
        confirm_ctx = None
        before = accepted + 1
        ref_before = ref.top.index
        obs = []
        details = []
        pairs = win.samples
        for pair in pairs:
            o, d = observe(ref, pair)
            obs.append(o)
            details.append(d)
        proposal = plan if plan is not None else first_anchor(obs)
        e = expected((proposal or default_plan)[accepted])
        per = perf.call(
            "verify_frame", lambda: [verify_frame(e, o, min_confidence=min_conf) for o in obs]
        )
        all_no_change = bool(obs) and all(o.change_detected is False for o in obs)
        v = (
            perf.call(
                "verify_majority",
                verify_majority,
                e,
                obs,
                min_confidence=min_conf,
                min_agreeing_frames=min_votes,
                min_agreement_fraction=min_frac,
            )
            if obs
            else Verdict("UNKNOWN", total_frames=0)
        )
        if not all_no_change and proposal is None:
            v = Verdict("UNKNOWN", total_frames=len(obs), details="No stable first anchor")
        if v.status == "NO_CHANGE" and not all_no_change:
            v = Verdict("UNKNOWN", total_frames=len(obs), details="Mixed change evidence")
        interrupted = why in (
            "hand_or_motion",
            "gap_or_new_request",
            "eof_in_window",
            "user_interrupt",
        )
        if interrupted:
            v = Verdict("UNKNOWN", total_frames=len(obs), details="Interrupted stable window")
        support = [i for i, d in enumerate(per) if d.status == "CORRECT"]
        guards = sorted({d["guard"] for d in details if d["guard"] != "clear"})
        # 가드 걸린 프레임이 소수(깨끗한 프레임만으로 다수결 충족)면 가드 무시: 판정 5장 중 1장에 그림자가 남은 흔들림 (트러블슈팅 52)
        guard_minor = guard_is_minor(
            len(obs),
            sum(d["guard"] != "clear" for d in details),
            min_votes,
            min_frac,
            bool(rt.get("guard_majority", False)),
        )
        guards_block = bool(guards) and not guard_minor
        if guards_block:
            v = Verdict("UNKNOWN", total_frames=len(obs), details=";".join(guards))
        cascade = (
            rt["cascade_guard"]
            and halted
            and v.status not in ("CORRECT", "NO_CHANGE", "UNKNOWN")
            and later_step_block(obs, proposal or default_plan, accepted)
        )
        if cascade:
            # 앞 단계가 보류인 채 다음 단계 블록이 놓임 → 오류가 아니라 앞 단계 확인 필요
            v = Verdict("UNKNOWN", total_frames=len(obs), details="previous_step_unconfirmed")
        action = retry_action(
            proposal is not None
            and can_advance(
                v.status,
                v.winning_votes,
                len(obs),
                len(support),
                min_frames=min_votes,
                min_votes=min_votes,
                min_fraction=min_frac,
            ),
            v.status == "NO_CHANGE" and all_no_change,
            not guards_block,
            interrupted,
        )
        if live_mode and action == "simulated_accept":
            from app_realtime_live import live_commit_clear

            if not live_commit_clear(
                frames,
                pairs[support[-1]],
                tuple(top["motion_roi"]),
                roi,
            ):
                why = "live_board_changed"
                interrupted = True
                action = "hold_and_retry"
                v = Verdict(
                    "UNKNOWN",
                    total_frames=len(obs),
                    details="Live board changed or fresh pair unavailable",
                )
                guards.append("live_board_changed")

        if action == "simulated_accept":
            ref = pairs[support[-1]]
            plan = proposal
            accepted += 1
            halted = False
            review_reason = ""
            skip_ctx = None
        elif action == "keep_reference_no_change":
            halted = False
            review_reason = ""
        else:
            halted = True
            review_reason = ";".join(guards) or (
                "previous_step_unconfirmed" if cascade else v.status
            )
            wrong_now = v.status.startswith("WRONG") or v.status == "MULTIPLE_ERRORS"
            keep_wrong_ctx = (  # 같은 단계 오류 판정 때 장면을 나중 보류(다음 블록이 섞인 장면)로 덮어쓰지 않음
                skip_ctx is not None
                and skip_ctx.get("definite")
                and skip_ctx.get("step") == accepted
                and not wrong_now
            )
            if skip_on and not interrupted and not cascade and pairs and not keep_wrong_ctx:
                # 넘길 때 기준 영상 = 이 단계 블록이 놓인 뒤 (다음 단계 블록이 섞이기 전) 마지막 장면
                # seen = 기대 블록을 본 실제 칸·회전·층 (다수결). 넘긴 뒤 뒤 단계를 이 실제 위치 기준으로 다시 펼침
                seen_place = Counter(
                    (o.stud_x, o.stud_y, o.orientation, o.layer)
                    for o in obs
                    if o.brick_id == e.brick_id
                    and o.stud_x is not None
                    and o.stud_y is not None
                    and o.layer is not None
                ).most_common(1)
                skip_ctx = dict(
                    pair=pairs[-1],
                    proposal=proposal or plan or default_plan,
                    verdict=v.status,
                    seen=(
                        seen_place[0][0] if seen_place and seen_place[0][1] >= min_votes else None
                    ),
                    definite=wrong_now,
                    step=accepted,
                )
        if confirm_on and action == "hold_and_retry" and not interrupted and not guards_block:
            # 블록 종류만 기대값으로 바꿔도 다수결 CORRECT 면 = 위치·회전·층은 맞고 종류만 헷갈림
            alt = [
                (
                    verify_frame(
                        e, replace(o, brick_id=e.brick_id, confidence=1.0), min_confidence=min_conf
                    )
                    if o.brick_id is not None
                    else Verdict("UNKNOWN")
                )
                for o in obs
            ]
            ok = [i for i, d in enumerate(alt) if d.status == "CORRECT"]
            if (
                proposal is not None
                and len(ok) >= min_votes
                and len(ok) / max(1, len(obs)) >= min_frac
            ):
                seen = Counter(obs[i].brick_id for i in ok).most_common(1)[0][0]
                want, got = blocks.get(e.brick_id), blocks.get(seen)
                # 쌍둥이(같은 색·같은 바닥 칸 수)만: 다른 색을 놓은 진짜 오류는 버튼으로 못 넘김
                twin = bool(
                    want
                    and got
                    and want["color"] == got["color"]
                    and want["w"] * want["h"] == got["w"] * got["h"]
                )
                if twin or not rt.get("operator_confirm_twins_only", True):
                    confirm_ctx = dict(pair=pairs[ok[-1]], proposal=proposal, seen=seen)
        for pair, d, ver in zip(pairs, details, per):
            fw.writerow(
                dict(
                    request_id=rid,
                    step=before,
                    reference_top_index=ref_before,
                    top_index=pair.top.index,
                    side_index=None if pair.side is None else pair.side.index,
                    time_s=pair.time_s,
                    frame_verdict=ver.status,
                    **d,
                )
            )
        ff.flush()
        result = dict(
            request_id=rid,
            step_before=before,
            step_after=accepted + 1 if accepted < len(design["steps"]) else "complete",
            reference_top_before=ref_before,
            reference_top_after=ref.top.index,
            request_time_s=win.start,
            decision_video_time_s=decision_pair.time_s,
            samples=len(obs),
            votes=v.winning_votes,
            verdict=v.status,
            errors=";".join(v.errors),
            details=v.details,
            window_stop=why,
            guard_review=";".join(guards),
            action=action,
            assembly_verdict="pending",
        )
        vw.writerow(result)
        vf.flush()
        results.append(result)
        last = v.status
        result = dict(result, operator_confirmable=confirm_ctx is not None)

        if trial is not None:
            trial.decision(result, accepted)
        if on_event is not None:
            on_event(dict(type="verdict", **result))
        print(
            f"REQ {rid} STEP {before}: {last} | {v.winning_votes}/{len(obs)} | {action} | ref {ref_before}->{ref.top.index}",
            flush=True,
        )
        # An interrupted window is not a confirmed hand-free event; keep local only.
        if not interrupted:
            upload(result, details, pairs, support)

    def operator_confirm(pair, vw, vf):
        """작업자가 '맞음'을 눌러 보류 중인 단계를 정답으로 넘김. 시스템 판정이 아니라 개입으로 기록."""
        nonlocal accepted, plan, ref, halted, last, review_reason, confirm_ctx
        nonlocal skip_ctx
        ctx, confirm_ctx, skip_ctx = confirm_ctx, None, None
        before, ref_before = accepted + 1, ref.top.index
        ref, plan = ctx["pair"], ctx["proposal"]
        accepted += 1
        halted, review_reason, last = False, "", "OPERATOR_CONFIRM"
        result = dict(
            request_id=rid,
            step_before=before,
            step_after=accepted + 1 if accepted < len(design["steps"]) else "complete",
            reference_top_before=ref_before,
            reference_top_after=ref.top.index,
            request_time_s=pair.time_s,
            decision_video_time_s=pair.time_s,
            samples=0,
            votes=0,
            verdict="OPERATOR_CONFIRM",
            errors="",
            details=f"operator accepted; system saw {ctx['seen']}",
            window_stop="",
            guard_review="",
            action="operator_confirm",
            assembly_verdict="pending",
        )
        vw.writerow(result)
        vf.flush()
        results.append(result)
        if on_event is not None:
            on_event(dict(type="verdict", **result))
        print(f"REQ {rid} STEP {before}: OPERATOR_CONFIRM | ref {ref_before}->{ref.top.index}")

    def operator_skip(pair, vw, vf):
        """작업자가 '넘어가기'를 눌러 보류 중인 단계를 넘김. 정답 처리가 아니라 skip 으로 기록."""
        nonlocal accepted, plan, ref, halted, last, review_reason, confirm_ctx, skip_ctx
        ctx, skip_ctx, confirm_ctx = skip_ctx, None, None
        before, ref_before = accepted + 1, ref.top.index
        ref, plan = ctx["pair"], ctx["proposal"]
        moved = ""
        if rt.get("skip_use_seen_position", False) and ctx.get("seen") is not None:
            x, y, orient, layer = ctx["seen"]
            want = plan[accepted]
            rot = want.rot if orient is None else int(orient)
            sx, sy = footprint(blocks[want.block], rot)
            if (x, y, sx, sy, layer) != (want.x, want.y, want.sx, want.sy, want.layer) and (
                0 <= x and 0 <= y and x + sx <= w and y + sy <= h
            ):
                # 이미 확정된 단계는 그대로, 넘긴 단계는 실제 위치, 그 뒤는 실제 위치 기준으로 다시 펼침
                fixed = {q.step: q for q in plan[:accepted]}
                fixed[want.step] = replace(want, x=x, y=y, sx=sx, sy=sy, rot=rot, layer=layer)
                plan = resolve(design, blocks, fixed=fixed)
                moved = f"; plan moved to seen ({x},{y}) rot {rot} layer {layer}"
        accepted += 1
        halted, review_reason, last = False, "", "OPERATOR_SKIP"
        result = dict(
            request_id=rid,
            step_before=before,
            step_after=accepted + 1 if accepted < len(design["steps"]) else "complete",
            reference_top_before=ref_before,
            reference_top_after=ref.top.index,
            request_time_s=pair.time_s,
            decision_video_time_s=pair.time_s,
            samples=0,
            votes=0,
            verdict="OPERATOR_SKIP",
            errors="",
            details=f"operator skipped; last verdict {ctx['verdict']}{moved}",
            window_stop="",
            guard_review="",
            action="operator_skip",
            assembly_verdict="pending",
        )
        vw.writerow(result)
        vf.flush()
        results.append(result)
        if on_event is not None:
            on_event(dict(type="verdict", **result))
        print(f"REQ {rid} STEP {before}: OPERATOR_SKIP | ref {ref_before}->{ref.top.index}")

    def skip_requested():
        """서버(QueueSource.take_skip)·미리보기(s 키) 중 하나라도 눌렸으면 True (한 번 쓰면 지움)."""
        hit = False
        take = getattr(source, "take_skip", None)
        if take is not None:
            hit = bool(take()) or hit
        if controls.skip_requested:
            controls.skip_requested = False
            hit = True
        return hit

    def confirm_requested():
        """서버(QueueSource.take_confirm)·미리보기(c 키) 중 하나라도 눌렸으면 True (한 번 쓰면 지움)."""
        hit = False
        take = getattr(source, "take_confirm", None)
        if take is not None:
            hit = bool(take()) or hit
        if controls.confirm_requested:
            controls.confirm_requested = False
            hit = True
        return hit

    def frame_event(pair, state, judging, hand):
        """서버로 보낼 프레임 결과: 상태, 다음 단계, 다음 위치 사각형(영상 픽셀)."""
        active = plan or default_plan
        target = active[accepted] if accepted < len(active) else None
        pose = estimate_pose(
            pair.top.image, min_markers=board["min_markers"], pad_px=board["pad_px"]
        )
        tracked = bool(pose.ok and not pose.stale)
        corners = None
        if tracked and target is not None and (plan is not None or accepted > 0):
            corners = target_corners_px(pose.H, target, STUD_MM)
        return dict(
            type="frame",
            t=round(pair.time_s, 3),
            index=pair.top.index,
            pose_ok=tracked,
            markers=list(pose.markers),
            state="judge" if judging else state,
            hand=bool(hand),
            hold=bool(halted),
            hold_reason=review_reason or None,
            step=min(accepted + 1, len(design["steps"])),
            total=len(design["steps"]),
            complete=accepted >= len(design["steps"]),
            next=(
                None
                if target is None
                else dict(
                    block=target.block,
                    layer=target.layer,
                    x=target.x,
                    y=target.y,
                    rot=target.rot,
                    corners_px=corners,
                )
            ),
            last_verdict=last,
            confirmable=confirm_ctx is not None,
            skippable=skip_ctx is not None,
        )

    controls = PreviewControls()
    controls.live_mode = live_mode

    def render(pair, state, snapshot=False, final=False):
        active = plan or default_plan
        target = active[accepted] if accepted < len(active) else None
        pose = estimate_pose(pair.top.image)
        tracked = bool(pose.ok and not pose.stale)
        kind = warning_kind(halted, last, tracked, target)
        cam = camera if a.ar_mode == "3d" else None
        height = float(side["block_height_mm"])
        max_err = float(cal["max_reprojection_error_px"])
        poly, pose3d = (
            warning_polygon(pair.top.image, pose, target, cam, height, z, max_err, STUD_MM)
            if kind
            else (None, None)
        )
        obs = GeometryObservation(pose=pose, pose3d=pose3d, reason="pending")
        kwargs = dict(
            status="pending",
            camera=cam,
            block_height_mm=height,
            plate_surface_z_mm=z,
            max_reprojection_error_px=max_err,
        )
        shown_target = target if tracked else None
        alt = None
        image = None
        if kind and poly is not None:
            try:
                image = render_warning_variant(
                    render_guidance,
                    pair.top.image,
                    obs,
                    shown_target,
                    len(active),
                    kwargs,
                    poly,
                    warning_color(kind, 0),
                )
                if image is not None and kind == "wrong":
                    alt = render_warning_variant(
                        render_guidance,
                        pair.top.image,
                        obs,
                        shown_target,
                        len(active),
                        kwargs,
                        poly,
                        warning_color(kind, 0.51),
                    )
                if image is None or (kind == "wrong" and alt is None):
                    image = alt = None
                    if not getattr(controls, "warned_stroke", False):
                        print(
                            "UI: original AR stroke could not be matched; keeping original guide and error card.",
                            flush=True,
                        )
                        controls.warned_stroke = True
            except (TypeError, ValueError, AttributeError, cv2.error) as exc:
                image = alt = None
                if not getattr(controls, "warned_stroke", False):
                    print("UI: original AR stroke recolor unavailable:", exc, flush=True)
                    controls.warned_stroke = True
        if image is None:
            image = render_guidance(pair.top.image, obs, shown_target, len(active), **kwargs)
        end = top_display_height(image, pair.top.image.shape, pose)
        image = image[:end]
        alt = (
            alt[:end]
            if alt is not None and alt.shape[1:] == image.shape[1:] and alt.shape[0] >= end
            else None
        )
        fps = n / max(time.perf_counter() - start, 1e-6)
        view_args = dict(
            accepted=accepted,
            total=len(active),
            target=target,
            anchored=plan is not None,
            state=state,
            verdict=last,
            held=halted,
            review=review_reason,
            tracked=tracked,
            time_s=pair.time_s,
            final=final,
            plan=active,
            fps=fps,
            design_id=design_id,
            confirmable=confirm_ctx is not None,
            skippable=skip_ctx is not None,
        )

        def compose(size):
            normal = build_user_view(
                image, None if pair.side is None else pair.side.image, **view_args, view_size=size
            )
            dim = None
            if alt is not None:
                # Only replace the TOP video panel; all UI elements are identical.
                import cv2

                dim = normal.copy()
                scale = size[0] / VIEW_W
                x, y, w, h = fit_rect(alt.shape, tuple(round(v * scale) for v in TOP_BOX))
                interpolation = (
                    cv2.INTER_AREA if w <= alt.shape[1] and h <= alt.shape[0] else cv2.INTER_CUBIC
                )
                dim[y : y + h, x : x + w] = cv2.resize(alt, (w, h), interpolation=interpolation)
            return normal, dim

        display, dim = compose(controls.native_size() if a.preview else DEFAULT_VIEW_SIZE)
        if snapshot:
            save_frame(out / f"ar_{pair.top.index:04d}.jpg", draw_controls(display))
        if a.preview:
            controls.update(display, dim, kind, final, builder=compose)
            return controls.poll()
        return False

    try:
        with ExitStack() as stack:
            source = stack.enter_context(
                frames
                if frames is not None
                else open_source(top_path, side_path, a.side_offset, a.max_skew_ms)
            )
            hand_conf = float(rt["hand_min_confidence"])
            if a.parallel_hands and side_path is not None:
                detect_parallel = stack.enter_context(
                    parallel_hand_detectors(lambda st, m: HandDetector(st, m, hand_conf), a.model)
                )
            else:
                td = HandDetector(stack, a.model, hand_conf)
                sd = HandDetector(stack, a.model, hand_conf) if side_path is not None else None
            ff = stack.enter_context(
                (out / "frame_votes.csv").open("w", encoding="utf-8", newline="")
            )
            fw = csv.DictWriter(ff, fieldnames=frame_fields)
            fw.writeheader()
            vf = stack.enter_context(
                (out / "step_verdicts.csv").open("w", encoding="utf-8", newline="")
            )
            vw = csv.DictWriter(vf, fieldnames=verdict_fields)
            vw.writeheader()
            hf = stack.enter_context(
                (out / "hand_states.csv").open("w", encoding="utf-8", newline="")
            )
            hw = csv.writer(hf)
            hw.writerow(
                [
                    "top_index",
                    "side_index",
                    "time_s",
                    "side_time_s",
                    "skew_ms",
                    "top_hand_count",
                    "side_hand_count",
                    "top_motion_ratio",
                    "side_motion_ratio",
                    "gate_state",
                    "request",
                    "hand_version",
                    "gate_reason",
                ]
            )
            if a.upload:
                if request(base, "/health").get("status") != "ok":
                    raise RuntimeError("API health check failed")
                sid = request(
                    base,
                    "/sessions",
                    {"design_id": design_id, "participant": "RETRY_" + session, "mode": "ar"},
                )["session_id"]
                save_receipt()
            if a.preview:
                controls.open()
            print("HAND DETECTORS READY | one pass, no saved logs", flush=True)
            for pair in perf.iterate(source):
                n += 1
                last_pair = pair
                if pair.top.image.shape[1::-1] != tuple(top["resolution_wh"]) or (
                    pair.side is not None
                    and pair.side.image.shape[1::-1] != tuple(side["resolution_wh"])
                ):
                    raise ValueError("Calibration resolution mismatch")
                if pair.side is None:  # 트랙 2: 상단만
                    with perf.measure("hand_top"):
                        th, _ = td.detect(hand_frame(pair.top, a.hand_max_side))
                    sh = 0
                elif a.parallel_hands:
                    # Measure joint wall time once; avoid double-counting overlap.
                    with perf.measure("hand_pair_parallel"):
                        (th, _), (sh, _) = detect_parallel(
                            hand_frame(pair.top, a.hand_max_side),
                            hand_frame(pair.side, a.hand_max_side),
                        )
                else:
                    with perf.measure("hand_top"):
                        th, _ = td.detect(hand_frame(pair.top, a.hand_max_side))
                    with perf.measure("hand_side"):
                        sh, _ = sd.detect(hand_frame(pair.side, a.hand_max_side))
                with perf.measure("motion"):
                    tm = top_motion(pair.top.image)
                    sm = 0.0 if pair.side is None else ms.update(pair.side.image)
                hand = bool(th or sh)
                motion = tm is None or sm is None or max(tm, sm) >= float(rt["motion_ratio"])
                if confirm_requested() and confirm_ctx is not None and pending is None:
                    operator_confirm(pair, vw, vf)
                if skip_requested() and skip_ctx is not None and pending is None:
                    operator_skip(pair, vw, vf)
                r = gate.update(
                    pair.time_s,
                    hand,
                    motion,
                    top_hand=th,
                    top_motion=tm,
                    image=pair.top.image,
                )
                snapshot = False
                hw.writerow(
                    [
                        pair.top.index,
                        None if pair.side is None else pair.side.index,
                        pair.time_s,
                        None if pair.side is None else pair.side.time_s,
                        pair.skew_ms,
                        th,
                        sh,
                        tm,
                        sm,
                        r.state,
                        int(r.request),
                        a.hand_version,
                        getattr(r, "reason", ""),
                    ]
                )
                if ref is None:
                    pose = estimate_pose(pair.top.image)
                    if live_mode:
                        from live_camera_setup import confirm_empty
                        from app_realtime_live import live_commit_clear

                        if pair.side is None:
                            raise RuntimeError("Live mode requires SIDE frames")

                        if hand or motion or not pose.ok or pose.stale:
                            continue

                        if not confirm_empty(pair):
                            raise RuntimeError("Empty board confirmation cancelled")

                        if not live_commit_clear(
                            frames,
                            pair,
                            tuple(top["motion_roi"]),
                            roi,
                        ):
                            print("Board changed; confirm again", flush=True)
                            continue
                    else:
                        if pair.time_s >= 2.0 or hand or not pose.ok or pose.stale:
                            raise RuntimeError("Initial empty reference not usable")

                    if lcfg.get("source", "side") == "top":
                        auto_calibration = {"status": "skipped_top"}
                    else:
                        if pair.side is None:
                            raise RuntimeError(
                                "SIDE frame required for layer calibration"
                            )

                        layer_cfg, auto_calibration = initialize_side_layer(
                            pair.side.image,
                            layer_cfg,
                            lcfg,
                            side,
                        )

                    print("SIDE CALIBRATION:", auto_calibration, flush=True)
                    if live_mode:
                        if not live_commit_clear(
                            frames,
                            pair,
                            tuple(top["motion_roi"]),
                            roi,
                        ):
                            continue

                    ref = pair
                    initial_pair = dict(
                        top_index=pair.top.index,
                        side_index=None if pair.side is None else pair.side.index,
                        top_time_s=pair.top.time_s,
                        side_time_s=None if pair.side is None else pair.side.time_s,
                    )
                    snapshot = True

                    if not live_mode and a.hand_version == "v4":
                        gate.reset(pair.top.image)
                        quiet_buf.clear()
                        continue

                    if live_mode:
                        trial.begin()
                        gate.reset(pair.top.image)
                        quiet_buf.clear()
                        r = gate.update(
                            pair.time_s,
                            False,
                            False,
                            top_hand=False,
                            top_motion=0.0,
                            image=pair.top.image,
                        )
                        continue

                if pending is not None:
                    why = pending.feed(pair, not (hand or motion), r.request)
                    if why == "hand_or_motion" and lookback_on:
                        fill = lookback_fill(
                            pending.lookback, pending.samples, pending.count, pending.spacing
                        )
                        if fill is not None:
                            pending.samples, why = fill, "lookback_fill"
                    if why is not None:
                        finish(pending, why, pair, fw, vw, ff, vf)
                        if a.auto_confirm and confirm_ctx is not None:
                            operator_confirm(pair, vw, vf)
                        elif a.auto_skip and skip_ctx is not None:
                            cascade = review_reason == "previous_step_unconfirmed"
                            holds = sum(
                                r["step_before"] == accepted + 1
                                and r["action"] == "hold_and_retry"
                                and r["window_stop"] in ("sample_limit", "lookback_fill")
                                for r in results
                            )
                            definite = a.auto_skip_mode == "wrong" and (
                                last.startswith("WRONG") or last == "MULTIPLE_ERRORS"
                            )
                            if cascade or (halted and (definite or holds >= 2)):
                                # stuck: 오류를 안 고친 채 다음 블록을 놓은 창 → 오류 장면 기준으로 넘기고 같은 창을 다음 단계로
                                moved_on = a.auto_skip_mode == "stuck" and bool(skip_ctx.get("definite"))
                                operator_skip(pair, vw, vf)
                                if (cascade or moved_on) and accepted < len(design["steps"]):
                                    # 다음 단계 블록이 이미 놓인 창 → 넘긴 뒤 같은 창을 다음 단계로 다시 판정
                                    finish(pending, why, pair, fw, vw, ff, vf)
                        pending = None
                        snapshot = True
                if r.request:
                    rid += 1

                    if trial is not None:
                        trial.request(rid)
                    if accepted == len(design["steps"]):
                        result = dict(
                            request_id=rid,
                            step_before=accepted + 1,
                            step_after=(
                                accepted + 1 if accepted < len(design["steps"]) else "complete"
                            ),
                            reference_top_before=ref.top.index,
                            reference_top_after=ref.top.index,
                            request_time_s=pair.time_s,
                            decision_video_time_s=None,
                            samples=0,
                            votes=0,
                            verdict="COMPLETE_REPLAY",
                            errors="",
                            window_stop="",
                            guard_review="",
                            action="not_evaluated",
                            assembly_verdict="pending",
                        )
                        vw.writerow(result)
                        vf.flush()
                        results.append(result)
                        print(f'REQ {rid}: {result["verdict"]}', flush=True)
                    elif pending is None:
                        pending = window_class(pair.time_s, pair.top.index, **window_kw)
                        pending.lookback = list(quiet_buf)
                        pending.feed(pair, not (hand or motion))
                if hand or motion:
                    quiet_buf.clear()  # 조용한 구간이 끊기면 새로 모음
                else:
                    quiet_buf.append(pair)
                if live_mode and accepted == len(design["steps"]):
                    stop = "complete"
                    break

                if on_event is not None:
                    on_event(frame_event(pair, r.state, pending is not None, hand))
                if n % 100 == 0:
                    print(f"PAIR {n}: {r.state} | simulated accepted {accepted}", flush=True)
                if should_render(snapshot, a.preview, n, a.preview_stride):
                    if perf.call(
                        "ar_render_preview",
                        render,
                        pair,
                        "JUDGING" if pending is not None else r.state,
                        snapshot,
                    ):
                        stop = "user_interrupt"
                        break
                elif a.preview:
                    if controls.poll():
                        stop = "user_interrupt"
                        break
            if pending is not None and last_pair is not None:
                # An incomplete final window cannot advance, even if some votes agree.
                finish(
                    pending,
                    "eof_in_window" if stop == "eof" else "user_interrupt",
                    last_pair,
                    fw,
                    vw,
                    ff,
                    vf,
                )
            if not n:
                raise RuntimeError("No paired frames processed")
            if a.upload:
                saved = request(base, f"/sessions/{sid}/steps")
                readback = len(saved) == len(records) and all(
                    row["event_id"] == rec["event_id"]
                    and all(row.get(k) == v for k, v in rec["event"].items())
                    for row, rec in zip(saved, records)
                )
                save_receipt()
                if not readback:
                    raise RuntimeError("API readback mismatch")
    except KeyboardInterrupt:
        stop = "user_interrupt"
    except Exception as exc:
        stop = "error"
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        elapsed = time.perf_counter() - start
        summary = dict(
            mode=(
                "live_camera_diagnostic"
                if live_mode
                else "one_pass_retry_file_simulation"
            ),
            video_pair=session,
            initial_pair=initial_pair,
            stop_reason=stop,
            error=error,
            processed_pairs=n,
            requests=rid,
            simulated_accepted_steps=accepted,
            operator_confirms=sum(r["action"] == "operator_confirm" for r in results),
            operator_skips=sum(r["action"] == "operator_skip" for r in results),
            total_steps=len(design["steps"]),
            counts=dict(Counter(r["verdict"] for r in results)),
            held_on_unaccepted_change=halted,
            retry_holds=sum(r["action"] == "hold_and_retry" for r in results),
            guard_reviews=sum(bool(r.get("guard_review")) for r in results),
            side_offset_s=a.side_offset,
            plate_surface_z_mm=z,
            calibration_status=cal.get("status"),
            physical_sync_verified=False,
            assembly_verdict="pending",
            elapsed_wall_s=elapsed,
            processed_pairs_per_second=n / elapsed if elapsed else None,
            api_session_id=sid,
            api_events=len(records),
            api_readback_ok=readback,
            pair_stats=asdict(source.stats) if source else None,
            limitations=[
                "first paired board visually confirmed empty",
                "provisional calibration and offset; similarity proxy",
                "one-pass causal frame sampling, not live webcam timing",
                "retry at next hand-gate request; no actual approval or automatic rollback; reverse/residual change guard is conservative and not a full-board proof; completion stops additional checks",
                "API final is a compatibility label; all verdicts pending",
                "synchronous processing may be too slow for live capture",
            ],
        )
        if live_mode:
            summary["ui_mode"] = "dual_view_live_hd"
            summary["experiment_result"] = "experiment_result.json"
            summary["physical_sync_verified"] = False
            summary["independent_gt_verified"] = False
            summary["assembly_verdict"] = "pending"

            summary["limitations"] = [
                "Live diagnostic; independent final-board verification pending",
                "Host timestamps are not sensor exposure timestamps",
                "Dropped frames may hide short hand movements",
                "Fresh ROI guard cannot prove absence of intervening motion",
                "Operator confirmation and skip disabled",
                "No automatic rollback",
            ]

            trial.paused = controls.live_pause_requested
            trial.finish(stop, accepted)
        else:
            summary["ui_mode"] = "dual_view_recorded_demo_hd"
        summary["ar_recolor_unavailable"] = bool(getattr(controls, "warned_stroke", False))
        summary["ui_restart_requested"] = controls.restart
        summary["limitations"].append(
            "UI pause and display overhead are included in wall time; FPS is not a controlled benchmark."
        )
        summary["performance_settings"] = dict(
            preview=a.preview,
            preview_stride=a.preview_stride,
            hand_max_side=a.hand_max_side,
            parallel_hands=a.parallel_hands,
        )
        # 이 실행이 어떤 설정으로 돌았는지 (baseline 비교·재현용)
        summary["design_id"] = design_id
        summary["judge_settings"] = dict(
            hand_version=a.hand_version,
            hand_gate=dict(hg),
            hand_v4_roi_native=(
                list(top["motion_roi"])
                if a.hand_version == "v4" else None
            ),
            hand_v4_native_resolution=(
                list(top["resolution_wh"])
                if a.hand_version == "v4" else None
            ),
            hand_v4_motion_ratio=(
                0.006 if a.hand_version == "v4" else None
            ),
            hand_v4_online_adaptation=(
                a.hand_version == "v4"
            ),
            d1_data_dir=str(data),
            layer_source=lcfg["source"],
            layer_min_height_mm=lcfg.get("min_height_mm"),
            cascade_guard=bool(rt["cascade_guard"]),
            recog=dict(
                backbone=rcfg["backbone"],
                use_head=rcfg["use_head"],
                use_color=rcfg["use_color"],
                use_area=rcfg["use_area"],
                head_path=rcfg["head_path"].format(backbone=rcfg["backbone"]),
                registry_path=rcfg["registry_path"].format(backbone=rcfg["backbone"]),
                registered=registered,
            ),
            ar_mode=a.ar_mode,
            device=a.device,
            config=str(cfgpath),
            calibration=str(calpath),
        )
        if a.parallel_hands:
            summary["limitations"].append(
                "parallel hand mode is experimental; compare decision trace and validate on target hardware"
            )
        timing = perf.report()
        measured = sum(x["seconds"] for x in timing.values())
        (out / "performance.json").write_text(
            json.dumps(
                dict(
                    elapsed_wall_s=elapsed,
                    processed_pairs=n,
                    processed_pairs_per_second=summary["processed_pairs_per_second"],
                    stages=timing,
                    unattributed_seconds=max(0, elapsed - measured),
                    settings=summary["performance_settings"],
                ),
                indent=2,
                allow_nan=False,
            ),
            encoding="utf-8",
        )
        (out / "realtime_summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
        )
        print(json.dumps(summary, indent=2))
        print("SAVED:", out)
        if a.preview:
            try:
                if stop == "eof" and error is None and last_pair is not None and ref is not None:
                    print("Video ended. Choose Restart or Close in the preview window.", flush=True)
                    render(last_pair, "EOF", final=True)
            except Exception as exc:
                print("UI close warning:", exc, flush=True)
            finally:
                cv2.destroyAllWindows()

    if live_mode and controls.restart:
        print(
            "Live restart requires relaunch and empty-board confirmation",
            flush=True,
        )

    if not live_mode and controls.restart and error is None:
        from datetime import datetime

        args = []
        skip = False
        for item in sys.argv[1:]:
            if skip:
                skip = False
                continue
            if item == "--output":
                skip = True
                continue
            if item.startswith("--output="):
                continue
            args.append(item)
        fresh = out.with_name(out.name + "_restart_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        sys.argv = [sys.argv[0], *args, "--output", str(fresh)]
        return True
    return False


if __name__ == "__main__":
    while main():
        pass
