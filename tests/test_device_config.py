"""장치별 설정(configs/device_*.yaml) 합치기, 상단만 입력, 서버 프레임 줄, 목표 사각형 좌표."""

from types import SimpleNamespace

import numpy as np
import pytest

from assembleguide.app import target_corners_px
from assembleguide.common.config import deep_merge, list_devices, load_config
from assembleguide.common.video_source import Frame, FramePair


def test_deep_merge_keeps_other_keys():
    base = {"recog": {"backbone": "a", "md5": {"a": 1, "b": 2}}, "judge": {"k": 5}}
    out = deep_merge(base, {"recog": {"md5": {"b": 3}}})
    assert out == {"recog": {"backbone": "a", "md5": {"a": 1, "b": 3}}, "judge": {"k": 5}}
    assert base["recog"]["md5"]["b"] == 2  # 원본은 그대로


def test_no_device_is_default():
    cfg = load_config()
    assert cfg["device"] is None and cfg["recog"]["backbone"] == "dinov2_vits14"


def test_devices_exist_and_override():
    assert {"webcam", "phone"} <= set(list_devices())
    web = load_config(device="webcam")
    assert web["recog"]["backbone"] == "resnet18" and "webmix" in web["recog"]["head_path"]
    assert web["layer"]["source"] == "side" and not web["device"].get("top_only")
    assert web["judge"] == load_config()["judge"]  # 판정 숫자는 공통
    phone = load_config(device="phone")
    assert phone["device"]["top_only"] and phone["layer"]["source"] == "top"
    assert phone["recog"]["registry_path"] != web["recog"]["registry_path"]


def test_phone_live_differs_only_in_calibration_and_stabilize():
    """실시간 폰 브라우저 설정 = phone + 확대 환산 보정 파일 + 흔들림 보정 + 옆 블록 지우기 (트러블슈팅 54~56)."""
    live, phone = load_config(device="phone_live"), load_config(device="phone")
    assert live["device"]["calibration"].endswith("phone_live.yaml")
    assert live["realtime"]["motion_stabilize"] is True
    assert phone["realtime"]["motion_stabilize"] is False  # D2 녹화·웹캠은 예전 그대로
    assert load_config(device="webcam")["realtime"]["motion_stabilize"] is False
    assert live["recog"]["mask_confirmed"]["enabled"] and live["recog"]["mask_confirmed"]["layer1_only"]
    assert not phone["recog"]["mask_confirmed"]["enabled"]  # D2 평가 설정은 그대로
    assert live["change"]["extra"]["min_thickness_mm"] == 8  # 얇은 띠 무시 (트러블슈팅 57)
    assert phone["change"]["extra"]["min_thickness_mm"] == 0
    strip = lambda c: {k: v for k, v in c.items() if k not in ("device", "realtime", "recog", "change")}
    assert strip(live) == strip(phone)
    gl, gp = dict(live["recog"]), dict(phone["recog"])
    gl.pop("mask_confirmed"), gp.pop("mask_confirmed")
    assert gl == gp
    rl, rp = dict(live["realtime"]), dict(phone["realtime"])
    rl.pop("motion_stabilize"), rp.pop("motion_stabilize")
    assert rl == rp
    cl, cp = dict(live["change"]), dict(phone["change"])
    cl["extra"], cp["extra"] = dict(cl["extra"], min_thickness_mm=0), cp["extra"]
    assert cl == cp


def test_unknown_device():
    with pytest.raises(FileNotFoundError):
        load_config(device="nope")


def test_top_only_pair_has_zero_skew():
    pair = FramePair(Frame(0, 0.5, np.zeros((2, 2, 3), np.uint8)), None, 0.0)
    assert pair.skew_ms == 0.0 and pair.time_s == 0.5


def test_target_corners_identity_homography():
    # H = 단위 행렬이면 픽셀 = mm. 2x4 블록 (x=1, y=2) → 16 mm 칸
    target = SimpleNamespace(x=1, y=2, sx=4, sy=2)
    c = target_corners_px(np.eye(3), target, 16.0)
    assert c == [[16.0, 32.0], [80.0, 32.0], [80.0, 64.0], [16.0, 64.0]]
    assert target_corners_px(None, target, 16.0) is None


def test_queue_source_drops_oldest_and_resizes():
    from server.stream import QueueSource

    q = QueueSource((40, 80), maxsize=2)
    for i in range(3):
        q.push(np.zeros((80, 40, 3), np.uint8), t=i * 0.1)
    assert q.dropped == 1
    q2 = QueueSource((40, 80))
    q2.push(np.zeros((160, 80, 3), np.uint8), t=0.0)  # 같은 비율 → 줄임
    with pytest.raises(ValueError):
        q2.push(np.zeros((40, 80, 3), np.uint8))  # 비율 다름


def test_queue_source_confirm_is_taken_once():
    from server.stream import QueueSource

    q = QueueSource((40, 80))
    assert q.take_confirm() is False
    q.confirm()
    assert q.take_confirm() is True and q.take_confirm() is False
    q.skip()
    assert q.take_confirm() is False
    assert q.take_skip() is True and q.take_skip() is False


def test_hand_gate_motion_arming():
    from assembleguide.hand.gate import HandGate

    off = HandGate(0.1, 2, 1.0)
    on = HandGate(0.1, 2, 1.0, motion_arm_frames=2)
    states_off, states_on = [], []
    for i, m in enumerate([True, True, False, False, False]):
        states_off.append(off.update(i * 0.1, False, m).state)
        states_on.append(on.update(i * 0.1, False, m).state)
    assert "JUDGE_REQUEST" not in states_off  # 손 없이 움직임만 → 기존엔 무장 안 됨
    assert states_on[1] == "HAND_IN" and "JUDGE_REQUEST" in states_on


def test_reverse_occlusion_rule():
    from types import SimpleNamespace as N

    from assembleguide.app import reverse_is_occlusion

    cfg = dict(ignore_occluded=True, min_area_mm2=200, adjacent_mm=1, covered_frac=0.6)
    rmask = np.zeros((10, 10), bool)
    rmask[2:4, 2:6] = True
    fmask = np.zeros((10, 10), bool)
    fmask[3:8, 2:6] = True
    rev = N(region=N(mask=rmask, area_mm2=500))
    fwd = N(region=N(mask=fmask))
    assert reverse_is_occlusion(rev, fwd, cfg, 1.0)  # 새 블록이 덮음
    far = np.zeros((10, 10), bool)
    far[8:10, 8:10] = True
    assert not reverse_is_occlusion(rev, N(region=N(mask=far)), cfg, 1.0)
    assert not reverse_is_occlusion(rev, None, cfg, 1.0)  # 진짜로 없어짐
    assert reverse_is_occlusion(N(region=N(mask=rmask, area_mm2=53)), None, cfg, 1.0)  # 작은 띠
    assert not reverse_is_occlusion(rev, fwd, dict(cfg, ignore_occluded=False), 1.0)


def test_reverse_occlusion_by_color_coverage():
    from types import SimpleNamespace as N

    from assembleguide.app import reverse_is_occlusion

    cfg = dict(ignore_occluded=True, min_area_mm2=0, adjacent_mm=1, covered_frac=0.6)
    color = dict(plate_hue=[35, 90], sat_min=70, val_min=50)
    rmask = np.zeros((10, 10), bool)
    rmask[2:5, 2:5] = True
    rev = N(region=N(mask=rmask, area_mm2=500))
    green = np.zeros((10, 10, 3), np.uint8)
    green[:] = (40, 160, 40)  # 판 초록 (BGR)
    blue = green.copy()
    blue[2:5, 2:5] = (200, 60, 20)  # 위에 파랑 블록이 덮음
    assert reverse_is_occlusion(rev, None, cfg, 1.0, blue, color)
    assert not reverse_is_occlusion(rev, None, cfg, 1.0, green, color)  # 판이 드러남 = 진짜 빠짐


def test_lookback_fill_only_spaced_quiet_frames():
    from types import SimpleNamespace as N

    from assembleguide.app import lookback_fill

    quiet = [N(time_s=t) for t in (0.0, 0.03, 0.06, 0.10, 0.13)]
    got = lookback_fill(quiet, [N(time_s=0.20)], 3, 0.06)
    assert [p.time_s for p in got] == [0.06, 0.13, 0.20]
    assert lookback_fill(quiet[:1], [N(time_s=0.20)], 3, 0.06) is None


def test_resolve_fixed_moves_dependents():
    from assembleguide.common.design import load_blocks, load_design, resolve
    from dataclasses import replace

    blocks, d = load_blocks(), load_design("designs/D01.json")
    plan = resolve(d, blocks)
    moved = replace(plan[2], x=plan[2].x + 1)  # 3단계 Y2x8 을 한 칸 옆에 놓고 넘김
    new = resolve(d, blocks, fixed={q.step: q for q in plan[:2]} | {3: moved})
    assert new[2].x == plan[2].x + 1 and new[4].x == plan[4].x + 1  # 5단계(Y2x8 기준)도 따라감
    assert new[3] == plan[3]  # 4단계(B2x2 기준)는 그대로


def test_merge_split_same_color_pieces():
    import numpy as np

    from assembleguide.board.pose import RectifyGrid
    from assembleguide.change.diff import _largest

    grid = RectifyGrid(4.0, 24.0, (192.0, 96.0))
    cfg = {"open_mm": 1, "min_area_mm2": 50,
           "merge": {"enabled": True, "gap_mm": 6, "hue_tol": 12, "max_merged_mm": 140}}
    mask = np.zeros((480, 960), bool)
    mask[200:330, 300:420] = True  # 왼쪽 반
    mask[200:330, 436:556] = True  # 반사로 4 mm 띄워진 오른쪽 반
    hue = np.full(mask.shape, 3.0)
    assert _largest(mask, grid, cfg, hue=hue).area_mm2 > 1.9 * 120 * 130 / 16
    cfg["merge"]["enabled"] = False
    assert _largest(mask, grid, cfg, hue=hue).area_mm2 < 1.1 * 120 * 130 / 16


def test_find_stacked_block_needs_texture_change():
    import numpy as np

    from assembleguide.board.pose import RectifyGrid
    from assembleguide.change.block import find_stacked_block

    grid = RectifyGrid(4.0, 24.0, (192.0, 96.0))
    ref = np.full((480, 960, 3), (0, 200, 220), np.uint8)
    cfg = {"search_mm": 16, "min_grad_diff": 3}  # 합성 무늬라 실제 기준(15)보다 낮게
    assert find_stacked_block(ref, ref.copy(), grid, (2, 3, 2, 2), cfg) is None
    cur = ref.copy()
    u0, v0 = (int(t) for t in grid.mm_to_px(32, 48))
    for k in range(4):  # 새 블록 윤곽 + 스터드 무늬
        cur[v0 + 20 + 64 * (k // 2) : v0 + 44 + 64 * (k // 2), u0 + 20 + 64 * (k % 2) : u0 + 44 + 64 * (k % 2)] = (0, 120, 140)
    r = find_stacked_block(ref, cur, grid, (2, 3, 2, 2), cfg)
    assert r is not None and abs(r.bbox_mm[0] - 32) <= 8 and abs(r.bbox_mm[1] - 48) <= 8


def test_fit_footprint_ignores_side_face_strip():
    import numpy as np

    from assembleguide.board.pose import RectifyGrid
    from assembleguide.change.block import fit_footprint

    grid = RectifyGrid(4.0, 24.0, (192.0, 96.0))
    mask = np.zeros((480, 960), bool)

    def box(x0, y0, x1, y1):
        u0, v0 = (int(t) for t in grid.mm_to_px(x0, y0))
        u1, v1 = (int(t) for t in grid.mm_to_px(x1, y1))
        mask[v0:v1, u0:u1] = True

    box(64, 16, 128, 48)  # 윗면 64×32 mm (R2x4)
    box(128, 20, 150, 48)  # 합쳐진 옆면 띠 → 영역 86 mm
    (cx, cy), fill = fit_footprint(mask, grid, 64, 32)
    assert abs(cx - 96) <= 1.5 and abs(cy - 32) <= 1.5 and fill > 0.95
    mask[:] = False
    box(64, 16, 96, 48)  # 틀의 절반쯤만 찬 영역 (조각 둘)
    box(120, 44, 150, 48)
    assert fit_footprint(mask, grid, 64, 32)[1] < 0.6


def test_lifted_overlap_runs_and_matches_planar_at_zero_height():
    import numpy as np

    from assembleguide.app import lifted_overlap
    from assembleguide.board.pose import RectifyGrid

    grid = RectifyGrid(4.0, 24.0, (192.0, 96.0))
    mask = np.zeros((480, 960), bool)
    u0, v0 = (int(t) for t in grid.mm_to_px(32, 48))
    mask[v0 : v0 + 128, u0 : u0 + 128] = True  # 32×32 mm, 판 (32,48) 에서 시작

    class Pose:  # 펴진 mm → 영상 px 가 그대로인 가짜 자세
        pass

    import assembleguide.ar.overlay as ov
    import assembleguide.board.pose3d as p3

    old = ov.project_points, p3.pixel_to_board
    ov.project_points = lambda pts, pose: np.asarray(pts, float)
    p3.pixel_to_board = lambda q, h, pose, cam: (q[0], q[1])
    try:
        half = lifted_overlap(mask, grid, Pose(), Pose(), None, 0.0, [(32, 48, 48, 80)])
        full = lifted_overlap(mask, grid, Pose(), Pose(), None, 0.0, [(0, 0, 192, 96)])
    finally:
        ov.project_points, p3.pixel_to_board = old
    assert abs(half - 0.5) < 0.05 and full == 1.0
