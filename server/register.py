"""현장 few-shot 등록 (트러블슈팅 56): 폰 앱 카메라로 블록 사진 3~5장을 찍어 등록. 재학습 없음.

    POST /register/empty?device=phone_live            (본문 = JPEG 1080x1920) 빈 판 기준 사진
    POST /register/shot?device=phone_live&block=B2x2  (본문 = JPEG) 블록 하나 놓은 사진 → 크롭 저장
    GET  /register/status?device=phone_live           블록마다 지금 쓰는 등록 방식·현장 사진 수
    POST /register/clear?device=phone_live&block=B2x2 그 블록 현장 사진 지우기 (앱에서 추가한 블록이면 블록도 지움)
    POST /register/block?device=phone_live&block=R2x3S 처음 보는 블록 추가 (ID 규칙으로 색·크기·형태, 사진은 /shot)

크롭은 앱 판정과 같은 방식(마커로 판 펴기 → 빈 판 대비 새 블록 → 같은 여백 크롭, BGR)으로 잘라
configs/device_{장치}.yaml 의 device.live_register_dir 에 D1 형식(meta.csv + {블록}/*.jpg)으로 쌓는다.
판정은 다음 서버 연결부터 이 사진으로 등록한다 (app.register_live).
"""

from __future__ import annotations

import base64
import csv
import shutil
import threading
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException, Request

from assembleguide.common.config import load_config

ROOT = Path(__file__).resolve().parents[1]
router = APIRouter(prefix="/register", tags=["register"])
META_FIELDS = ["path", "block_id", "area_mm2", "placement", "source", "session"]

_LOCK = threading.Lock()
_EMPTY: dict[str, np.ndarray] = {}  # 장치 → 빈 판 펴진 영상


def _cfg(device: str) -> dict:
    try:
        cfg = load_config(ROOT / "configs/default.yaml", device)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        raise HTTPException(400, str(exc)) from exc
    if not cfg["device"].get("live_register_dir"):
        raise HTTPException(400, f"{device}: 현장 등록을 쓰지 않는 장치 (device.live_register_dir 없음)")
    return cfg


def live_dir(cfg: dict) -> Path:
    """장치 설정의 현장 등록 폴더 (레포 기준 상대 경로 허용)."""
    p = Path(cfg["device"]["live_register_dir"])
    return p if p.is_absolute() else ROOT / p


def _blocks(cfg: dict) -> dict:
    """configs/blocks.yaml + 폰 앱에서 새로 추가한 블록 (blocks_live.yaml)."""
    from assembleguide.app import load_live_blocks
    from assembleguide.common.design import load_blocks

    return {**load_live_blocks(live_dir(cfg)), **load_blocks(ROOT / "configs/blocks.yaml")}


def _write_live_blocks(directory: Path, ids: list[str]) -> None:
    from assembleguide.app import LIVE_BLOCKS_FILE

    directory.mkdir(parents=True, exist_ok=True)
    text = "# 폰 앱 '새 블록 추가' (server/register.py). 색·크기·형태는 ID 규칙에서 읽음\nblocks:\n"
    text += "".join(f"  - {{id: {i}}}\n" for i in ids)
    (directory / LIVE_BLOCKS_FILE).write_text(text, encoding="utf-8")


async def _image(request: Request) -> np.ndarray:
    body = await request.body()
    if not body or len(body) > 8 * 1024 * 1024:
        raise HTTPException(400, "JPEG 본문이 없거나 너무 큼")
    im = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise HTTPException(400, "JPEG 해독 실패")
    return im


def _rectify(im: np.ndarray, cfg: dict):
    from assembleguide.board.pose import RectifyGrid, estimate_pose, rectify

    board = cfg["board"]
    grid = RectifyGrid.from_config(board, board_path=board["config"])
    pose = estimate_pose(
        im, min_markers=board["min_markers"], pad_px=board["pad_px"], board_path=board["config"]
    )
    if not pose.ok or pose.stale:
        raise HTTPException(422, "마커를 못 찾음: 마커 4개가 모두 보이게 해 주세요")
    return rectify(im, pose, grid), grid


def read_meta(directory: Path) -> list[dict]:
    """현장 등록 meta.csv 행 (없으면 빈 목록)."""
    meta = directory / "meta.csv"
    if not meta.is_file():
        return []
    with meta.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _write_meta(directory: Path, rows: list[dict]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "meta.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=META_FIELDS)
        w.writeheader()
        w.writerows({k: r.get(k, "") for k in META_FIELDS} for r in rows)


def status_rows(cfg: dict) -> list[dict]:
    """블록마다 {id, role, base, live, active}. active = 다음 연결에서 쓸 등록 방식."""
    from assembleguide.app import live_support

    rows = read_meta(live_dir(cfg))
    shots = int(cfg["recog"]["shots"])
    need = int(cfg["device"].get("live_register_min_shots", 3))
    out = []
    for bid, b in _blocks(cfg).items():
        if b.get("role") == "live":
            base = f"사진 필요 ({need}장 이상)"
        else:
            base = "미리 등록 파일" if b.get("role") == "base" else f"D1 사진 {shots}장"
        n = sum(r["block_id"] == bid for r in rows)
        use = live_support(rows, bid, shots, need)
        out.append(
            dict(
                id=bid,
                role=b.get("role", ""),
                base=base,
                live=n,
                active=f"현장 사진 {len(use)}장" if use else base,
            )
        )
    return out


@router.get("/status")
def status(device: str = "phone_live"):
    """등록된 블록 목록과 등록 방식."""
    cfg = _cfg(device)
    return {
        "device": device,
        "shots": int(cfg["recog"]["shots"]),
        "min_shots": int(cfg["device"].get("live_register_min_shots", 3)),
        "empty_ready": device in _EMPTY,
        "blocks": status_rows(cfg),
    }


@router.post("/empty")
async def empty(request: Request, device: str = "phone_live"):
    """빈 판 기준 사진 (손·블록 없이)."""
    cfg = _cfg(device)
    rect, _ = _rectify(await _image(request), cfg)
    with _LOCK:
        _EMPTY[device] = rect
    return {"ok": True, "message": "빈 판 등록됨. 이제 블록 하나를 놓고 '블록 찍기'"}


@router.post("/shot")
async def shot(request: Request, block: str, device: str = "phone_live"):
    """블록 하나 놓은 사진 → 앱과 같은 크롭 저장."""
    from assembleguide.change.block import observe_new_block
    from assembleguide.common.imageio import save_jpg

    cfg = _cfg(device)
    blocks = _blocks(cfg)
    if block not in blocks:
        raise HTTPException(400, f"모르는 블록: {block}")
    with _LOCK:
        ref = _EMPTY.get(device)
    if ref is None:
        raise HTTPException(409, "먼저 '빈 판 찍기'")
    cur, grid = _rectify(await _image(request), cfg)
    o = observe_new_block(ref, cur, grid, cfg["change"])
    if o is None:
        raise HTTPException(422, "새 블록을 못 찾음: 블록이 판 위에 하나만 있고 손이 빠졌는지 확인")
    if o.region.touches_edge:
        raise HTTPException(422, "블록이 판 가장자리에 걸림: 안쪽에 놓아 주세요")
    b = blocks[block]
    expect = b["w"] * b["h"] * 16.0 * 16.0
    area = float(o.region.area_mm2)
    if not 0.6 * expect <= area <= 1.8 * expect:
        raise HTTPException(
            422, f"크기가 {block} 와 안 맞음 ({area:.0f} mm², 기대 약 {expect:.0f}): 블록 하나만 놓았는지 확인"
        )
    crop_bgr = cv2.cvtColor(o.crop, cv2.COLOR_RGB2BGR)  # 앱 판정과 같은 변환 (app.observe)
    directory = live_dir(cfg)
    stamp = datetime.now().strftime("%y%m%d_%H%M%S_%f")
    rel = f"{block}/{block}_{stamp}.jpg"
    with _LOCK:
        (directory / block).mkdir(parents=True, exist_ok=True)
        save_jpg(directory / rel, crop_bgr, 95)
        rows = read_meta(directory)
        rows.append(
            dict(path=rel, block_id=block, area_mm2=f"{area:.1f}", placement=f"live_{stamp}",
                 source=f"LIVE_{device.upper()}", session=stamp)
        )
        _write_meta(directory, rows)
        n = sum(r["block_id"] == block for r in rows)
    ok, buf = cv2.imencode(".jpg", crop_bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return {
        "ok": True,
        "block": block,
        "count": n,
        "area_mm2": round(area, 1),
        "preview": "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode() if ok else None,
        "message": f"{block} {n}장 저장. 블록을 치우고 다른 자리·방향으로 다시 놓아 주세요",
    }


@router.post("/clear")
def clear(block: str, device: str = "phone_live"):
    """그 블록 현장 사진 전부 지우기 (다시 찍을 때)."""
    from assembleguide.app import load_live_blocks

    cfg = _cfg(device)
    if block not in _blocks(cfg):
        raise HTTPException(400, f"모르는 블록: {block}")
    directory = live_dir(cfg)
    with _LOCK:
        rows = read_meta(directory)
        keep = [r for r in rows if r["block_id"] != block]
        _write_meta(directory, keep)
        shutil.rmtree(directory / block, ignore_errors=True)
        live = load_live_blocks(directory)
        dropped = block in live
        if dropped:
            _write_live_blocks(directory, [i for i in live if i != block])
    return {"ok": True, "removed": len(rows) - len(keep), "block_removed": dropped}


@router.post("/block")
def add_block(block: str, device: str = "phone_live"):
    """처음 보는 블록 추가 (재학습 없음). 다음은 /shot 으로 사진 3~5장."""
    from assembleguide.app import load_live_blocks, parse_block_id

    cfg = _cfg(device)
    block = (block or "").strip()
    try:
        info = parse_block_id(block)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    if block in _blocks(cfg):
        raise HTTPException(409, f"이미 있는 블록: {block}")
    directory = live_dir(cfg)
    with _LOCK:
        _write_live_blocks(directory, [*load_live_blocks(directory), block])
    need = int(cfg["device"].get("live_register_min_shots", 3))
    return {
        "ok": True,
        "block": info,
        "message": f"{block} 추가됨 (색 {info['color']}, {info['w']}x{info['h']}칸, {info['shape']}). "
        f"이제 빈 판 → 블록 찍기 {need}~{cfg['recog']['shots']}장",
    }
