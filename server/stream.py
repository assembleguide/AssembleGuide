"""트랙 2 실시간 판정: 폰 브라우저가 WebSocket 으로 보낸 프레임을 앱 판정 코드로 돌려 결과 JSON 을 돌려준다.

    폰 ── JPEG (binary) ──▶ /ws/frames?design=D01&device=phone ──▶ 앱 판정 루프 (작업 스레드 1개)
    폰 ◀── JSON (text) ── 프레임 결과 {"type": "frame", ...} / 판정 {"type": "verdict", ...}

판정 코드는 트랙 1 앱(assembleguide.app.main)을 그대로 쓴다: 영상 파일 대신 QueueSource 를 frames 로 꽂는다.
서버가 느리면 밀린 프레임은 버리고 최신 프레임만 처리한다 (폰은 답을 기다리지 않고 계속 보내도 됨).
메시지 형식 전체: docs/api.md (바꾸면 같이 고친다).

보내는 쪽 규칙 (폰 화면 담당):
- 연결하면 {"type": "session"} → 모델을 불러온 뒤 {"type": "ready"}. **ready 를 받은 뒤부터** 프레임을 보낸다
  (그 전 프레임은 버려짐). ready 직후 첫 프레임은 판 위가 비어 있고 손이 없어야 한다 (빈 판 기준 영상).
- 마커 4개가 보이게, 판에 거의 수직으로. 해상도는 보정 파일과 같은 가로세로 비율 (다르면 error).
- 프레임 결과의 "confirmable": true 면 '맞음' 버튼을 보여준다. 누르면 텍스트 {"type": "confirm"} →
  보류 중인 단계를 정답으로 넘기고 verdict(action="operator_confirm") 이 온다. 블록 종류만 헷갈린 보류에서만 열림
  (위치·회전·층은 맞음). 시스템 판정이 아니라 작업자 개입으로 기록된다 (실험 4 '도움 요청 수'로 셈).
- 프레임 결과의 "skippable": true 면 '넘어가기' 버튼을 보여준다. 누르면 텍스트 {"type": "skip"} →
  보류 중인 단계를 정답 처리 없이 넘기고 verdict(action="operator_skip") 이 온다 (오류 확인 후 계속 조립).
- 텍스트 {"type": "end"} 를 보내면 마무리하고 {"type": "done", "output": 결과 폴더} 를 받는다.

시험: scripts/ws_replay.py (D2 상단 영상을 폰처럼 초당 N장 보내 결과 저장).
"""

from __future__ import annotations

import asyncio
import json
import queue
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from assembleguide.common.video_source import Frame, FramePair, PairStats

ROOT = Path(__file__).resolve().parents[1]
router = APIRouter()
_END = object()
_SESSION_LOCK = threading.Lock()


class QueueSource:
    """밖에서 넣어주는 프레임 줄 (상단만). 앱 main(frames=...) 에 꽂는다. 가득 차면 오래된 프레임을 버림."""

    def __init__(self, size_wh: tuple[int, int], maxsize: int = 2, on_ready=None):
        self.size_wh = tuple(size_wh)
        self.on_ready = on_ready  # 앱이 프레임을 받기 시작할 때 한 번 (모델 다 불러온 뒤)
        self.q: queue.Queue = queue.Queue(maxsize)
        self.stats = PairStats()
        self.dropped = 0
        self.t0 = None
        self.received = 0
        self._ended = False
        self._input_lock = threading.Lock()
        self._confirm = threading.Event()
        self._skip = threading.Event()

    def confirm(self) -> None:
        """작업자 '맞음' 버튼 (앱 루프가 다음 프레임에서 take_confirm 으로 가져감)."""
        self._confirm.set()

    def take_confirm(self) -> bool:
        """눌린 적 있으면 True 를 한 번 돌려주고 지움."""
        hit = self._confirm.is_set()
        self._confirm.clear()
        return hit

    def skip(self) -> None:
        """작업자 '넘어가기' 버튼 (앱 루프가 다음 프레임에서 take_skip 으로 가져감)."""
        self._skip.set()

    def take_skip(self) -> bool:
        """눌린 적 있으면 True 를 한 번 돌려주고 지움."""
        hit = self._skip.is_set()
        self._skip.clear()
        return hit

    def push(self, image: np.ndarray, t: float | None = None) -> None:
        with self._input_lock:
            if self._ended:
                return

            h, w = image.shape[:2]
            tw, th = self.size_wh

            if (w, h) != (tw, th):
                if abs(w / h - tw / th) > 0.02:
                    raise ValueError(
                        f"Invalid aspect ratio: {w}x{h}; expected {tw}x{th}"
                    )

                image = cv2.resize(
                    image, (tw, th),
                    interpolation=cv2.INTER_LINEAR,
                )

            if t is None:
                t = time.monotonic()

            item = (image, t, self.received)
            self.received += 1

            while True:
                try:
                    self.q.put_nowait(item)
                    return
                except queue.Full:
                    try:
                        self.q.get_nowait()
                        self.dropped += 1
                        self.stats.top_unpaired += 1
                    except queue.Empty:
                        pass

    def end(self) -> None:
        with self._input_lock:
            if self._ended:
                return

            self._ended = True

            while True:
                try:
                    self.q.put_nowait(_END)
                    return
                except queue.Full:
                    try:
                        self.q.get_nowait()
                        self.dropped += 1
                        self.stats.top_unpaired += 1
                    except queue.Empty:
                        pass

    def __iter__(self):
        while (
            not self.q.empty()
        ):  # 준비 전에 온 프레임은 버림 (기준 영상이 오래된 장면이 되지 않게)
            item = self.q.get_nowait()
            if item is _END:
                return
            self.dropped += 1
            self.stats.top_unpaired += 1
        if self.on_ready is not None:
            self.on_ready()
        while True:
            item = self.q.get()
            if item is _END:
                return
            image, t, seq = item
            # 시각 0 = 앱이 처음 받은 프레임 (모델을 불러오는 동안 쌓였다 버려진 프레임은 안 셈).
            # 앱은 첫 프레임을 빈 판 기준 영상으로 쓰고 2초 안이어야 한다
            if self.t0 is None:
                self.t0 = t
            t -= self.t0
            self.stats.top_read += 1
            self.stats.paired += 1
            yield FramePair(Frame(seq, t, image), None, 0.0)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None


def session_argv(design: str, device: str, out: Path, top_name: str) -> list[str]:
    """앱 명령줄: 상단만, 영상 파일 대신 프레임 줄 (top 이름은 세션 ID 용)."""
    return [
        "--device",
        device,
        "--design",
        design,
        "--top",
        top_name,
        "--plate-surface-z-mm",
        "0",
        "--confirm-empty-start",
        "--output",
        str(out),
    ]


def run_session(argv: list[str], source: QueueSource, emit) -> None:
    """작업 스레드: 앱 판정 루프를 돌리고 결과를 emit(dict) 로 넘김. 끝나면 done / error."""
    from assembleguide.app import main as app_main  # noqa: PLC0415 (무거움: 연결될 때만)

    try:
        restart = app_main(argv, frames=source, on_event=emit)

        if restart:
            raise RuntimeError("Unexpected restart in stream session")

        out = Path(argv[argv.index("--output") + 1])
        summary_path = out / "realtime_summary.json"

        if not summary_path.is_file():
            raise RuntimeError("Runtime summary missing")

        summary = json.loads(
            summary_path.read_text(encoding="utf-8-sig")
        )

        if not isinstance(summary, dict):
            raise RuntimeError("Invalid runtime summary")

        if "error" not in summary:
            raise RuntimeError("Runtime error status missing")

        if summary["error"] is not None:
            raise RuntimeError(str(summary["error"]))

        if summary.get("stop_reason") != "eof":
            raise RuntimeError(
                f"Unexpected stop: {summary.get('stop_reason')}"
            )

        emit({
            "type": "done",
            "output": str(out),
            "dropped": source.dropped,
        })
    except SystemExit as exc:  # argparse p.error
        emit({"type": "error", "message": f"설정 오류 (exit {exc.code})"})
    except Exception as exc:  # noqa: BLE001 (폰에 이유를 보여줌)
        emit({"type": "error", "message": f"{type(exc).__name__}: {exc}"})


@router.websocket("/ws/frames")
async def ws_frames(ws: WebSocket, design: str = "D01", device: str = "phone"):
    """폰 프레임 스트림 → 판정 결과 스트림. 쿼리: design(설계 ID), device(장치 설정 이름)."""
    from assembleguide.common.config import load_config  # noqa: PLC0415

    await ws.accept()
    try:
        cfg = load_config(ROOT / "configs/default.yaml", device)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        await ws.send_json({"type": "error", "message": str(exc)})
        await ws.close()
        return
    if not cfg["device"].get("top_only"):
        await ws.send_json({"type": "error", "message": f"{device}: 상단만 쓰는 장치가 아님"})
        await ws.close()
        return
    cal = _read_yaml(ROOT / cfg["device"]["calibration"])
    loop = asyncio.get_running_loop()
    outbox: asyncio.Queue = asyncio.Queue()

    def emit(msg: dict) -> None:
        loop.call_soon_threadsafe(outbox.put_nowait, msg)

    source = QueueSource(
        tuple(cal["top"]["resolution_wh"]), on_ready=lambda: emit({"type": "ready"})
    )
    stamp = datetime.now().strftime("%y%m%d_%H%M%S_%f")
    session = f"{design}_WS_{stamp}"
    out = ROOT / "runs/stream" / session
    argv = session_argv(design, device, out, f"{session}_TOP.mp4")
    if not _SESSION_LOCK.acquire(blocking=False):
        await ws.send_json({
            "type": "error",
            "message": "Server busy: another session is active",
        })
        await ws.close()
        return

    def guarded_worker():
        try:
            run_session(argv, source, emit)
        finally:
            _SESSION_LOCK.release()

    worker = threading.Thread(
        target=guarded_worker,
        daemon=True,
    )

    try:
        worker.start()
    except Exception:
        _SESSION_LOCK.release()
        raise
    try:
        await ws.send_json({
            "type": "session",
            "session": session,
            "design": design,
            "device": device,
        })
    except BaseException:
        source.end()
        raise

    async def sender():
        while True:
            msg = await outbox.get()
            await ws.send_text(json.dumps(msg, ensure_ascii=False, default=str))
            if msg["type"] in ("done", "error"):
                return

    send_task = asyncio.create_task(sender())
    try:
        while not send_task.done():
            recv = asyncio.create_task(ws.receive())
            done, _ = await asyncio.wait({recv, send_task}, return_when=asyncio.FIRST_COMPLETED)
            if recv not in done:
                recv.cancel()
                await asyncio.gather(
                    recv, return_exceptions=True
                )
                break
            msg = recv.result()
            if msg["type"] == "websocket.disconnect":
                return
            if msg.get("bytes") is not None:
                try:
                    image = cv2.imdecode(
                        np.frombuffer(msg["bytes"], np.uint8),
                        cv2.IMREAD_COLOR,
                    )
                except cv2.error:
                    image = None
                if image is None:
                    await outbox.put({"type": "warn", "message": "JPEG 해독 실패"})
                    continue
                try:
                    source.push(image)
                except ValueError as exc:
                    await outbox.put({"type": "error", "message": str(exc)})
            elif msg.get("text"):
                try:
                    payload = json.loads(msg["text"])

                    if not isinstance(payload, dict):
                        raise ValueError("Expected JSON object")

                    kind = payload.get("type")

                except (ValueError, TypeError):
                    await outbox.put({
                        "type": "warn",
                        "message": "Invalid JSON control message",
                    })
                    continue

                if kind not in ("end", "confirm", "skip"):
                    await outbox.put({
                        "type": "warn",
                        "message": "Unknown control message",
                    })
                    continue
                if kind == "end":
                    source.end()
                elif kind == "confirm":
                    source.confirm()
                elif kind == "skip":
                    source.skip()
        await send_task
    except WebSocketDisconnect:
        pass
    finally:
        source.end()
        if not send_task.done():
            send_task.cancel()

        await asyncio.gather(
            send_task, return_exceptions=True
        )

        try:
            await ws.close()
        except RuntimeError:
            pass


def _read_yaml(path: Path) -> dict:
    import yaml  # noqa: PLC0415

    return yaml.safe_load(Path(path).read_text(encoding="utf-8-sig"))
