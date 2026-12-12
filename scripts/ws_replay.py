"""트랙 2 서버 시험: 폰 대신 영상 파일(D2 상단 = 폰으로 위에서 찍은 조립)을 WebSocket 으로 보낸다.

폰 화면 없이 서버(/ws/frames)가 판정까지 도는지, 지연이 얼마인지 본다.
영상 시각대로(실시간 속도) 초당 --fps 장만 골라 JPEG 로 보낸다 → 폰 스트림과 같은 조건.

    # 1) 서버 켜기 (레포 루트)
    python -m uvicorn server.main:app --host 127.0.0.1 --port 8000
    # 2) 보내기
    python scripts/ws_replay.py --video C:/AssembleGuide_data/raw/d2_top/D01_P1_01_TOP.mp4

출력: runs/stream/{서버 세션}_client.jsonl (받은 메시지 전부, 받은 시각 포함) + 끝에 판정 요약 출력.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import time
from pathlib import Path

import cv2
import websockets

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--video", type=Path, required=True, help="{세션}_TOP.mp4")
    p.add_argument("--url", default="ws://127.0.0.1:8000/ws/frames")
    p.add_argument("--design", default=None, help="기본: 영상 이름 앞부분 (D01_P1_01 → D01)")
    p.add_argument("--device", default="phone")
    p.add_argument("--fps", type=float, default=10.0, help="보낼 초당 장수 (폰 스트림 흉내)")
    p.add_argument("--jpeg-quality", type=int, default=80)
    p.add_argument("--speed", type=float, default=1.0, help="재생 속도 (1 = 실시간)")
    p.add_argument("--ready-timeout", type=float, default=180.0)
    p.add_argument("--done-timeout", type=float, default=60.0)
    p.add_argument("--send-timeout", type=float, default=15.0)
    args = p.parse_args()

    for name in (
        "fps", "speed", "ready_timeout",
        "done_timeout", "send_timeout",
    ):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            p.error(f"{name} must be finite and positive")

    if not 1 <= args.jpeg_quality <= 100:
        p.error("jpeg-quality must be between 1 and 100")

    if not args.video.is_file():
        p.error("Video file does not exist")

    return args


async def run(args) -> None:
    design = args.design or args.video.name.split("_")[0]
    url = f"{args.url}?design={design}&device={args.device}"
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Cannot open video")

    src_fps = cap.get(cv2.CAP_PROP_FPS)

    if not math.isfinite(src_fps) or src_fps <= 0:
        src_fps = 30.0
    step = max(1, round(src_fps / args.fps))
    received, sent_at = [], {}
    task = None
    try:
        async with websockets.connect(url, max_size=2**24) as ws:

            async def reader():
                async for raw in ws:
                    msg = json.loads(raw)
                    msg["_recv_s"] = time.perf_counter()
                    received.append(msg)
                    if msg["type"] == "verdict":
                        print(
                            f"  판정 step {msg['step_before']}: {msg['verdict']} ({msg['action']})",
                            flush=True,
                        )
                    elif msg["type"] in ("error", "warn", "session", "ready", "done"):
                        print(" ", msg["type"], {k: v for k, v in msg.items() if k != "_recv_s"})
                    if msg["type"] in ("done", "error"):
                        return

            async def watch_ready():
                while not task.done() and not any(m["type"] == "ready" for m in received):
                    await asyncio.sleep(0.05)

            task = asyncio.create_task(reader())
            await asyncio.wait_for(
                watch_ready(), timeout=args.ready_timeout
            )
            if task.done():
                await task
                raise RuntimeError("Server ended before ready")

            if not any(m["type"] == "ready" for m in received):
                raise RuntimeError("Server did not become ready")

            # Ready confirmed.  # 서버가 모델을 다 불러온 뒤 보내기 시작 (폰 화면도 같은 규칙)
            t0, i, n_sent = time.perf_counter(), 0, 0
            while not task.done():
                ok, frame = cap.read()
                if not ok:
                    break
                if i % step == 0:
                    due = t0 + (i / src_fps) / args.speed
                    await asyncio.sleep(max(0.0, due - time.perf_counter()))
                    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality])
                    if not ok:
                        raise RuntimeError("JPEG encoding failed")

                    if task.done():
                        break

                    sent_at[n_sent] = time.perf_counter()
                    try:
                        await asyncio.wait_for(
                            ws.send(buf.tobytes()),
                            timeout=args.send_timeout,
                        )
                    except websockets.ConnectionClosed:
                        break
                    n_sent += 1
                i += 1
            cap.release()
            if not task.done():
                try:
                    await asyncio.wait_for(
                        ws.send(json.dumps({"type": "end"})),
                        timeout=args.send_timeout,
                    )
                except websockets.ConnectionClosed:
                    pass
            await asyncio.wait_for(
                task, timeout=args.done_timeout
            )

    finally:
        cap.release()
        if task is not None:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

        session = next(
            (str(m.get("session", "unknown"))
             for m in received if m.get("type") == "session"),
            "unknown",
        )
        if not session or not all(
            c.isalnum() or c in "_-" for c in session
        ):
            session = "unknown"

        session = f"{session}_{time.time_ns()}"
        out = ROOT / "runs/stream" / f"{session}_client.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)

        with out.open("w", encoding="utf-8") as f:
            for m in received:
                f.write(json.dumps(m, ensure_ascii=False) + "\n")

    frames = [m for m in received if m["type"] == "frame"]
    # 지연: 서버 프레임 번호(index) = 보낸 순서 중 처리된 것. 보낸 시각 → 결과 받은 시각
    lat = sorted(m["_recv_s"] - sent_at[m["index"]] for m in frames if m["index"] in sent_at)
    verdicts = [m for m in received if m["type"] == "verdict"]
    print(
        f"\n보냄 {n_sent}장 (원본 {src_fps:.0f}fps 중 {step}장마다 1장), 처리 결과 {len(frames)}장"
    )
    if lat:
        print(
            f"프레임 왕복 지연 중앙 {lat[len(lat) // 2] * 1000:.0f} ms, 90% {lat[int(len(lat) * 0.9)] * 1000:.0f} ms"
        )
    print("판정:", [(v["step_before"], v["verdict"]) for v in verdicts])
    print(f"[saved] {out}")

    if any(m["type"] == "error" for m in received):
        raise RuntimeError("Server reported an error")

    if not any(m["type"] == "done" for m in received):
        raise RuntimeError("Server disconnected without done")

    if n_sent == 0 or not frames:
        raise RuntimeError("No frames successfully processed")


def main() -> None:
    asyncio.run(run(parse_args()))


if __name__ == "__main__":
    main()
