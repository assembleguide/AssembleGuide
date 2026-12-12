import asyncio
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import websockets

from scripts import ws_replay


class FakeCapture:
    def __init__(self):
        self.count = 0
        self.released = False

    def isOpened(self):
        return True

    def get(self, prop):
        return 10.0

    def read(self):
        self.count += 1
        if self.count > 3:
            return False, None
        return True, np.zeros((32, 32, 3), dtype=np.uint8)

    def release(self):
        self.released = True


@pytest.mark.parametrize(
    "mode, expected",
    [
        ("normal", None),
        ("error", RuntimeError),
        ("no_ready", TimeoutError),
        ("no_done", TimeoutError),
        ("disconnect", RuntimeError),
    ],
)
def test_replay_protocol(tmp_path, monkeypatch, mode, expected):
    capture = FakeCapture()

    monkeypatch.setattr(ws_replay, "ROOT", tmp_path)
    monkeypatch.setattr(
        cv2, "VideoCapture", lambda _: capture
    )

    async def handler(ws):
        await ws.send(json.dumps({
            "type": "session", "session": "synthetic"
        }))

        if mode == "error":
            await ws.send(json.dumps({
                "type": "error", "message": "mock failure"
            }))
            return

        if mode == "no_ready":
            await ws.wait_closed()
            return

        await ws.send(json.dumps({"type": "ready"}))

        index = 0

        async for raw in ws:
            if isinstance(raw, bytes):
                await ws.send(json.dumps({
                    "type": "frame", "index": index
                }))
                index += 1
            else:
                assert json.loads(raw)["type"] == "end"

                if mode == "no_done":
                    await ws.wait_closed()
                    return

                if mode == "disconnect":
                    return

                await ws.send(json.dumps({"type": "done"}))
                return

    async def exercise():
        async with websockets.serve(
            handler, "127.0.0.1", 0
        ) as server:
            port = server.sockets[0].getsockname()[1]

            args = SimpleNamespace(
                video=tmp_path / "D01_test.mp4",
                design="D01",
                device="phone",
                url=f"ws://127.0.0.1:{port}/ws/frames",
                fps=10.0,
                speed=100.0,
                jpeg_quality=80,
                ready_timeout=1.0,
                done_timeout=1.0,
                send_timeout=2.0,
            )

            if expected is None:
                await ws_replay.run(args)
            else:
                with pytest.raises(expected):
                    await ws_replay.run(args)

    asyncio.run(asyncio.wait_for(exercise(), timeout=15))

    assert capture.released

    logs = list(tmp_path.rglob("*_client.jsonl"))
    assert len(logs) == 1

    messages = [
        json.loads(line)
        for line in logs[0].read_text(
            encoding="utf-8"
        ).splitlines()
    ]

    assert messages[0]["type"] == "session"

    if mode == "normal":
        assert messages[-1]["type"] == "done"
        assert capture.count == 4
