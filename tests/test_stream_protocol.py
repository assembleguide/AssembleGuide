import threading

import cv2
import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from server import stream


def make_client(monkeypatch, worker):
    monkeypatch.setattr(stream, "run_session", worker)
    app = FastAPI()
    app.include_router(stream.router)
    return TestClient(app)


def jpeg(width=108, height=192):
    image = np.zeros((height, width, 3), dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok
    return encoded.tobytes()


def test_normal_stream_protocol(monkeypatch):
    finished = threading.Event()

    def worker(argv, source, emit):
        try:
            for pair in source:
                emit({
                    "type": "frame",
                    "index": pair.top.index,
                    "shape": list(pair.top.image.shape),
                })
                emit({
                    "type": "verdict",
                    "step_before": 1,
                    "verdict": "CORRECT",
                    "action": "mock",
                })
            emit({
                "type": "done",
                "dropped": source.dropped,
            })
        finally:
            finished.set()

    with make_client(monkeypatch, worker) as client:
        with client.websocket_connect(
            "/ws/frames?design=D01&device=phone"
        ) as ws:
            assert ws.receive_json()["type"] == "session"
            assert ws.receive_json()["type"] == "ready"

            ws.send_bytes(jpeg())

            frame = ws.receive_json()
            assert frame["type"] == "frame"
            assert frame["index"] == 0
            assert frame["shape"] == [1920, 1080, 3]

            verdict = ws.receive_json()
            assert verdict["type"] == "verdict"
            assert verdict["verdict"] == "CORRECT"

            ws.send_json({"type": "end"})
            assert ws.receive_json()["type"] == "done"

    assert finished.wait(2)


def test_invalid_jpeg_warning(monkeypatch):
    def worker(argv, source, emit):
        for _ in source:
            pass
        emit({"type": "done"})

    with make_client(monkeypatch, worker) as client:
        with client.websocket_connect("/ws/frames") as ws:
            assert ws.receive_json()["type"] == "session"
            assert ws.receive_json()["type"] == "ready"

            ws.send_bytes(b"not-a-jpeg")
            assert ws.receive_json()["type"] == "warn"

            ws.send_json({"type": "end"})
            assert ws.receive_json()["type"] == "done"


def test_wrong_aspect_ratio(monkeypatch):
    finished = threading.Event()

    def worker(argv, source, emit):
        try:
            for _ in source:
                pass
        finally:
            finished.set()

    with make_client(monkeypatch, worker) as client:
        with client.websocket_connect("/ws/frames") as ws:
            assert ws.receive_json()["type"] == "session"
            assert ws.receive_json()["type"] == "ready"

            ws.send_bytes(jpeg(100, 100))
            assert ws.receive_json()["type"] == "error"

    assert finished.wait(2)


def test_worker_error(monkeypatch):
    def worker(argv, source, emit):
        emit({
            "type": "error",
            "message": "synthetic model failure",
        })

    with make_client(monkeypatch, worker) as client:
        with client.websocket_connect("/ws/frames") as ws:
            assert ws.receive_json()["type"] == "session"
            result = ws.receive_json()
            assert result["type"] == "error"
            assert result["message"] == "synthetic model failure"


def test_webcam_device_rejected(monkeypatch):
    def worker(argv, source, emit):
        raise AssertionError("Worker must not start")

    with make_client(monkeypatch, worker) as client:
        with client.websocket_connect(
            "/ws/frames?device=webcam"
        ) as ws:
            assert ws.receive_json()["type"] == "error"


def test_operator_flags():
    source = stream.QueueSource((1080, 1920))

    assert not source.take_confirm()
    assert not source.take_skip()

    source.confirm()
    source.skip()

    assert source.take_confirm()
    assert source.take_skip()

    assert not source.take_confirm()
    assert not source.take_skip()


def test_invalid_controls_recovery(monkeypatch):
    finished = threading.Event()

    def worker(argv, source, emit):
        try:
            for pair in source:
                emit({
                    "type": "frame",
                    "index": pair.top.index,
                })
            emit({"type": "done"})
        finally:
            finished.set()

    with make_client(monkeypatch, worker) as client:
        with client.websocket_connect("/ws/frames") as ws:
            assert ws.receive_json()["type"] == "session"
            assert ws.receive_json()["type"] == "ready"

            invalid_messages = [
                "{",
                "null",
                "[]",
                "123",
                '"text"',
                "{}",
                '{"type": "unknown"}',
                '{"type": []}',
                '{"type": {}}',
            ]

            for message in invalid_messages:
                ws.send_text(message)
                result = ws.receive_json()
                assert result["type"] == "warn", result

            ws.send_bytes(jpeg())

            result = ws.receive_json()
            assert result["type"] == "frame"
            assert result["index"] == 0

            ws.send_json({"type": "end"})
            assert ws.receive_json()["type"] == "done"

    assert finished.wait(2)


def test_empty_jpeg_recovery(monkeypatch):
    finished = threading.Event()

    def worker(argv, source, emit):
        try:
            for pair in source:
                emit({
                    "type": "frame",
                    "index": pair.top.index,
                })
            emit({"type": "done"})
        finally:
            finished.set()

    with make_client(monkeypatch, worker) as client:
        with client.websocket_connect("/ws/frames") as ws:
            assert ws.receive_json()["type"] == "session"
            assert ws.receive_json()["type"] == "ready"

            ws.send_bytes(b"")
            assert ws.receive_json()["type"] == "warn"

            ws.send_bytes(jpeg())

            result = ws.receive_json()
            assert result["type"] == "frame"
            assert result["index"] == 0

            ws.send_json({"type": "end"})
            assert ws.receive_json()["type"] == "done"

    assert finished.wait(2)


def test_concurrent_session_rejected(monkeypatch):
    finished = threading.Event()

    def worker(argv, source, emit):
        try:
            for _ in source:
                pass
            emit({"type": "done"})
        finally:
            finished.set()

    with make_client(monkeypatch, worker) as client:
        with client.websocket_connect("/ws/frames") as first:
            assert first.receive_json()["type"] == "session"
            assert first.receive_json()["type"] == "ready"

            with client.websocket_connect("/ws/frames") as second:
                result = second.receive_json()
                assert result["type"] == "error"
                assert "busy" in result["message"].lower()

            first.send_json({"type": "end"})
            assert first.receive_json()["type"] == "done"

    assert finished.wait(2)


def test_session_reconnect(monkeypatch):
    from server.stream import _SESSION_LOCK

    def worker(argv, source, emit):
        for _ in source:
            pass
        emit({"type": "done"})

    with make_client(monkeypatch, worker) as client:
        for _ in range(3):
            with client.websocket_connect("/ws/frames") as ws:
                assert ws.receive_json()["type"] == "session"
                assert ws.receive_json()["type"] == "ready"

                ws.send_json({"type": "end"})
                assert ws.receive_json()["type"] == "done"

            acquired = _SESSION_LOCK.acquire(timeout=2)
            assert acquired, "Session lock was not released"
            _SESSION_LOCK.release()


def test_session_reconnect_after_error(monkeypatch):
    from server.stream import _SESSION_LOCK

    def worker(argv, source, emit):
        emit({"type": "error", "message": "Synthetic failure"})

    with make_client(monkeypatch, worker) as client:
        for _ in range(2):
            with client.websocket_connect("/ws/frames") as ws:
                assert ws.receive_json()["type"] == "session"
                assert ws.receive_json()["type"] == "error"

            acquired = _SESSION_LOCK.acquire(timeout=2)
            assert acquired, "Session lock was not released"
            _SESSION_LOCK.release()
