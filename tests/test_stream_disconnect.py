import asyncio
import threading
from unittest.mock import patch

from server.stream import ws_frames


class DisconnectedSocket:
    def __init__(self):
        self.messages = []
        self.closed = False

    async def accept(self):
        pass

    async def send_json(self, message):
        self.messages.append(message)

    async def send_text(self, message):
        self.messages.append(message)

    async def receive(self):
        return {"type": "websocket.disconnect"}

    async def close(self):
        self.closed = True


def test_disconnect_releases_waiting_worker():
    finished = threading.Event()

    def fake_worker(argv, source, emit):
        try:
            source.q.get(timeout=3)
        finally:
            finished.set()

    async def check():
        socket = DisconnectedSocket()

        with patch(
            "server.stream.run_session",
            side_effect=fake_worker,
        ):
            await asyncio.wait_for(
                ws_frames(socket, "D01", "phone"),
                timeout=2,
            )

            assert socket.closed
            assert socket.messages[0]["type"] == "session"

            assert await asyncio.to_thread(
                finished.wait, 2
            )

    asyncio.run(check())
