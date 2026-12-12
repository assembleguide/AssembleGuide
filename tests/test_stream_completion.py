import json
import sys
import types

import pytest

from server.stream import QueueSource, run_session


@pytest.mark.parametrize(
    "mode, expected",
    [
        ("normal", "done"),
        ("missing_summary", "error"),
        ("invalid_json", "error"),
        ("invalid_type", "error"),
        ("missing_error", "error"),
        ("runtime_error", "error"),
        ("unexpected_stop", "error"),
        ("restart", "error"),
        ("exception", "error"),
        ("system_exit", "error"),
    ],
)
def test_stream_completion(tmp_path, monkeypatch, mode, expected):
    def fake_main(argv, frames, on_event):
        path = tmp_path / "realtime_summary.json"

        if mode == "exception":
            raise RuntimeError("Synthetic failure")

        if mode == "system_exit":
            raise SystemExit(2)

        if mode == "restart":
            return True

        if mode == "missing_summary":
            return False

        if mode == "invalid_json":
            path.write_text("{", encoding="utf-8")
            return False

        summary = {
            "error": None,
            "stop_reason": "eof",
        }

        if mode == "missing_error":
            del summary["error"]
        elif mode == "runtime_error":
            summary["error"] = "Inference failed"
        elif mode == "unexpected_stop":
            summary["stop_reason"] = "abort"
        elif mode == "invalid_type":
            summary = []

        path.write_text(
            json.dumps(summary),
            encoding="utf-8",
        )
        return False

    fake_app = types.ModuleType("assembleguide.app")
    fake_app.main = fake_main

    monkeypatch.setitem(
        sys.modules, "assembleguide.app", fake_app
    )

    messages = []

    run_session(
        ["--output", str(tmp_path)],
        QueueSource((30, 20)),
        messages.append,
    )

    assert len(messages) == 1
    assert messages[0]["type"] == expected

    if expected == "done":
        assert messages[0]["output"] == str(tmp_path)
        assert messages[0]["dropped"] == 0
    else:
        assert messages[0]["message"]
