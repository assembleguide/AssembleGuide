from threading import Condition
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from app_realtime_live import live_commit_clear
from assembleguide.common.video_source import Frame


def make_case(changed=False, stale=False, error=None):
    old = np.zeros((100, 100, 3), dtype=np.uint8)
    new = old.copy()

    if changed:
        new[10:90, 10:90] = 255

    t = 0.1
    if stale:
        t = 0.0

    ref = SimpleNamespace(
        top=Frame(0, 0.0, old),
        side=Frame(0, 0.0, old.copy()),
    )

    source = SimpleNamespace(
        cv=Condition(),
        error=error,
        origin=0.0,
        skew=0.04,
        age=0.25,
        buffers=[
            [Frame(1, t, new)],
            [Frame(1, t, new.copy())],
        ],
    )

    return source, ref


def check(**kwargs):
    source, ref = make_case(**kwargs)

    with patch("app_realtime_live.time.monotonic", return_value=0.2):
        return live_commit_clear(
            source,
            ref,
            (0, 0, 100, 100),
            (0, 0, 100, 100),
        )


def test_clear():
    assert check()


def test_changed():
    assert not check(changed=True)


def test_stale():
    assert not check(stale=True)


def test_disconnect():
    assert not check(error="disconnected")
