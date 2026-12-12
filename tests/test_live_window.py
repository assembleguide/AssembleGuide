from types import SimpleNamespace
from assembleguide.live_window import LiveStableWindow
from assembleguide.app import StableWindow


def pair(i, t):
    return SimpleNamespace(
        top=SimpleNamespace(index=i),
        time_s=t,
    )


def test_dropped_indices():
    w = LiveStableWindow(0.0, 10)

    for k in range(5):
        result = w.feed(pair(10 + k * 3, k * 0.1), True)

    assert result == "sample_limit"
    assert len(w.samples) == 5


def test_duplicate():
    w = LiveStableWindow(0.0, 10)
    w.feed(pair(10, 0.0), True)
    assert w.feed(pair(10, 0.1), True) == "gap_or_new_request"


def test_gap():
    w = LiveStableWindow(0.0, 10)
    w.feed(pair(10, 0.0), True)
    assert w.feed(pair(15, 0.4), True) == "gap_or_new_request"


def test_hand():
    w = LiveStableWindow(0.0, 10)
    assert w.feed(pair(10, 0.0), False) == "hand_or_motion"


def test_new_request():
    w = LiveStableWindow(0.0, 10)
    w.feed(pair(10, 0.0), True)
    assert w.feed(pair(13, 0.1), True, True) == "gap_or_new_request"


def test_backward_time():
    w = LiveStableWindow(1.0, 10)
    w.feed(pair(10, 1.0), True)
    assert w.feed(pair(13, 0.9), True) == "gap_or_new_request"


def test_window_end():
    w = LiveStableWindow(0.0, 10, count=20)

    for k in range(5):
        w.feed(pair(10 + k * 3, k * 0.3), True)

    assert w.feed(pair(25, 1.3), True) == "window_end"


def test_recorded_unchanged():
    w = StableWindow(0.0, 10)
    w.feed(pair(10, 0.0), True)
    assert w.feed(pair(13, 0.1), True) == "gap_or_new_request"
