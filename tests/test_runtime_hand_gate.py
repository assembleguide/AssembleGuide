import numpy as np
import pytest

from assembleguide.hand.gate import HandGate
from assembleguide.hand.runtime_gate import RuntimeHandGate


SETTINGS = {
    "quiet_s": 0.41,
    "quiet_frames": 5,
    "max_gap_s": 0.15,
    "motion_arm_frames": 0,
}


def make_gate(version):
    return RuntimeHandGate(
        version, SETTINGS,
        (0, 0, 100, 100),
        (100, 100),
    )


def test_settle_equivalence():
    gate = make_gate("settle")
    original = HandGate(0.41, 5, 0.15, 0)
    image = np.zeros((100, 100, 3), np.uint8)

    for i in range(90):
        hand = 1 <= i <= 6
        motion = 7 <= i <= 10
        t = i / 30

        actual = gate.update(
            t, hand, motion,
            top_hand=hand,
            top_motion=float(motion),
            image=image,
        )

        expected = original.update(t, hand, motion)
        assert actual == expected


def test_v4_request():
    gate = make_gate("v4")
    blank = np.zeros((100, 100, 3), np.uint8)
    changed = blank.copy()
    changed[20:60, 20:60] = (0, 0, 255)
    gate.reset(blank)
    events = []

    for i in range(70):
        hand = 1 <= i <= 6

        if i >= 7:
            image = changed
        else:
            image = blank

        result = gate.update(
            i / 30, hand, False,
            top_hand=hand,
            top_motion=0.0,
            image=image,
        )

        if result.request:
            events.append(result.reason)

    assert events == ["FAST"]


@pytest.mark.parametrize(
    "union_hand,union_motion",
    [(True, False), (False, True)]
)
def test_v4_union_veto(union_hand, union_motion):
    gate = make_gate("v4")
    blank = np.zeros((100, 100, 3), np.uint8)
    changed = blank.copy()
    changed[20:60, 20:60] = (0, 0, 255)
    gate.reset(blank)

    for i in range(70):
        hand = 1 <= i <= 6

        if i >= 7:
            image = changed
        else:
            image = blank

        result = gate.update(
            i / 30,
            hand or union_hand,
            union_motion,
            top_hand=hand,
            top_motion=0.0,
            image=image,
        )

        assert not result.request


def test_reset_uses_confirmed_reference():
    gate = make_gate("v4")
    image = np.zeros((100, 100, 3), np.uint8)

    gate.reset(image)
    assert not gate.gate.baseline.any()

    image[20:60, 20:60] = (0, 0, 255)
    gate.reset(image)

    assert gate.gate.baseline.any()
    assert gate.gate.last_t is None
    assert gate.gate.pending_fast is None


def test_roi_scaling():
    gate = RuntimeHandGate(
        "v4", SETTINGS,
        (20, 20, 80, 80),
        (100, 100),
    )

    image = np.zeros((200, 200, 3), np.uint8)
    gate.reset(image)

    assert gate.gate.roi == (40, 40, 160, 160)
    assert gate.gate.baseline.shape == (120, 120)


def test_resolution_change_rejected():
    gate = make_gate("v4")
    gate.reset(np.zeros((100, 100, 3), np.uint8))

    with pytest.raises(ValueError):
        gate.update(
            0.0, False, False,
            top_hand=False,
            top_motion=0.0,
            image=np.zeros((200, 200, 3), np.uint8),
        )


def test_invalid_version():
    with pytest.raises(ValueError):
        make_gate("invalid")
