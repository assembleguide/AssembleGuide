import numpy as np
import pytest

from assembleguide.hand.gate_v4 import (
    V4HandGate,
    v4_self_test,
)


def test_original_team_self_test():
    v4_self_test()


def test_no_request_on_empty_board():
    gate = V4HandGate((0, 0, 100, 100))
    image = np.zeros((100, 100, 3), np.uint8)

    for i in range(90):
        result = gate.update(
            i / 30, False, False, image, True
        )
        assert not result.request


def test_duplicate_timestamp_rejected():
    gate = V4HandGate((0, 0, 100, 100))
    image = np.zeros((100, 100, 3), np.uint8)

    gate.update(0.0, False, False, image, True)

    with pytest.raises(ValueError):
        gate.update(0.0, False, False, image, True)


def test_gap_clears_pending_activity():
    gate = V4HandGate((0, 0, 100, 100))
    image = np.zeros((100, 100, 3), np.uint8)

    gate.update(0.0, False, False, image, True)
    gate.update(0.03, True, False, image, False)

    result = gate.update(
        1.0, False, False, image, True
    )

    assert not result.request
    assert gate.pending_fast is None
    assert not gate.armed


def test_union_safety_veto():
    gate = V4HandGate((0, 0, 100, 100))
    blank = np.zeros((100, 100, 3), np.uint8)
    changed = blank.copy()
    changed[20:60, 20:60] = (0, 0, 255)

    reasons = []

    for i in range(90):
        raw = 1 <= i <= 6

        if i >= 7:
            image = changed
        else:
            image = blank

        result = gate.update(
            i / 30, raw, False, image, False
        )

        reasons.append(result.reason)
        assert not result.request

    assert any(
        reason.startswith("SAFETY_VETO_")
        for reason in reasons
    )


def test_independent_reference_storage():
    gate = V4HandGate((0, 0, 100, 100))
    image = np.zeros((100, 100, 3), np.uint8)

    gate.update(0.0, False, False, image, True)
    before = gate.baseline.copy()

    image[:] = (0, 0, 255)

    assert np.array_equal(gate.baseline, before)
