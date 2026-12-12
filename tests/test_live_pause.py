from assembleguide.app import PreviewControls


def test_recorded_pause_resume():
    controls = PreviewControls()

    controls.action("pause")
    assert controls.paused
    assert not controls.stop

    controls.action("pause")
    assert not controls.paused
    assert not controls.stop


def test_live_pause_safe_stop():
    controls = PreviewControls()
    controls.live_mode = True

    controls.action("pause")

    assert controls.stop
    assert controls.live_pause_requested
    assert not controls.paused


def test_live_regular_stop():
    controls = PreviewControls()
    controls.live_mode = True

    controls.action("stop")

    assert controls.stop
    assert not controls.live_pause_requested
