import inspect

import pytest

from assembleguide.app import main


def test_live_mode_default_disabled():
    param = inspect.signature(main).parameters["live_mode"]
    assert param.default is False


def test_live_mode_requires_source():
    with pytest.raises(
        ValueError,
        match="Live mode requires a camera source",
    ):
        main([], live_mode=True)
