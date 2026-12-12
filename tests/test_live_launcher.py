from unittest.mock import patch

import pytest

from app_live_integrated import main


def test_same_camera_rejected():
    with pytest.raises(SystemExit) as exc:
        main([
            "--top-index", "0",
            "--side-index", "0",
            "--calibration", "unused.yaml",
            "--model", "unused.task",
        ])

    assert exc.value.code == 2


def test_unmeasured_calibration_rejected():
    with patch(
        "app_live_integrated.validate_calibration",
        side_effect=ValueError("unmeasured"),
    ):
        with pytest.raises(SystemExit) as exc:
            main([
                "--top-index", "0",
                "--side-index", "1",
                "--calibration", "unused.yaml",
                "--model", "unused.task",
            ])

    assert exc.value.code == 2


def test_launcher_connection(tmp_path):
    model = tmp_path / "hand.task"
    model.touch()

    cal = {
        "top": {
            "rotation_deg": 0,
            "resolution_wh": [1280, 720],
        },
        "side": {
            "rotation_deg": 0,
            "resolution_wh": [1280, 720],
        },
    }

    with (
        patch(
            "app_live_integrated.validate_calibration",
            return_value=cal,
        ),
        patch("app_live_integrated.LatestCameraSource") as camera,
        patch("app_live_integrated.run_app") as app,
    ):
        args = [
            "--top-index", "0",
            "--side-index", "1",
            "--calibration", "unused.yaml",
            "--model", str(model),
        ]

        main(args + ["--check-only"])
        app.assert_not_called()

        main(args)
        app.assert_called_once()

        assert app.call_args.kwargs["live_mode"] is True
        assert app.call_args.kwargs["frames"] is camera.return_value
        assert "webcam" in app.call_args.args[0]

        forwarded = app.call_args.args[0]
        index = forwarded.index("--hand-version")
        assert forwarded[index + 1] == "settle"

        app.reset_mock()
        main(args + ["--hand-version", "v4"])
        app.assert_called_once()

        forwarded = app.call_args.args[0]
        index = forwarded.index("--hand-version")
        assert forwarded[index + 1] == "v4"


@pytest.fixture
def launcher_inputs(tmp_path):
    model = tmp_path / "hand.task"
    model.touch()

    args = [
        "--top-index", "0",
        "--side-index", "1",
        "--calibration", "unused.yaml",
        "--model", str(model),
    ]

    cal = {
        "top": {
            "rotation_deg": 0,
            "resolution_wh": [1280, 720],
        },
        "side": {
            "rotation_deg": 0,
            "resolution_wh": [1280, 720],
        },
    }

    return args, cal


def test_check_only_does_not_create_camera(launcher_inputs):
    args, cal = launcher_inputs

    with (
        patch(
            "app_live_integrated.validate_calibration",
            return_value=cal,
        ),
        patch("app_live_integrated.LatestCameraSource") as camera,
        patch("app_live_integrated.run_app") as app,
    ):
        main(args + ["--check-only"])

        camera.assert_not_called()
        app.assert_not_called()


def test_cancel_before_camera_creation(launcher_inputs):
    args, cal = launcher_inputs

    with (
        patch(
            "app_live_integrated.validate_calibration",
            return_value=cal,
        ),
        patch(
            "app_live_integrated.selected_d1_args",
            side_effect=ValueError("Selection cancelled"),
        ),
        patch("app_live_integrated.LatestCameraSource") as camera,
        patch("app_live_integrated.run_app") as app,
    ):
        with pytest.raises(SystemExit) as exc:
            main(args + ["--choose-data-dir"])

        assert exc.value.code == 2
        camera.assert_not_called()
        app.assert_not_called()


@pytest.mark.parametrize("choose", [False, True])
def test_d1_forwarding(
    launcher_inputs, tmp_path, choose
):
    args, cal = launcher_inputs

    dataset = tmp_path / "selected"
    dataset.mkdir()

    (dataset / "meta.csv").write_text(
        "path,block_id,placement,area_mm2\n"
        "crop.jpg,R2x2,p01,100\n",
        encoding="utf-8",
    )

    if choose:
        options = ["--choose-data-dir"]
    else:
        options = ["--data-dir", str(dataset)]

    with (
        patch(
            "app_live_integrated.validate_calibration",
            return_value=cal,
        ),
        patch(
            "assembleguide.recog.d1_paths.choose_d1_dir",
            return_value=dataset,
        ) as dialog,
        patch("app_live_integrated.LatestCameraSource"),
        patch("app_live_integrated.run_app") as app,
    ):
        main(args + options)

        forwarded = app.call_args.args[0]
        index = forwarded.index("--data-dir")

        assert forwarded[index + 1] == str(dataset)

        if choose:
            dialog.assert_called_once()
        else:
            dialog.assert_not_called()
