import numpy as np
import pytest

from scripts.railway_start import (
    check_assets,
    validate_registry,
)


@pytest.mark.parametrize(
    "mode",
    [
        "normal",
        "missing_tag",
        "empty_tag",
        "empty_registry",
        "missing_hue",
        "missing_area",
        "empty_values",
        "nan_values",
        "invalid_dtype",
        "corrupt_file",
    ],
)
def test_registry_preflight(tmp_path, mode):
    path = tmp_path / "registry.npz"

    data = {
        "_tag": np.array("synthetic"),
        "R2x4/hue": np.ones((2, 18)),
        "R2x4/log_area": np.ones(2),
        "R2x4/emb": np.ones((2, 384)),
    }

    if mode == "missing_tag":
        del data["_tag"]
    elif mode == "empty_tag":
        data["_tag"] = np.array("")
    elif mode == "empty_registry":
        data = {"_tag": np.array("synthetic")}
    elif mode == "missing_hue":
        del data["R2x4/hue"]
    elif mode == "missing_area":
        del data["R2x4/log_area"]
    elif mode == "empty_values":
        data["R2x4/emb"] = np.array([])
    elif mode == "nan_values":
        data["R2x4/emb"][0, 0] = np.nan
    elif mode == "invalid_dtype":
        data["R2x4/hue"] = np.array(["invalid"])

    if mode == "corrupt_file":
        path.write_bytes(b"invalid registry")
    else:
        np.savez(path, **data)

    if mode == "normal":
        assert validate_registry(path) == ["R2x4"]
        assert check_assets({"registry": path}) == []
    else:
        with pytest.raises(Exception):
            validate_registry(path)

        assert check_assets({"registry": path}) == ["registry"]
