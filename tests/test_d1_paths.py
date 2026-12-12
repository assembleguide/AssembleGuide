import pytest

from assembleguide.recog.d1_paths import (
    find_d1_dir,
    read_d1_meta,
    resolve_d1_image,
)


def make_dataset(path):
    path.mkdir(parents=True, exist_ok=True)
    (path / "meta.csv").write_text(
        "path,block_id,placement,area_mm2\n"
        "crop.jpg,R2x2,p01,100\n",
        encoding="utf-8",
    )
    (path / "crop.jpg").write_bytes(b"test")
    return path


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    monkeypatch.delenv("ASSEMBLEGUIDE_D1", raising=False)
    monkeypatch.delenv(
        "ASSEMBLEGUIDE_D1_FIXED", raising=False
    )


def test_local_priority(tmp_path):
    root = tmp_path / "repo"
    local = make_dataset(root / "data/d1")

    make_dataset(
        tmp_path / "AssembleGuide_final_assets/data/d1"
    )

    assert find_d1_dir(root, "data/d1") == local


def test_sibling_discovery(tmp_path):
    root = tmp_path / "repo"
    target = make_dataset(
        tmp_path / "AssembleGuide_final_assets/data/d1_fixed"
    )

    assert find_d1_dir(root, "data/d1_fixed") == target


def test_no_phone_fallback(tmp_path):
    root = tmp_path / "repo"
    make_dataset(root / "data/d1")

    with pytest.raises(FileNotFoundError):
        find_d1_dir(root, "data/d1_fixed")


def test_explicit_priority(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    target = make_dataset(tmp_path / "selected")

    monkeypatch.setenv(
        "ASSEMBLEGUIDE_D1_FIXED", str(tmp_path / "missing")
    )

    assert find_d1_dir(
        root, "data/d1_fixed", target
    ) == target


def test_device_environment(tmp_path, monkeypatch):
    target = make_dataset(tmp_path / "selected")

    monkeypatch.setenv(
        "ASSEMBLEGUIDE_D1_FIXED", str(target)
    )

    assert find_d1_dir(
        tmp_path / "repo", "data/d1_fixed"
    ) == target


def test_invalid_explicit_does_not_fallback(tmp_path):
    root = tmp_path / "repo"
    make_dataset(root / "data/d1")

    with pytest.raises(FileNotFoundError):
        find_d1_dir(
            root, "data/d1", tmp_path / "missing"
        )


def test_relative_image_paths(tmp_path):
    target = make_dataset(tmp_path / "d1_fixed")
    expected = target / "crop.jpg"

    assert resolve_d1_image(target, "crop.jpg") == expected
    assert resolve_d1_image(
        target, "d1_fixed/crop.jpg"
    ) == expected


@pytest.mark.parametrize(
    "raw", ["../crop.jpg", "C:/crop.jpg", "/crop.jpg"]
)
def test_unsafe_paths(tmp_path, raw):
    target = make_dataset(tmp_path / "d1")

    with pytest.raises(ValueError):
        resolve_d1_image(target, raw)


def test_missing_image(tmp_path):
    target = make_dataset(tmp_path / "d1")

    with pytest.raises(FileNotFoundError):
        resolve_d1_image(target, "missing.jpg")


def test_metadata(tmp_path):
    target = make_dataset(tmp_path / "d1")
    rows = read_d1_meta(target)

    assert len(rows) == 1
    assert rows[0]["placement"] == "p01"


def test_missing_placement_rejected(tmp_path):
    target = make_dataset(tmp_path / "d1")

    (target / "meta.csv").write_text(
        "path,block_id,area_mm2\n"
        "crop.jpg,R2x2,100\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        read_d1_meta(target)


def test_automatic_selection_args():
    from assembleguide.recog.d1_paths import selected_d1_args

    assert selected_d1_args() == []


def test_explicit_selection_args(tmp_path):
    from assembleguide.recog.d1_paths import selected_d1_args

    target = make_dataset(tmp_path / "d1_fixed")

    assert selected_d1_args(explicit=target) == [
        "--data-dir", str(target)
    ]


def test_gui_selection_args(tmp_path, monkeypatch):
    from assembleguide.recog import d1_paths

    target = make_dataset(tmp_path / "d1_fixed")

    monkeypatch.setattr(
        d1_paths, "choose_d1_dir", lambda initial: target
    )

    assert d1_paths.selected_d1_args(
        choose=True, initial=tmp_path
    ) == ["--data-dir", str(target)]


def test_conflicting_selection(tmp_path):
    from assembleguide.recog.d1_paths import selected_d1_args

    with pytest.raises(ValueError):
        selected_d1_args(
            explicit=tmp_path, choose=True
        )


def test_selection_cancelled(tmp_path, monkeypatch):
    from assembleguide.recog import d1_paths

    def cancel(initial):
        raise ValueError("Selection cancelled")

    monkeypatch.setattr(
        d1_paths, "choose_d1_dir", cancel
    )

    with pytest.raises(ValueError, match="cancelled"):
        d1_paths.selected_d1_args(
            choose=True, initial=tmp_path
        )


@pytest.mark.parametrize(
    "prefix", ["d1", "d1_fixed", "d1_fixed_base"]
)
def test_renamed_dataset_prefix(tmp_path, prefix):
    target = make_dataset(tmp_path / "selected_dataset")

    assert resolve_d1_image(
        target, f"{prefix}/crop.jpg"
    ) == target / "crop.jpg"


def test_renamed_dataset_no_sibling_fallback(tmp_path):
    target = make_dataset(tmp_path / "selected")
    sibling = make_dataset(tmp_path / "d1_fixed")

    (target / "crop.jpg").unlink()

    assert (sibling / "crop.jpg").is_file()

    with pytest.raises(FileNotFoundError):
        resolve_d1_image(target, "d1_fixed/crop.jpg")
