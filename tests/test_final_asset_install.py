import hashlib
import sys

import pytest

from scripts import install_final_assets as installer


@pytest.fixture
def assets(tmp_path, monkeypatch):
    source = tmp_path / "source"
    target = tmp_path / "target"

    for name in installer.FILES:
        p = source / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(name.encode())

    for name in installer.DIRS:
        p = source / name
        p.mkdir(parents=True)
        (p / "meta.csv").write_text("synthetic")
        (p / "sample.jpg").write_bytes(b"synthetic image")

    head = source / installer.FILES[0]
    md5 = hashlib.md5(head.read_bytes()).hexdigest()

    monkeypatch.setattr(installer, "ROOT", target)
    monkeypatch.setattr(
        installer, "EXPECTED_MD5",
        {installer.FILES[0]: md5},
    )

    def run(apply=False):
        args = ["installer", "--source", str(source)]
        if apply:
            args.append("--apply")
        monkeypatch.setattr(sys, "argv", args)
        installer.main()

    return source, target, run


def test_dry_run(assets):
    source, target, run = assets
    run()
    assert not target.exists()


def test_copy_and_repeat(assets):
    source, target, run = assets
    run(True)

    for p in source.rglob("*"):
        if p.is_file():
            dst = target / p.relative_to(source)
            assert dst.read_bytes() == p.read_bytes()

    run(True)


def test_conflict_blocks_all(assets):
    source, target, run = assets
    p = target / installer.FILES[0]
    p.parent.mkdir(parents=True)
    p.write_bytes(b"existing")

    with pytest.raises(SystemExit) as exc:
        run(True)

    assert exc.value.code == 2
    assert p.read_bytes() == b"existing"
    assert not (target / installer.FILES[1]).exists()


@pytest.mark.parametrize(
    "failure",
    ["hash", "registry", "images"],
)
def test_invalid_source(assets, failure):
    source, target, run = assets

    if failure == "hash":
        (source / installer.FILES[0]).write_bytes(b"wrong")
    elif failure == "registry":
        (source / installer.FILES[2]).unlink()
    else:
        (source / installer.DIRS[0] / "sample.jpg").unlink()

    with pytest.raises(SystemExit) as exc:
        run(True)

    assert exc.value.code == 2
    assert not target.exists()
