"""Device-aware D1 discovery and safe image resolution."""

import csv
import os
from pathlib import Path, PureWindowsPath


def validate_d1(directory):
    directory = Path(directory).expanduser().resolve()
    meta = directory / "meta.csv"

    if not meta.is_file():
        raise FileNotFoundError(f"D1 metadata missing: {meta}")

    return directory


def find_d1_dir(root, configured, explicit=None):
    root = Path(root).resolve()
    configured = Path(configured)
    name = configured.name

    if explicit is not None:
        return validate_d1(explicit)

    env_name = "ASSEMBLEGUIDE_" + name.upper()
    override = os.environ.get(env_name)

    if override:
        return validate_d1(override)

    candidates = [root / configured]

    for base in (
        root.parent / "AssembleGuide_final_assets",
        root.parent / "AssembleGuide_final_integration",
        root.parent / "AssembleGuide_integration",
        root.parent / "AssembleGuide",
    ):
        candidates.append(base / "data" / name)

    for candidate in candidates:
        if (candidate / "meta.csv").is_file():
            return validate_d1(candidate)

    raise FileNotFoundError(
        f"D1 dataset {name} not found. "
        f"Use --data-dir or {env_name}. "
        f"Expected: {root / configured}"
    )


def read_d1_meta(directory):
    directory = validate_d1(directory)

    with (directory / "meta.csv").open(
        encoding="utf-8-sig", newline=""
    ) as f:
        reader = csv.DictReader(f)
        required = {
            "path", "block_id", "placement", "area_mm2"
        }

        if not required.issubset(reader.fieldnames or []):
            raise ValueError("D1 metadata columns missing")

        rows = list(reader)

    if not rows:
        raise ValueError("D1 metadata is empty")

    for row in rows:
        for key in required:
            if not (row.get(key) or "").strip():
                raise ValueError(f"Empty D1 field: {key}")

    return rows


def resolve_d1_image(directory, raw_path):
    directory = Path(directory).resolve()
    rel = Path(raw_path.replace(chr(92), "/"))
    windows = PureWindowsPath(raw_path)

    if (
        rel.is_absolute()
        or windows.drive
        or windows.root
        or ".." in rel.parts
        or not rel.parts
    ):
        raise ValueError(f"Unsafe D1 image path: {raw_path}")

    candidates = [directory / rel]

    prefixes = {
        directory.name.lower(),
        "d1",
        "d1_fixed",
        "d1_fixed_base",
    }

    if len(rel.parts) > 1 and rel.parts[0].lower() in prefixes:
        candidates.insert(
            0, directory.joinpath(*rel.parts[1:])
        )

    for candidate in candidates:
        candidate = candidate.resolve()

        if not candidate.is_relative_to(directory):
            raise ValueError("D1 image escapes selected directory")

        if candidate.is_file():
            return candidate

    raise FileNotFoundError(
        f"D1 image missing: {raw_path} in {directory}"
    )


def choose_d1_dir(initial):
    import tkinter as tk
    from tkinter import filedialog

    initial = Path(initial).expanduser().resolve()

    while not initial.is_dir():
        if initial == initial.parent:
            break

        initial = initial.parent

    window = tk.Tk()

    try:
        window.withdraw()
        selected = filedialog.askdirectory(
            parent=window,
            title="Select webcam D1 registration folder",
            initialdir=str(initial),
            mustexist=True,
        )

        if not selected:
            raise ValueError("D1 folder selection cancelled")

        directory = validate_d1(selected)
        read_d1_meta(directory)
        return directory
    finally:
        window.destroy()


def selected_d1_args(explicit=None, choose=False, initial=None):
    if explicit is not None and choose:
        raise ValueError("Choose only one D1 selection method")

    if choose:
        directory = choose_d1_dir(initial)
    elif explicit is not None:
        directory = validate_d1(explicit)
        read_d1_meta(directory)
    else:
        return []

    return ["--data-dir", str(directory)]
