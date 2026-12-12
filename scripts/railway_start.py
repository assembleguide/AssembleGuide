import argparse
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def required_assets():
    from assembleguide.common.config import load_config

    cfg = load_config(ROOT / "configs/default.yaml", "phone")
    recog = cfg["recog"]
    backbone = recog["backbone"]

    return {
        "head": ROOT / recog["head_path"].format(backbone=backbone),
        "registry": ROOT / recog["registry_path"].format(backbone=backbone),
        "registration": ROOT / cfg["device"]["new_block_dir"],
        "calibration": ROOT / cfg["device"]["calibration"],
        "hand": Path.home() / ".cache/assembleguide/hand_landmarker.task",
    }


def provision_assets(assets):
    asset_dir = os.environ.get("ASSEMBLEGUIDE_ASSET_DIR")

    if not asset_dir:
        return

    base = Path(asset_dir).resolve()

    mapping = {
        "head": Path("runs/heads") / assets["head"].name,
        "registry": Path("data/registry") / assets["registry"].name,
        "registration": Path("data/d1"),
        "hand": Path("models/hand_landmarker.task"),
    }

    for key, relative in mapping.items():
        source = base / relative
        target = assets[key]

        if target.exists():
            continue

        if not source.exists():
            continue

        target.parent.mkdir(parents=True, exist_ok=True)

        if source.is_dir():
            shutil.copytree(source, target)
        else:
            shutil.copy2(source, target)


def download_missing_assets(assets):
    import hashlib
    import urllib.request

    from huggingface_hub import hf_hub_download, snapshot_download
    from assembleguide.common.config import load_config
    from assembleguide.recog.head import fetch_head

    cfg = load_config(ROOT / "configs/default.yaml", "phone")
    recog = cfg["recog"]

    fetch_head(
        assets["head"],
        recog.get("head_hub"),
        recog["backbone"],
    )

    registry = assets["registry"]

    if not registry.exists():
        registry.parent.mkdir(parents=True, exist_ok=True)

        hf_hub_download(
            repo_id=recog["head_hub"]["repo_id"],
            filename=registry.name,
            local_dir=registry.parent,
            token=False,
        )

    expected_md5 = "dae4cd258521e547db1a363cb18bb936"
    actual_md5 = hashlib.md5(registry.read_bytes()).hexdigest()

    if actual_md5 != expected_md5:
        raise ValueError("Phone registry checksum mismatch")

    registration = assets["registration"]

    if not (registration / "meta.csv").is_file():
        repo_id = os.environ.get("HF_DATASET_REPO_ID")
        prefix = os.environ.get("HF_DATASET_PREFIX")
        token = os.environ.get("HF_TOKEN")

        if not repo_id or prefix is None or not token:
            raise RuntimeError(
                "HF_DATASET_REPO_ID, HF_DATASET_PREFIX and "
                "HF_TOKEN are required for registration assets"
            )

        prefix = prefix.strip("/")
        pattern = f"{prefix}/**" if prefix else "*"

        snapshot = Path(
            snapshot_download(
                repo_id=repo_id,
                repo_type="dataset",
                token=token,
                allow_patterns=[pattern],
                revision=os.environ.get("HF_DATASET_REVISION"),
            )
        )

        source = snapshot / prefix

        if not (source / "meta.csv").is_file():
            raise RuntimeError("Dataset metadata not found")

        shutil.copytree(source, registration, dirs_exist_ok=True)

    hand = assets["hand"]

    if not hand.exists():
        hand.parent.mkdir(parents=True, exist_ok=True)

        url = (
            "https://storage.googleapis.com/mediapipe-models/"
            "hand_landmarker/hand_landmarker/float16/1/"
            "hand_landmarker.task"
        )

        temporary = hand.with_suffix(".task.part")

        urllib.request.urlretrieve(url, temporary)

        if temporary.stat().st_size == 0:
            raise RuntimeError("Empty hand model download")

        temporary.replace(hand)

    print("Runtime asset provisioning complete", flush=True)


def validate_registry(path):
    import numpy as np

    with np.load(path, allow_pickle=False) as data:
        if "_tag" not in data.files:
            raise ValueError("Registry tag missing")

        tag = data["_tag"]

        if tag.ndim != 0 or not str(tag).strip():
            raise ValueError("Invalid registry tag")

        names = {
            key.split("/")[0]
            for key in data.files
            if key != "_tag"
        }

        if not names:
            raise ValueError("Empty registry")

        for name in sorted(names):
            for field in ("hue", "log_area"):
                key = f"{name}/{field}"

                if key not in data.files:
                    raise ValueError(f"Missing registry field: {key}")

            for field in ("hue", "log_area", "emb"):
                key = f"{name}/{field}"

                if key not in data.files:
                    continue

                values = data[key]

                if values.size == 0:
                    raise ValueError(f"Empty registry field: {key}")

                if not np.issubdtype(values.dtype, np.number):
                    raise ValueError(f"Invalid registry dtype: {key}")

                if not np.isfinite(values).all():
                    raise ValueError(f"Nonfinite registry values: {key}")

    return sorted(names)


def check_assets(assets):
    missing = []

    for name, path in assets.items():
        if name == "registration":
            from assembleguide.recog.d1_paths import (
                read_d1_meta,
                resolve_d1_image,
            )

            try:
                rows = read_d1_meta(path)
                if not rows:
                    raise ValueError("Empty registration metadata")

                for row in rows:
                    resolve_d1_image(path, row["path"])

                valid = True
                print(f"Registration rows: {len(rows)}", flush=True)

            except (ValueError, OSError, KeyError) as exc:
                valid = False
                print(f"Invalid registration: {exc}", flush=True)
        else:
            valid = path.is_file() and path.stat().st_size > 0

        if valid and name == "registry":
            try:
                names = validate_registry(path)
                print(
                    f"Registry structure: {len(names)} classes",
                    flush=True,
                )
            except Exception as exc:
                valid = False
                print(f"Invalid registry: {exc}", flush=True)

        if valid:
            print(f"OK: {name}", flush=True)
        else:
            print(f"MISSING: {name}: {path}", flush=True)
            missing.append(name)

    return missing


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    os.chdir(ROOT)

    assets = required_assets()
    provision_assets(assets)
    download_missing_assets(assets)
    missing = check_assets(assets)

    if missing:
        print("Asset preflight FAILED", flush=True)
        return 2

    print("Asset presence check PASS", flush=True)

    if args.check_only:
        return 0

    port = int(os.environ.get("PORT", "8000"))

    if not 1 <= port <= 65535:
        raise ValueError("Invalid PORT")

    os.execv(
        sys.executable,
        [
            sys.executable,
            "-m",
            "uvicorn",
            "server.mobile_app:app",
            "--no-access-log",
            "--log-level", "warning",
            "--host",
            "0.0.0.0",
            "--port",
            str(port),
            "--workers",
            "1",
        ],
    )


if __name__ == "__main__":
    raise SystemExit(main())
