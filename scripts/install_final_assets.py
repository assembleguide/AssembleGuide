import argparse
import hashlib
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

FILES = [
    "runs/heads/resnet18_webmix_r3_s0_261210_0426.pt",
    "runs/heads/dinov2_vits14_joint_strict_s0_261204_0737.pt",
    "data/registry/base6_resnet18_webcam.npz",
    "data/registry/base6_dinov2_vits14_phone.npz",
]

DIRS = [
    "data/d1",
    "data/d1_fixed",
    "data/d1_fixed_base",
]

EXPECTED_MD5 = {
    FILES[0]: "f018705082629356962962cc8fd471bd",
}


def digest(path, algorithm="sha256"):
    h = hashlib.new(algorithm)

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)

    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    source = args.source.resolve()
    problems = []
    plan = []

    for relative in FILES:
        src = source / relative
        dst = ROOT / relative

        if not src.is_file() or src.stat().st_size == 0:
            problems.append(f"Missing source: {relative}")
            continue

        expected = EXPECTED_MD5.get(relative)

        if expected and digest(src, "md5") != expected:
            problems.append(f"MD5 mismatch: {relative}")
            continue

        plan.append((src, dst))

    for relative in DIRS:
        folder = source / relative

        if not (folder / "meta.csv").is_file():
            problems.append(f"Missing metadata: {relative}")
            continue

        files = sorted(p for p in folder.rglob("*") if p.is_file())

        images = [
            p for p in files
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ]

        if not images:
            problems.append(f"No images: {relative}")
            continue

        print(relative, "images:", len(images))

        for src in files:
            dst = ROOT / relative / src.relative_to(folder)
            plan.append((src, dst))

    pending = []

    for src, dst in plan:
        if dst.exists():
            if not dst.is_file():
                problems.append(f"Invalid target: {dst}")
            elif digest(src) != digest(dst):
                problems.append(f"File conflict: {dst}")
        else:
            pending.append((src, dst))

    if problems:
        for problem in problems:
            print("BLOCKED:", problem)

        print("No files copied.")
        raise SystemExit(2)

    print("Validated source files:", len(plan))
    print("New files to copy:", len(pending))

    if not args.apply:
        print("DRY RUN PASS: no files copied")
        return

    for src, dst in pending:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

        if digest(src) != digest(dst):
            raise RuntimeError(f"Copy verification failed: {dst}")

    print("ASSET COPY PASS")
    print("Model inference and registry compatibility not verified")


if __name__ == "__main__":
    main()
