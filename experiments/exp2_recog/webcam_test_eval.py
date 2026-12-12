"""실험 2 최종: 새로 찍은 시험지(9종)로 앱과 같은 인식을 한 번 평가. 트랙마다 따로 (--device).

  트랙 1 --device webcam : 12/11 웹캠 시험지 data/d1_webcam_test
  트랙 2 --device phone  : 폰 시험지 data/d1_phone_test (같은 방식으로 폰으로 찍은 크롭)
  final 은 장치 설정(configs/device_*.yaml) 그대로 = 그 트랙 앱 인식. 아래 설명은 트랙 1 기준이고
  트랙 2 에서는 hsv_area 등록 = 폰 D1 놓기 5번, yolo_phone 이 "같은 사진으로 학습한" 공정 비교가 된다.

시험지: docs/shoot_1211.md 2절. 등록·학습·설정 조정에 쓰지 않은 위치에 블록을 하나씩 놓고 찍은 크롭
        (scripts/extract_d1.py --source WEBCAM, Y2x8 은 --skin-edge-only). 한 번만 평가하고 결과 보고 설정을 고치지 않는다.

방법
  final_noslope: final 에서 경사 확인(recog.slope_check)만 끔 (12/11 첫 실행의 final 과 같은 구성)
  final    : 앱 트랙 1 그대로 (configs/device_webcam.yaml: ResNet18 + 웹캠 섞은 헤드 + 색·면적).
             기존 6종 = 미리 등록 파일(base6_resnet18_webcam.npz), 새 3종(R2x2S·B2x2S·R2x2C) = d1_fixed 놓기 5번
             (app.register_blocks 와 같은 함수)
  hsv_area : baseline. 백본 없이 HSV 색 + 실측 면적 규칙. 9종 모두 웹캠 놓기 5번으로 등록
             (기존 4종 R2x4·B2x4·Y2x2·Y2x8 은 d1_fixed_base, 나머지는 d1_fixed 의 앞쪽 놓기)
  yolo_web : baseline. YOLO11n-cls 전체 재학습 (d1_yolo.py 와 같은 설정 recog.yolo, ImageNet 사전학습에서 시작).
             학습 사진 = final 이 본 사진과 같게: 기존 6종 = 폰 D1 헤드 학습 놓기(d1_head_split train)
             + 웹캠 헤드 학습 놓기(webcam_head_split train), 새 3종 = final 등록과 같은 d1_fixed 놓기 5번 크롭
             → 차이는 "재학습 vs 등록" 하나. 학습 시간 = 새 블록 추가 시간 (노트북 CPU)
  yolo_phone: 같은 YOLO 를 폰 사진으로만 학습 (기존 = 폰 헤드 학습 놓기, 새 3종 = data/d1 놓기 5번)
             → 카메라가 바뀌면(폰 → 웹캠) 재학습 모델도 떨어지는지 보는 참고용

채점
  크롭 단위 정확도 + 놓기 단위(놓기 크롭 다수결). 자동 추출이 한 번 놓은 걸 두 번으로 세는 경우가 있어
  (손이 잠깐 들어옴·고쳐 끼움) 같은 블록이 같은 칸이면 이어진 놓기를 하나로 합친다.

    python experiments/exp2_recog/webcam_test_eval.py            # 커밋된 상태(dirty=false)에서만 저장
    python experiments/exp2_recog/webcam_test_eval.py --test-dir data/d1_fixed_base --out-dir <임시> --allow-dirty
        # 동작 확인용 (시험지 대신 검증 크롭)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd

from assembleguide.app import pick_support, register_blocks
from assembleguide.common.config import load_config
from assembleguide.common.design import load_blocks
from assembleguide.common.run_info import git_info, run_info, save_yaml, set_seed, timestamp
from assembleguide.recog.recognizer import Recognizer

METHODS = ("final", "final_noslope", "hsv_area", "yolo_web", "yolo_phone")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--test-dir", type=Path, default=None, help="없으면 data/d1_{device}_test")
    p.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    p.add_argument("--device", default="webcam")
    p.add_argument("--base-dir", type=Path, default=Path("data/d1_fixed_base"), help="웹캠 기존 4종 (HSV 등록·YOLO 학습)")
    p.add_argument("--web-dir", type=Path, default=Path("data/d1_fixed"), help="웹캠 R2x2·B2x2·새 블록 크롭")
    p.add_argument(
        "--methods", nargs="+", default=list(METHODS), choices=list(METHODS)
    )
    p.add_argument("--d1", type=Path, default=Path("data/d1"), help="폰 D1 (YOLO 학습)")
    p.add_argument("--splits-dir", type=Path, default=Path("splits"))
    p.add_argument("--work-dir", type=Path, default=Path("runs/yolo_webcam_test"), help="YOLO 학습 폴더")
    p.add_argument("--epochs", type=int, default=None, help="YOLO epoch (없으면 설정값, 동작 확인용)")
    p.add_argument("--yolo-device", default="cpu", help="YOLO 학습 장치 (노트북 CPU 시간 재기)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", type=Path, default=Path("results"))
    p.add_argument("--allow-dirty", action="store_true", help="커밋 안 된 상태에서도 저장 (동작 확인용)")
    return p.parse_args()


def read_image(path) -> np.ndarray:
    """한글 경로도 읽히게."""
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


def load_test(test_dir: Path) -> pd.DataFrame:
    """시험 크롭 + 놓기 묶음 번호(같은 블록·같은 칸이 이어지면 같은 놓기)."""
    df = pd.read_csv(test_dir / "meta.csv")
    df["abs_path"] = [str(test_dir.parent / p) for p in df.path]
    df = df.sort_values(["video", "placement", "frame"]).reset_index(drop=True)
    cells = ["cell_x", "cell_y", "cells_w", "cells_h"]
    first = df.drop_duplicates("placement")[["video", "placement", "block_id", *cells]]
    groups, last, gid = {}, None, -1
    for r in first.itertuples(index=False):
        key = (r.video, r.block_id, r.cell_x, r.cell_y)
        if key != last:
            gid += 1
        groups[r.placement], last = gid, key
    df["place_group"] = df.placement.map(groups)
    return df


def register_all_webcam(model, blocks: dict, dirs: list[Path], shots: int) -> dict:
    """baseline: 9종 모두 현장 카메라 크롭으로 등록 (블록이 있는 첫 폴더의 앞쪽 놓기 shots 번)."""
    done = {}
    for d in dirs:
        with (d / "meta.csv").open(encoding="utf-8-sig", newline="") as f:
            meta = list(csv.DictReader(f))
        for b in blocks:
            if b in done:
                continue
            rows = pick_support(meta, b, shots)
            if len(rows) == shots:
                model.register(b, [read_image(d.parent / r["path"]) for r in rows], [float(r["area_mm2"]) for r in rows])
                done[b] = f"{d.name}_{shots}shot"
    missing = set(blocks) - set(done)
    if missing:
        raise ValueError(f"등록 사진 부족: {sorted(missing)}")
    return done


def yolo_files(args, blocks: dict, source: str, new_dir: Path, web_dir: Path, shots: int) -> dict[str, list[str]]:
    """YOLO 학습 사진 {블록: 경로}. 기존 = 헤드 학습 놓기 크롭 전부, 새 = new_dir 앞쪽 놓기 shots 번 (앱 등록과 같은 사진)."""
    base_ids = [b for b, i in blocks.items() if i["role"] == "base"]
    new_ids = [b for b, i in blocks.items() if i["role"] == "new"]
    split = json.loads((args.splits_dir / "d1_head_split_seed0.json").read_text(encoding="utf-8"))
    pl = {p for b in base_ids for p in split["train"][b]}
    phone = pd.read_csv(args.d1 / "meta.csv")
    frames = [phone[phone.placement.isin(pl)].assign(root=args.d1.parent)]
    if source == "web":
        split = json.loads((args.splits_dir / "webcam_head_split_seed0.json").read_text(encoding="utf-8"))
        pl = {p for b in base_ids for p in split["train"][b]}
        for d in (web_dir, args.base_dir):
            m = pd.read_csv(d / "meta.csv")
            frames.append(m[m.placement.isin(pl)].assign(root=d.parent))
    base = pd.concat(frames)
    files = {b: [str(Path(r) / p) for r, p in zip(g.root, g.path)] for b, g in base.groupby("block_id")}
    assert set(files) == set(base_ids), f"기존 학습 사진 블록이 다름: {sorted(files)}"
    with (new_dir / "meta.csv").open(encoding="utf-8-sig", newline="") as f:
        meta = list(csv.DictReader(f))
    for b in new_ids:
        rows = pick_support(meta, b, shots)
        if len(rows) != shots:
            raise ValueError(f"{new_dir} 에 {b} 놓기가 {shots}번 안 됨")
        files[b] = [str(new_dir.parent / r["path"]) for r in rows]
    return files


def run_yolo(args, ycfg: dict, files: dict[str, list[str]], name: str):
    """사전학습 YOLO 에서 전체 재학습 → (모델, 학습 초, last.pt)."""
    import shutil

    from d1_yolo import train_yolo

    # 폰·웹캠 크롭 파일 이름이 같아(B2x2_0001.jpg) 그대로 복사하면 덮어쓴다 → 번호를 붙여 복사
    # (12/11 첫 실행 exp2_webcam_test_261211_2251 의 yolo_web 은 이 버그로 기존 사진 일부가 빠짐)
    data = args.work_dir / "data" / name
    shutil.rmtree(data, ignore_errors=True)
    for b, paths in files.items():
        d = data / "train" / b
        d.mkdir(parents=True)
        for i, p in enumerate(paths):
            shutil.copy2(p, d / f"{i:04d}_{Path(p).name}")
    n = {b: len(list((data / "train" / b).iterdir())) for b in files}
    assert n == {b: len(v) for b, v in files.items()}, f"학습 사진 수가 다름: {n}"
    shutil.copytree(data / "train", data / "val")
    targs = SimpleNamespace(epochs=args.epochs, device=args.yolo_device, work_dir=args.work_dir)
    return train_yolo(data, name, "full", ycfg, targs, args.seed)


def score(df: pd.DataFrame, new_ids: set[str]) -> dict:
    """크롭·놓기 단위 정확도, 기존/새 블록, 블록별 재현율."""
    ok = df.pred == df.block_id
    pl = df.groupby("place_group").agg(block_id=("block_id", "first"), pred=("pred", lambda s: s.mode().iat[0]))
    pl_ok = pl.pred == pl.block_id
    out = {
        "acc_crop": ok.mean(),
        "acc_crop_base": ok[~df.block_id.isin(new_ids)].mean(),
        "acc_crop_new": ok[df.block_id.isin(new_ids)].mean(),
        "acc_place": pl_ok.mean(),
        "acc_place_base": pl_ok[~pl.block_id.isin(new_ids)].mean(),
        "acc_place_new": pl_ok[pl.block_id.isin(new_ids)].mean(),
        "n_crop": len(df),
        "n_place": len(pl),
    }
    for b, g in df.groupby("block_id"):
        out[f"recall_{b}"] = (g.pred == b).mean()
    return out


def main() -> None:
    args = parse_args()
    args.test_dir = args.test_dir or Path(f"data/d1_{args.device}_test")
    git0, stamp = git_info(), timestamp()
    if git0.get("dirty") and not args.allow_dirty:
        sys.exit("커밋 안 된 변경이 있음: 최종 평가는 커밋 후 실행 (동작 확인만이면 --allow-dirty)")
    set_seed(args.seed)
    cfg = load_config(args.config, args.device)
    rcfg, dev = cfg["recog"], cfg["device"]
    blocks = load_blocks()
    new_ids = {b for b, i in blocks.items() if i["role"] == "new"}
    test = load_test(args.test_dir)
    crops = [read_image(p) for p in test.abs_path]
    areas = test.area_mm2.astype(float).tolist()
    print("시험 크롭:", test.groupby("block_id").size().to_dict())
    print("시험 놓기(합친 뒤):", test.groupby("block_id").place_group.nunique().to_dict())

    rows, preds, yolo_w = [], {}, {}
    new_dir, shots = Path(dev["new_block_dir"]), int(rcfg["shots"])
    for name in args.methods:
        t0 = time.perf_counter()
        if name.startswith("yolo"):
            src = name.split("_")[1]
            files = yolo_files(args, blocks, src, args.web_dir if src == "web" else args.d1, args.web_dir, shots)
            print(f"  {name} 학습 사진:", {b: len(v) for b, v in files.items()})
            model, t_reg, yolo_w[name] = run_yolo(args, rcfg["yolo"], files, name)
            from d1_yolo import predict as yolo_predict

            t0 = time.perf_counter()
            pb = yolo_predict(model, test.abs_path.tolist(), rcfg["yolo"], args.yolo_device)
            t_pred = (time.perf_counter() - t0) / len(crops)
            q = test.assign(pred=pb, score=np.nan)
            preds[name] = q
            reg = f"yolo11n-cls full retrain, {sum(map(len, files.values()))} imgs"
            rows.append({"method": name, **score(q, new_ids), "register_s": t_reg, "predict_ms_per_crop": 1000 * t_pred, "registered": reg})
            print(f"  {name} 끝 (학습 {t_reg:.0f}s, 크롭당 {1000 * t_pred:.0f} ms)")
            continue
        if name in ("final", "final_noslope"):
            cfg_m = rcfg
            if name == "final_noslope":  # 경사 확인(recog.slope_check)만 끈 앱 인식 (README 7.12 비교용)
                cfg_m = {**rcfg, "slope_check": {**(rcfg.get("slope_check") or {}), "enabled": False}}
            model = Recognizer(cfg_m, "cpu")
            reg = register_blocks(model, blocks, Path(dev["new_block_dir"]), int(rcfg["shots"]), read_image)
        else:
            model = Recognizer({**rcfg, "backbone": "none", "use_head": False, "use_color": True, "use_area": True}, "cpu")
            dirs = [args.base_dir, args.web_dir] if args.device == "webcam" else [args.d1]
            reg = register_all_webcam(model, blocks, dirs, shots)
        t_reg = time.perf_counter() - t0
        t0 = time.perf_counter()
        p = [model.predict(c, a) for c, a in zip(crops, areas)]
        t_pred = (time.perf_counter() - t0) / len(crops)
        q = test.assign(pred=[x.block_id for x in p], score=[getattr(x, "score", np.nan) for x in p])
        preds[name] = q
        rows.append({"method": name, **score(q, new_ids), "register_s": t_reg, "predict_ms_per_crop": 1000 * t_pred, "registered": str(reg)})
        print(f"  {name} 끝 (등록 {t_reg:.1f}s, 크롭당 {1000 * t_pred:.0f} ms)")

    res = pd.DataFrame(rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"exp2_{args.device}_test_{stamp}"
    res.to_csv(out.with_suffix(".csv"), index=False)
    pd.concat([q.assign(method=n) for n, q in preds.items()])[
        ["method", "path", "block_id", "pred", "score", "placement", "place_group", "area_mm2"]
    ].to_csv(f"{out}_preds.csv", index=False)
    conf = {n: pd.crosstab(q.block_id, q.pred) for n, q in preds.items()}
    with open(f"{out}_confusion.txt", "w", encoding="utf-8") as f:
        for n, c in conf.items():
            f.write(f"[{n}] 행 = 정답, 열 = 예측 (크롭 수)\n{c.to_string()}\n\n")
    head = rcfg["head_path"].format(backbone=rcfg["backbone"])
    info = run_info(
        args,
        data={"test": args.test_dir, "new_block_dir": new_dir, "base_dir": args.base_dir, "web_dir": args.web_dir, "d1": args.d1},
        weights={
            "head": head,
            "registry": rcfg["registry_path"].format(backbone=rcfg["backbone"]),
            "yolo_pretrained": rcfg["yolo"]["model"],
            **yolo_w,
        },
        git=git0,
    )
    save_yaml(out.with_suffix(".yaml"), info)

    show = ["acc_place", "acc_place_base", "acc_place_new", "acc_crop", "acc_crop_base", "acc_crop_new"]
    tab = res.set_index("method")[show] * 100
    tab.columns = ["놓기", "놓기 기존", "놓기 새", "크롭", "크롭 기존", "크롭 새"]
    print(tab.round(1).to_string())
    rec = res.set_index("method")[[c for c in res.columns if c.startswith("recall_")]] * 100
    print(rec.round(0).to_string())
    for n, c in conf.items():
        print(f"\n[{n}] 혼동표 (행 정답, 열 예측)\n{c.to_string()}")
    print(f"[saved] {out}.csv / _preds.csv / _confusion.txt / .yaml")


if __name__ == "__main__":
    main()
