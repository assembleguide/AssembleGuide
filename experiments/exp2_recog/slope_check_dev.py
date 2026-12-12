"""경사 확인(recog/slope.py) 문턱 정하기 — 검증 데이터만 (시험지 data/d1_webcam_test 안 씀).

데이터: 웹캠 d1_fixed(12/8 조명) + 폰 D1 의 쌍둥이 4종(R2x2 R2x2S B2x2 B2x2S) 크롭 전부.
        학습·등록이 없는 특징이라 헤드 학습 놓기도 써도 된다.
규칙 (결과 보기 전 12/11 정함):
  문턱 0.05~0.95 를 0.01 간격으로, (웹캠·폰) × (빨강·파랑) 2지선다 4개(일반 > 문턱 = 일반, 이하 = 경사)의
  정답률 평균이 가장 높은 값. 같은 점수가 여러 개면 그 문턱들의 가운데(중앙값).
  다른 숫자(shrink·canny·hue_tol)는 처음 넣은 값 그대로 (다듬지 않음).

    python experiments/exp2_recog/slope_check_dev.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from assembleguide.common.run_info import git_info, run_info, save_yaml, timestamp
from assembleguide.recog.slope import slope_score

TWINS = {"R": ("R2x2", "R2x2S"), "B": ("B2x2", "B2x2S")}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--dirs", nargs="+", type=Path, default=[Path("data/d1_fixed"), Path("data/d1")])
    p.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    p.add_argument("--out-dir", type=Path, default=Path("results"))
    p.add_argument("--allow-dirty", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    git0, stamp = git_info(), timestamp()
    if git0.get("dirty") and not args.allow_dirty:
        sys.exit("커밋 안 된 변경이 있음: 커밋 후 실행 (동작 확인만이면 --allow-dirty)")
    rcfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))["recog"]
    sc = rcfg["slope_check"]
    rows = []
    for d in args.dirs:
        m = pd.read_csv(d / "meta.csv")
        m = m[m.block_id.isin([b for pair in TWINS.values() for b in pair])]
        for p, b in zip(m.path, m.block_id):
            im = cv2.imdecode(np.fromfile(str(d.parent / p), np.uint8), cv2.IMREAD_COLOR)
            rows.append({"dir": d.name, "path": p, "block_id": b, "score": slope_score(im, sc, rcfg["color"])})
    df = pd.DataFrame(rows)
    print(df.groupby(["dir", "block_id"]).score.describe()[["count", "mean", "25%", "50%", "75%"]].round(3))
    print("블록을 못 찾은 크롭(nan):", int(df.score.isna().sum()))

    grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
    table = []
    for t in grid:
        r = {"threshold": t}
        for d, g in df.groupby("dir"):
            for c, (flat, slope) in TWINS.items():
                a, s = g[g.block_id == flat].score, g[g.block_id == slope].score
                # nan 은 앱에서 백본 답을 그대로 쓰므로 여기선 틀린 것으로 셈 (보수적)
                r[f"{d}_{c}"] = ((a > t).mean() + (s <= t).mean()) / 2
        table.append(r)
    tab = pd.DataFrame(table)
    cols = [c for c in tab.columns if c != "threshold"]
    tab["mean"] = tab[cols].mean(axis=1)
    top = tab[np.isclose(tab["mean"], tab["mean"].max())]
    chosen = float(np.median(top.threshold))
    row = tab.iloc[(tab.threshold - chosen).abs().argmin()]
    print(f"\n최고 평균 {tab['mean'].max() * 100:.1f}% (문턱 {top.threshold.min():.2f}~{top.threshold.max():.2f})"
          f" → 고른 문턱 {chosen:.2f}")
    print((row[cols] * 100).round(1).to_string())

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"exp2_slope_check_dev_{stamp}"
    tab.to_csv(out.with_suffix(".csv"), index=False)
    df.to_csv(f"{out}_scores.csv", index=False)
    info = run_info(args, data={d.name: d for d in args.dirs}, git=git0)
    info["slope_check"] = sc
    info["chosen_threshold"] = chosen
    info["chosen_row"] = {k: float(v) for k, v in row.items()}
    save_yaml(out.with_suffix(".yaml"), info)
    print(f"[saved] {out}.csv / _scores.csv / .yaml")


if __name__ == "__main__":
    main()
