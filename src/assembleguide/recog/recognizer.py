"""블록 인식기: 색(HSV) → 면적 → 모양(백본 + 헤드) 순서로 후보를 좁혀 블록 종류를 고른다.

    크롭 ─┬─ HSV 색      → 같은 색 블록만 남김        (use_color)
          ├─ 면적 mm²    → 크기가 비슷한 블록만 남김  (use_area)
          └─ 백본(+헤드) → 남은 후보 중 모양이 가장 가까운 블록 (backbone, use_head)

헤드는 한 가지 색으로 렌더링된 공개 데이터로 학습해 색을 거의 안 본다. 그래서 색은 HSV,
크기는 면적, 같은 색·같은 크기 안의 모양 차이(예 R2x2 ↔ R2x2S)는 헤드가 맡는다.
새 블록은 재학습 없이 register() 로 크롭 몇 장만 등록한다. 설정: configs/default.yaml 의 recog.

register_views > 1 이면 등록 크롭을 0·90·180·270도로 돌린 보기까지 임베딩해 평균(프로토타입)에
넣는다 (블록은 놓는 방향이 제각각이라 등록 사진 몇 장으론 방향을 다 못 덮음).
인식할 때는 돌리지 않는다.

proto: per_view 면 블록마다 회전 방향별 대표값 V개(보기마다 등록 크롭 평균)를 두고 가장 가까운 것의
점수를 쓴다. mean 이면 전부 평균 1개 (경사 블록은 방향이 섞여 흐려짐).
모든 블록이 V개라 등록 사진 수와 무관.

brightness_norm: gain 이면 백본에 넣기 전에 블록 밝기를 target_l 로 맞춘다 (recog/brightness.py).
등록·인식 둘 다 적용. 색·면적은 원본 크롭.

slope_check.enabled: 모양(백본)이 고른 블록의 쌍둥이(같은 색·같은 크기, 일반 ↔ 경사)가 후보에 같이 남았을 때만
윗면 절반이 매끈한지(recog/slope.py)로 둘 중 하나를 다시 고른다. 학습·등록 없음, 인식 크롭 원본에서 잰다.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from PIL import Image

from assembleguide.common.design import load_blocks
from assembleguide.common.types import Prediction
from assembleguide.recog.backbone import build_transform, embed, load_backbone
from assembleguide.recog.brightness import normalize_gain
from assembleguide.recog.color import color_feature
from assembleguide.recog.head import fetch_head, load_head
from assembleguide.recog.slope import pick_by_slope, slope_score, twin_of
from assembleguide.recog.views import views_of


@dataclass
class CropFeatures:
    """크롭 N장의 특징. 등록과 인식에 같이 쓴다."""

    emb: np.ndarray | None  # (N, D) 또는 등록 보기 포함 (N, V, D). L2 정규화. 백본 안 쓰면 None
    hue: np.ndarray  # (N, 2) 색상각 단위 벡터
    log_area: np.ndarray  # (N,) log(면적 mm²), 모르면 nan
    slope: np.ndarray | None = None  # (N,) 경사 점수 (slope_check 켰을 때 인식 크롭만, 작을수록 경사)

    def take(self, idx) -> CropFeatures:
        """일부 크롭만 골라낸 특징."""
        idx = list(idx)
        emb = None if self.emb is None else self.emb[idx]
        slope = None if self.slope is None else self.slope[idx]
        return CropFeatures(emb, self.hue[idx], self.log_area[idx], slope)


def _unit(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)


class Recognizer:
    """등록(register)한 블록들 중에서 크롭이 어떤 블록인지 고른다(predict)."""

    def __init__(self, cfg: dict, device: str | torch.device = "cpu", model=None):
        self.cfg, self.device = cfg, torch.device(device)
        self.model = self.head = None
        if cfg["backbone"] != "none":
            self.model = model if model is not None else load_backbone(cfg["backbone"], device)[0]
            if cfg["use_head"]:
                path = cfg["head_path"].format(backbone=cfg["backbone"])
                path = fetch_head(path, cfg.get("head_hub"), cfg["backbone"])  # 없으면 HF 에서
                self.head = load_head(path, device)
        self.transform = build_transform(cfg["img_size"])
        self.bank: dict[str, CropFeatures] = {}
        sc = cfg.get("slope_check") or {}
        self.slope_cfg = sc if sc.get("enabled") else None
        self.blocks = load_blocks(sc["blocks"]) if self.slope_cfg else {}

    @classmethod
    def from_config(
        cls,
        path: str | Path = "configs/default.yaml",
        device: str = "cpu",
        profile: str | None = None,
        **overrides,
    ) -> Recognizer:
        """configs/default.yaml 의 recog 설정으로 만든다. overrides 로 일부만 바꿀 수 있다.

        profile = 장치 이름(webcam / phone) → configs/device_{장치}.yaml 의 recog 로 덮어씀.
        device 는 torch 장치(cpu/cuda)라 이름이 다르다.
        """
        if profile is None:
            cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))["recog"]
        else:
            from assembleguide.common.config import load_config  # noqa: PLC0415

            cfg = load_config(path, profile)["recog"]
        return cls({**cfg, **overrides}, device)

    # ── 특징 ──────────────────────────────────────────────────────
    def features(
        self, crops: list[np.ndarray], areas_mm2: list[float] | None = None, views: int = 1
    ) -> CropFeatures:
        """BGR 크롭 목록 (+ 실측 면적) → 특징. views > 1 이면 회전 보기까지 → emb (N, V, D)."""
        hue = np.stack([color_feature(c, self.cfg["color"]) for c in crops])
        slope = None
        if self.slope_cfg and views == 1:  # 인식 크롭만 (등록엔 필요 없음)
            slope = np.array([slope_score(c, self.slope_cfg, self.cfg["color"]) for c in crops])
        if areas_mm2 is None:
            log_area = np.full(len(crops), np.nan)
        else:
            log_area = np.log(np.asarray(areas_mm2, dtype=np.float64))
        emb = None
        if self.model is not None:
            if self.cfg.get("brightness_norm", "none") == "gain":  # 백본 입력만 (색·면적은 원본)
                crops = [normalize_gain(c, self.cfg["target_l"], self.cfg["color"]) for c in crops]
            imgs = [v for c in crops for v in views_of(c, views)] if views > 1 else crops
            x = torch.stack(
                [self.transform(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))) for c in imgs]
            ).to(self.device)
            if self.cfg["recog_batch"]:
                e = embed(self.model, x)
            else:
                e = torch.cat([embed(self.model, x[i : i + 1]) for i in range(len(x))])
            if self.head is not None:
                with torch.no_grad():
                    e = self.head(e)
            emb = e.cpu().numpy()
            if views > 1:
                emb = emb.reshape(len(crops), views, -1)
        return CropFeatures(emb, hue, log_area, slope)

    # ── 등록 ──────────────────────────────────────────────────────
    def register(
        self, block_id: str, images: list[np.ndarray], areas_mm2: list[float] | None = None
    ) -> None:
        """새 블록 등록: 크롭 3~5장(+ 면적). 재학습 없음. 같은 ID 면 덮어쓴다."""
        views = self.cfg.get("register_views", 1)
        self.register_features(block_id, self.features(images, areas_mm2, views))

    def register_features(self, block_id: str, feats: CropFeatures) -> None:
        """미리 계산한 특징으로 등록 (실험용: 같은 크롭을 여러 번 등록할 때)."""
        self.bank[block_id] = feats

    # ── 인식 ──────────────────────────────────────────────────────
    def predict(self, crop: np.ndarray, area_mm2: float | None = None) -> Prediction:
        """크롭 1장 + 면적 → 인식 결과."""
        areas = None if area_mm2 is None else [area_mm2]
        return self.predict_features(self.features([crop], areas))[0]

    def predict_batch(
        self, crops: list[np.ndarray], areas_mm2: list[float] | None = None
    ) -> list[Prediction]:
        """크롭 여러 장을 한 번에 (recog_batch 면 백본에 묶어 넣는다)."""
        return self.predict_features(self.features(crops, areas_mm2))

    def predict_features(self, feats: CropFeatures) -> list[Prediction]:
        """특징 → 인식 결과. 색 → 면적 → 모양 순서로 후보를 좁힌다."""
        if not self.bank:
            raise RuntimeError("등록된 블록이 없음: register() 먼저")
        names = list(self.bank)
        # 등록 평균(프로토타입)
        groups = sorted({n[0] for n in names})  # 색 = ID 첫 글자 (R/B/Y ...)
        hue_by_group = [
            np.concatenate([self.bank[n].hue for n in names if n[0] == g]) for g in groups
        ]
        hue_proto = _unit(np.stack([h.mean(0) for h in hue_by_group]))
        area_proto = {
            n: (np.nanmean(a) if np.isfinite(a := self.bank[n].log_area).any() else np.nan)
            for n in names
        }
        emb_proto = (  # 블록마다 (P, D): mean = 전부 평균 1개, per_view = 회전 보기별 평균 V개
            {n: self._protos(n) for n in names} if feats.emb is not None else None
        )

        out = []
        for i in range(len(feats.hue)):
            cand = names
            if self.cfg["use_color"]:
                g = groups[int((hue_proto @ feats.hue[i]).argmax())]
                cand = [n for n in cand if n[0] == g]
            area_d = {}
            if self.cfg["use_area"] and np.isfinite(feats.log_area[i]):
                area_d = {
                    n: abs(feats.log_area[i] - area_proto[n])
                    for n in cand
                    if np.isfinite(area_proto[n])
                }
                if area_d:
                    lim = min(area_d.values()) + self.cfg["area_tol"]
                    cand = [n for n in cand if area_d.get(n, 0.0) <= lim]  # 면적 모르는 블록은 남김
            if emb_proto is not None:
                s = {n: float((emb_proto[n] @ feats.emb[i]).max()) for n in cand}
                best = max(s, key=s.get)
                if self.slope_cfg and feats.slope is not None:
                    twin = twin_of(best, cand, self.blocks, self.slope_cfg["pairs"])
                    if twin is not None:
                        best = pick_by_slope(
                            best, twin, feats.slope[i], self.blocks, self.slope_cfg["threshold"]
                        )
                score = s[best]
            elif area_d:
                best = min(cand, key=lambda n: area_d.get(n, np.inf))
                score = -area_d.get(best, np.inf)
            else:
                best, score = cand[0], float("nan")
            out.append(Prediction(best, score, list(cand)))
        return out

    def _protos(self, name: str) -> np.ndarray:
        """블록 대표값 (P, D): per_view + 회전 보기 등록이면 보기별 평균, 아니면 전체 평균 1개."""
        e = self.bank[name].emb
        if self.cfg.get("proto", "mean") == "per_view" and e.ndim == 3:
            return _unit(e.mean(0))
        return _unit(self._flat_emb(name).mean(0))[None]

    def _flat_emb(self, name: str) -> np.ndarray:
        """등록 임베딩 (N, D) 또는 (N, V, D) → (N·V, D)."""
        e = self.bank[name].emb
        return e.reshape(-1, e.shape[-1])

    # ── 등록 저장 (data/registry/) ────────────────────────────────
    def _tag(self) -> str:
        """등록 숫자를 바꾸는 설정 전부. 다르면 등록 파일을 못 읽게 (조용히 틀리는 걸 막음)."""
        c = self.cfg
        head = Path(c["head_path"].format(backbone=c["backbone"])).name if self.head else "none"
        bn = c.get("brightness_norm", "none")
        bn = f"gain{c['target_l']}" if bn == "gain" else bn
        views = c.get("register_views", 1)
        return f"{c['backbone']}|head={head}|bn={bn}|views={views}|img={c['img_size']}"

    def save_registry(self, path: str | Path) -> None:
        """등록 내용을 .npz 로 저장 (블록마다 등록 크롭 특징 전부). 같은 설정에서만 다시 읽힌다."""
        arrays = {"_tag": np.array(self._tag())}
        for n, f in self.bank.items():
            arrays[f"{n}/hue"], arrays[f"{n}/log_area"] = f.hue, f.log_area
            if f.emb is not None:
                arrays[f"{n}/emb"] = f.emb
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **arrays)

    def load_registry(self, path: str | Path | None = None) -> list[str]:
        """save_registry 로 저장한 등록 불러오기 → 불러온 블록 ID 목록.

        path 없으면 설정 recog.registry_path (기존 6종 미리 등록).
        그 파일이 없으면 head_hub 저장소에서 받는다.
        """
        if path is None:
            path = self.cfg["registry_path"].format(backbone=self.cfg["backbone"])
            hub = self.cfg.get("head_hub")
            path = fetch_head(path, {"repo_id": hub["repo_id"]} if hub else None)
        data = np.load(path, allow_pickle=False)
        if str(data["_tag"]) != self._tag():
            raise ValueError(
                f"등록 설정이 다름: 파일 {data['_tag']} vs 지금 {self._tag()}"
                " → scripts/build_registry.py 로 다시 만들기"
            )
        names = sorted({k.split("/")[0] for k in data.files if k != "_tag"})
        for n in names:
            emb = data[f"{n}/emb"] if f"{n}/emb" in data.files else None
            self.bank[n] = CropFeatures(emb, data[f"{n}/hue"], data[f"{n}/log_area"])
        return names
