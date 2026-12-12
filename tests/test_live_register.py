"""폰 앱 현장 few-shot 등록 (server/register.py, app.register_live, 트러블슈팅 56)."""

import csv

import cv2
import numpy as np
from fastapi.testclient import TestClient

from assembleguide.app import live_support, register_live


def test_live_support_latest_and_minimum():
    rows = [{"block_id": "B2x2", "path": f"B2x2/{i}.jpg"} for i in range(7)]
    rows.insert(2, {"block_id": "R2x2", "path": "R2x2/x.jpg"})
    got = live_support(rows, "B2x2", shots=5, min_shots=3)
    assert [r["path"] for r in got] == [f"B2x2/{i}.jpg" for i in range(2, 7)]  # 최근 5장
    assert live_support(rows, "R2x2", shots=5, min_shots=3) == []  # 3장 미만 → 기존 등록 유지


class FakeModel:
    def __init__(self):
        self.calls = {}

    def register(self, block_id, images, areas):
        self.calls[block_id] = (len(images), areas)


def test_register_live_overrides_only_enough(tmp_path):
    (tmp_path / "B2x2").mkdir()
    rows = []
    for i in range(4):
        rel = f"B2x2/b{i}.jpg"
        cv2.imwrite(str(tmp_path / rel), np.zeros((8, 8, 3), np.uint8))
        rows.append({"path": rel, "block_id": "B2x2", "area_mm2": "1200", "placement": f"p{i}"})
    rows.append({"path": "B2x2/b0.jpg", "block_id": "R2x2", "area_mm2": "1100", "placement": "q"})
    with (tmp_path / "meta.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    m = FakeModel()
    done = register_live(m, {"B2x2": {}, "R2x2": {}}, tmp_path, 5, 3, cv2.imread)
    assert done == {"B2x2": "live_4shot"} and m.calls["B2x2"] == (4, [1200.0] * 4)
    assert register_live(FakeModel(), {"B2x2": {}}, tmp_path / "none", 5, 3, cv2.imread) == {}


def test_register_api_status_and_guards(tmp_path, monkeypatch):
    import server.register as reg
    from server.main import app

    monkeypatch.setattr(reg, "live_dir", lambda cfg: tmp_path)
    monkeypatch.setattr(reg, "_EMPTY", {})
    c = TestClient(app)
    s = c.get("/register/status", params={"device": "phone_live"}).json()
    ids = [b["id"] for b in s["blocks"]]
    assert {"B2x2", "B2x2S", "R2x2", "R2x2S"} <= set(ids) and not s["empty_ready"]
    assert all(b["live"] == 0 for b in s["blocks"])
    assert c.get("/register/status", params={"device": "phone"}).status_code == 400  # 현장 등록 없는 장치
    jpg = cv2.imencode(".jpg", np.zeros((1920, 1080, 3), np.uint8))[1].tobytes()
    r = c.post("/register/shot", params={"device": "phone_live", "block": "B2x2"}, content=jpg)
    assert r.status_code == 409  # 빈 판 먼저
    r = c.post("/register/shot", params={"device": "phone_live", "block": "Nope"}, content=jpg)
    assert r.status_code == 400
    r = c.post("/register/empty", params={"device": "phone_live"}, content=jpg)
    assert r.status_code == 422  # 마커 없음


def test_parse_block_id_rules():
    from assembleguide.app import parse_block_id

    assert parse_block_id("R2x3S") == dict(id="R2x3S", color="R", w=2, h=3, shape="slope", role="live")
    assert parse_block_id("W1x4")["shape"] == "brick"
    for bad in ("G2x2", "R4x2", "R2x9", "R2x2Z", "r2x2", "", "R2x2SS"):
        try:
            parse_block_id(bad)
        except ValueError:
            continue
        raise AssertionError(bad)


def test_add_new_block_then_listed_and_removed(tmp_path, monkeypatch):
    import server.register as reg
    from assembleguide.app import load_live_blocks
    from server.main import app

    monkeypatch.setattr(reg, "live_dir", lambda cfg: tmp_path)
    monkeypatch.setattr(reg, "_EMPTY", {})
    c = TestClient(app)
    p = {"device": "phone_live"}
    assert c.post("/register/block", params={**p, "block": "R2x2"}).status_code == 409  # 이미 있음
    assert c.post("/register/block", params={**p, "block": "G2x2"}).status_code == 400  # 판 색
    r = c.post("/register/block", params={**p, "block": "R2x3S"})
    assert r.status_code == 200 and r.json()["block"]["w"] == 2
    assert set(load_live_blocks(tmp_path)) == {"R2x3S"}
    rows = {b["id"]: b for b in c.get("/register/status", params=p).json()["blocks"]}
    assert rows["R2x3S"]["role"] == "live" and rows["R2x3S"]["live"] == 0
    r = c.post("/register/clear", params={**p, "block": "R2x3S"})
    assert r.json()["block_removed"] and load_live_blocks(tmp_path) == {}
    assert c.post("/register/clear", params={**p, "block": "R2x2"}).json()["block_removed"] is False
