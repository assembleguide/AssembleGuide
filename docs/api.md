# 서버 API 명세 (12/10)

노트북에서 도는 FastAPI 서버 하나에 두 가지가 있다.

| 종류 | 주소 | 쓰는 곳 |
| --- | --- | --- |
| **WebSocket** | `/ws/frames` | 트랙 2 폰 앱: 사진을 보내고 판정 결과를 받음 (이 문서의 중심) |
| REST | `/health`, `/sessions`, `/sessions/{id}/steps` | 판정 기록 저장·조회 (앱 `--upload`, 대시보드) |

코드: `server/main.py`(REST), `server/stream.py`(WebSocket). 바꾸면 이 문서도 같이 고친다.

---

## 0. 서버 켜기

```bash
# 레포 루트에서 (venv 켠 상태)
python -m uvicorn server.main:app --host 0.0.0.0 --port 8000
```

- 같은 와이파이의 폰에서 `ws://<노트북 IP>:8000/ws/frames` 로 접속. `--host 127.0.0.1` 이면 노트북 자신만 접속됨.
- **폰 브라우저는 HTTPS 페이지가 아니면 카메라를 안 열어준다.** 페이지를 HTTPS 로 띄우면 WebSocket 도 `wss://` 여야 함 → mkcert 인증서(`uvicorn --ssl-keyfile --ssl-certfile`) 또는 cloudflared·ngrok 터널.
- REST 는 브라우저에서 `http://<주소>:8000/docs` 로 자동 문서(Swagger)를 볼 수 있다. WebSocket 은 거기 안 나옴 → 이 문서 참고.
- 폰 없이 시험: `python scripts/ws_replay.py --video C:/AssembleGuide_data/raw/d2_top/D01_P1_01_TOP.mp4 --design D01` (D2 상단 영상을 폰처럼 초당 10장 보냄, 받은 메시지를 `runs/stream/*_client.jsonl` 에 저장).

---

## 1. WebSocket `/ws/frames` — 폰 판정 스트림

### 1-1. 접속

```
ws://<host>:8000/ws/frames?design=D01&device=phone
```

| 쿼리 | 기본값 | 뜻 |
| --- | --- | --- |
| `design` | `D01` | 조립 설계 ID (`designs/D01.json` ~ `D05.json`). 트랙 2 는 1층 설계 권장 |
| `device` | `phone` | 장치 설정 이름 (`configs/device_phone.yaml`). 상단만 쓰는 장치만 됨 |

연결 하나 = 조립 세션 하나. 처음부터 다시 하려면 끊고 새로 연결.

### 1-2. 순서

```
폰                                         서버
 │── 연결 ──────────────────────────────────▶│
 │◀──────────────── {"type":"session"} ──────│  모델 불러오는 중 (수 초) → "준비 중" 표시
 │◀──────────────── {"type":"ready"} ────────│  이제부터 보냄
 │── JPEG (binary) ─────────────────────────▶│  ★ 첫 장은 빈 판 + 손 없음 (기준 영상)
 │◀──────────────── {"type":"frame"} ────────│  받은 사진마다 하나 (처리 못 하고 버린 사진은 없음)
 │── JPEG ... ──────────────────────────────▶│
 │◀──────────────── {"type":"verdict"} ──────│  판정할 때마다 (블록 놓고 손 뺀 뒤)
 │── {"type":"confirm"} (선택) ─────────────▶│  '맞음' 버튼
 │── {"type":"skip"} (선택) ────────────────▶│  '넘어가기' 버튼
 │── {"type":"end"} ────────────────────────▶│  끝낼 때
 │◀──────────────── {"type":"done"} ─────────│  서버가 연결을 닫음
```

- **`ready` 전에 보낸 사진은 버린다.** `ready` 직후 첫 사진의 시각이 0초가 되고, 이 사진을 "빈 판" 기준으로 쓴다. 판 위에 블록이나 손이 있으면 판정이 틀어짐.
- 오류가 나면 `{"type":"error"}` 를 보내고 서버가 연결을 닫는다.

### 1-3. 폰 → 서버

| 메시지 | 형식 | 뜻 |
| --- | --- | --- |
| 사진 | **binary**, JPEG 한 장 | 메시지 하나 = 사진 한 장 |
| `{"type": "confirm"}` | text (JSON) | '맞음' 버튼. `confirmable` 이 true 일 때만 효과 있음 (아니면 무시) |
| `{"type": "skip"}` | text (JSON) | '넘어가기' 버튼. `skippable` 이 true 일 때만 효과 있음 (아니면 무시) |
| `{"type": "end"}` | text (JSON) | 조립 끝. 진행 중인 판정을 마무리하고 `done` 을 보냄 |

**사진 규칙**
- 가로세로 비율이 서버 보정 파일과 같아야 함. 지금 폰 설정(`configs/calibration/d2.yaml`)은 **세로 1080×1920 (9:16)**. 크기가 달라도 비율이 같으면(차이 2% 이내) 서버가 맞춰 줄임. 비율이 다르면 `error` 후 끊김.
- 초당 약 10장, JPEG 품질 약 80 권장. 서버가 느리면 오래된 사진부터 버리고 최신 사진을 처리한다(줄 크기 2). 더 많이 보내도 빨라지지 않음.
- 판에 거의 수직으로, 모서리 마커 4개가 다 보이게.

### 1-4. 서버 → 폰

모두 text JSON. `type` 으로 구분.

#### `session` — 연결 직후 한 번
```json
{"type": "session", "session": "D01_WS_261210_161236_333572", "design": "D01", "device": "phone"}
```
`session` = 서버 쪽 기록 폴더 이름 (`runs/stream/<session>/`).

#### `ready` — 모델 준비 끝, 이제 사진 보내기
```json
{"type": "ready"}
```

#### `frame` — 처리한 사진마다
```json
{"type": "frame", "t": 11.797, "index": 118, "pose_ok": true, "markers": [0, 1, 2, 3],
 "state": "IDLE", "hand": false, "hold": false, "hold_reason": null,
 "step": 2, "total": 5, "complete": false,
 "next": {"block": "B2x2", "layer": 1, "x": 5, "y": 1, "rot": 0,
          "corners_px": [[398.4, 687.1], [397.2, 557.5], [526.3, 557.1], [527.3, 686.6]]},
 "last_verdict": "CORRECT", "confirmable": false}
```

| 필드 | 뜻 | 화면에서 |
| --- | --- | --- |
| `t` | `ready` 뒤 첫 사진 기준 초 | — |
| `index` | 폰이 보낸 순서 번호 (0부터, 버린 사진도 셈) | 왕복 지연 계산용 |
| `pose_ok` | 판(마커)을 찾았는지 | false 면 "마커 4개가 보이게" 경고 |
| `markers` | 보인 마커 ID (0~3) | 디버그용 |
| `state` | `IDLE` 대기 / `HAND_IN` 손 들어옴 / `SETTLING` 손 빠지고 안정 대기 / `judge` 판정 중 | 상태 표시 (선택) |
| `hand` | 이 사진에서 손이 보였는지 | — |
| `hold` | 앞 판정이 보류(틀림·확인 필요) 상태인지 | true 면 "판정 대기 / 다시 확인" |
| `hold_reason` | 보류 이유. 판정 결과(`WRONG_BLOCK` 등) 또는 안전장치(`reverse_change_review` 확정 블록이 사라짐, `extra_change_review` 블록이 두 개 바뀜, `previous_step_unconfirmed` 앞 단계 미확인) | 안내 문구 고르기 |
| `step` / `total` | 지금 놓을 단계 / 전체 단계 (1부터) | "2 / 5" |
| `complete` | 모든 단계 끝 | 완료 화면 |
| `next` | 다음에 놓을 블록. 끝나면 `null` | |
| `next.block` | 블록 ID (`R2x4` = 빨강 2x4, `B2x2S` = 파랑 2x2 경사) | 블록 이름 |
| `next.x`, `next.y`, `next.rot`, `next.layer` | 판 칸 좌표(왼쪽 위 칸, x 0~11, y 0~5), 회전 0/90, 층 | 참고용 |
| `next.corners_px` | 다음 위치 사각형 꼭짓점 4개 **[x, y] 서버 해상도(1080×1920) 픽셀**. 판을 못 찾았거나 첫 블록이 아직 안 놓였으면 `null` | 사각형 그리기 (아래 주의) |
| `last_verdict` | 마지막 판정 (`START` = 아직 없음) | 초록/빨강 |
| `confirmable` | '맞음' 버튼을 열지 | true 면 버튼 보이기 |
| `skippable` | '넘어가기' 버튼을 열지 (보류 중인 단계가 있음) | true 면 버튼 보이기 |

**`corners_px` 주의**
- 서버 해상도 기준이라 화면 크기에 맞게 비율을 곱한다: `x_화면 = x × (화면 폭 / 1080)`, `y_화면 = y × (화면 높이 / 1920)`.
- 그 사진 기준 위치라 지연(약 0.2초)만큼 늦게 따라온다. 폰을 크게 움직이면 잠깐 어긋남.
- 첫 블록(1단계)은 "판 위 아무 데나"라서 위치 사각형이 없음(`null`) → 블록 이름만 보여주기.

#### `verdict` — 판정할 때마다 (블록 놓고 손 뺀 뒤)
```json
{"type": "verdict", "request_id": 3, "step_before": 2, "step_after": 2,
 "verdict": "WRONG_BLOCK", "errors": "WRONG_BLOCK", "details": "",
 "action": "hold_and_retry", "operator_confirmable": true,
 "votes": 3, "samples": 3, "request_time_s": 9.907, "decision_video_time_s": 10.094,
 "window_stop": "sample_limit", "guard_review": "",
 "reference_top_before": 69, "reference_top_after": 69, "assembly_verdict": "pending"}
```

| 필드 | 뜻 |
| --- | --- |
| `step_before` → `step_after` | 판정한 단계 → 다음 단계 (같으면 안 넘어감, 다 끝나면 `"complete"`) |
| `verdict` | 아래 표 |
| `errors` | 틀린 항목들 `;` 로 연결 (`WRONG_BLOCK;WRONG_POSITION`) |
| `action` | `simulated_accept` 정답이라 넘어감 / `hold_and_retry` 보류, 다시 놓기 / `keep_reference_no_change` 바뀐 게 없음 / `operator_confirm` '맞음' 버튼으로 넘어감 / `operator_skip` '넘어가기' 버튼으로 넘어감 (정답 처리 아님) |
| `operator_confirmable` | 이 판정 뒤 '맞음' 버튼이 열렸는지 |
| `votes` / `samples` | 다수결 표 / 본 사진 수 (폰은 3장 중 2표 이상) |
| 나머지 | 디버그·실험 기록용 (화면엔 안 써도 됨) |

| `verdict` | 뜻 | 화면 |
| --- | --- | --- |
| `CORRECT` | 정답 | 초록, 다음 단계로 |
| `WRONG_BLOCK` | 블록 종류가 다름 | 빨강 "다른 블록" |
| `WRONG_POSITION` | 위치가 다름 | 빨강 "표시된 위치로" |
| `WRONG_ORIENTATION` | 회전이 다름 | 빨강 "방향 돌리기" |
| `WRONG_LAYER` | 층이 다름 | 빨강 "층 확인" |
| `MULTIPLE_ERRORS` | 둘 이상 틀림 (`errors` 참고) | 빨강 |
| `UNKNOWN` | 판단 못 함 (손 움직임으로 끊김, 점수 낮음, 안전장치) | 주황 "다시 놓아 주세요" |
| `NO_CHANGE` | 바뀐 게 없음 | 표시 안 해도 됨 |
| `OPERATOR_CONFIRM` | '맞음' 버튼으로 넘어감 | 초록 (작업자 확인) |

#### `warn` — 사진 한 장을 못 읽음 (계속 진행)
```json
{"type": "warn", "message": "JPEG 해독 실패"}
```

#### `error` — 세션 중단 (서버가 연결을 닫음)
```json
{"type": "error", "message": "화면 비율이 보정(1080x1920)과 다름: 1920x1080"}
```
예: 사진 비율이 다름, 장치 이름이 틀림, 첫 사진을 빈 판 기준으로 못 씀(`RuntimeError: Initial empty reference not usable` — 판·마커가 안 보이거나 블록·손이 있음).

#### `done` — `end` 처리 끝 (서버가 연결을 닫음)
```json
{"type": "done", "output": "...\\runs\\stream\\D01_WS_261210_161236_333572", "dropped": 59}
```
`dropped` = 서버가 바빠서 버린 사진 수.

### 1-5. '맞음' 버튼 (작업자 확인)

- 서버가 블록 종류를 헷갈렸을 때 작업자가 "이거 맞다"고 넘기는 버튼. 쌍둥이 블록(같은 색·같은 크기, 예: B2x2 ↔ 경사 B2x2S)은 위에서 보면 거의 같아서 가끔 틀림.
- `frame.confirmable` 이 true 일 때만 보이기. 위치·회전·층은 맞고, **색·크기가 같은 블록으로 봤을 때만** 열린다. 다른 색 블록을 놓은 진짜 오류에는 안 열림.
- 누르면 `{"type": "confirm"}` → 다음 사진 처리 때 `verdict: "OPERATOR_CONFIRM"`, `action: "operator_confirm"` 이 오고 다음 단계로.
- 실험 기록에서는 시스템 판정이 아니라 작업자 개입으로 따로 센다(실험 4 "도움 요청 수").

### 1-5b. '넘어가기' 버튼

- 판정이 보류된 채 막혔을 때 작업자가 그 단계를 넘기고 다음 단계로 가는 버튼. 오류를 확인하고 그대로 계속 조립하거나, 시스템이 계속 판정을 못 할 때 쓴다.
- `frame.skippable` 이 true 일 때만 보이기 (손이 판 위에 없는 상태에서 보류가 한 번 이상 나온 뒤). `confirmable` 이 같이 true 면 '맞음'을 먼저 보여 준다.
- 누르면 `{"type": "skip"}` → `verdict: "OPERATOR_SKIP"`, `action: "operator_skip"`. 넘긴 단계는 정답이 아니라 **넘김**으로 기록되고, 결과 요약 `operator_skips` 로 센다.
- 넘긴 뒤 기준 영상 = 그 단계 블록이 놓인 마지막 장면. 다음 단계는 이 장면 기준으로 판정.

### 1-6. 최소 예시 (폰 브라우저 JavaScript)

```javascript
const ws = new WebSocket(`wss://${location.host}/ws/frames?design=D01&device=phone`);
let ready = false;
ws.onmessage = (e) => {
  const m = JSON.parse(e.data);
  if (m.type === "ready") ready = true;            // 이때 판 위가 비어 있어야 함
  if (m.type === "frame") draw(m);                 // 사각형·블록 이름·상태
  if (m.type === "verdict") showVerdict(m);        // 초록/빨강
  if (m.type === "error") alert(m.message);
};

const video = document.querySelector("video");     // getUserMedia({video:{facingMode:"environment"}})
const canvas = document.createElement("canvas");
canvas.width = 1080; canvas.height = 1920;         // 서버 보정 비율(9:16)에 맞춤
setInterval(() => {                                // 초당 10장
  if (!ready || ws.readyState !== WebSocket.OPEN) return;
  canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
  canvas.toBlob((b) => ws.send(b), "image/jpeg", 0.8);
}, 100);

confirmButton.onclick = () => ws.send(JSON.stringify({type: "confirm"}));
skipButton.onclick = () => ws.send(JSON.stringify({type: "skip"}));
endButton.onclick = () => ws.send(JSON.stringify({type: "end"}));
```

`drawImage` 로 늘이면 비율이 깨질 수 있다. 카메라 영상이 9:16 이 아니면 가운데를 9:16 으로 잘라서 그린다.

### 1-7. 성능 (노트북 CPU, D2 영상 재생 시험)

| | 값 |
| --- | --- |
| 백본 | DINOv2 ViT-S/14 (트랙 2, 12/10 결정. 트랙 1 웹캠은 ResNet18) |
| 왕복 지연 (사진 보냄 → frame 받음) | 중앙 0.30초, 90% 0.54초 (ResNet18 이면 0.16 / 0.33초) |
| 판정 중 | 사진 3장 관찰, 약 1.6초 동안 frame 이 뜸해짐 (버리는 사진 늘어남, 217장 중 81장. ResNet18 이면 1.3초·59장) |
| 서버 메모리 | 약 0.5~0.6 GB |

---

## 2. REST — 판정 기록 (`server/main.py`)

데이터는 SQLite (`data/assembleguide.sqlite3`, 환경 변수 `ASSEMBLEGUIDE_DB` 로 바꿈). 형식 기준: `docs/data_format.md` 9절.

| 메서드 | 주소 | 보냄 | 받음 |
| --- | --- | --- | --- |
| GET | `/health` | — | `{"status": "ok"}` |
| POST | `/sessions` | `{"design_id": "D01", "participant": "P1", "mode": "ar" \| "paper"}` | 201 `{"session_id": "..."}` |
| GET | `/sessions` | — | 세션 목록 (최신순) |
| POST | `/sessions/{id}/steps` | 판정 이벤트 (아래) | 201 `{"event_id": 1, "session_id": "..."}` |
| GET | `/sessions/{id}/steps` | — | 이벤트 목록 (+ `event_id`, `received_at`) |

판정 이벤트 (`POST /sessions/{id}/steps`):
```json
{"session_id": "...", "method": "final", "step": 2, "t": 10.09,
 "state": "judge", "hand_present": false,
 "pred_block": "B2x2", "pred_score": 0.86, "pred_x_mm": 80.0, "pred_y_mm": 16.0,
 "pred_rot": 0, "pred_layer": 1,
 "verdict": "ok", "error_type": "none", "latency_s": 0.4}
```
- `method`: `single` / `hand_mask` / `fixed_wait` / `settle` / `final`
- `state`: `idle` / `hand_in` / `settling` / `judge`
- `verdict`: `ok` / `error` / `pending`, `error_type`: `none` / `block` / `position` / `rotation` / `layer` / `skip`
- `pred_*`·`latency_s` 는 없으면 생략(null)

오류는 모두 `{"error": "코드", "message": "설명"}`:

| 상태 | `error` | 언제 |
| --- | --- | --- |
| 400 | `session_id_mismatch` | 주소와 본문의 session_id 가 다름 |
| 404 | `session_not_found` | 없는 세션 |
| 422 | `validation_error` | 필드 형식이 틀림 |

---

## 2b. REST — 현장 few-shot 등록 (`server/register.py`, 12/13, 트러블슈팅 56)

폰 앱 '블록 등록' 화면이 쓴다. 재학습 없음. 현장 등록 폴더(`device.live_register_dir`)가 있는 장치만(`phone_live`), 없으면 400.
사진 본문은 앱 판정과 같은 9:16 크롭 JPEG(1080×1920). 다음 `/ws/frames` 연결부터 적용.

| 방법·경로 | 하는 일 |
| --- | --- |
| `GET /register/status?device=phone_live` | 블록 목록 `{id, role(base/new/live), base, live(현장 사진 수), active(다음 연결에서 쓸 등록)}` + `shots`, `min_shots`, `empty_ready` |
| `POST /register/empty?device=` (JPEG) | 빈 판 기준 사진. 마커 못 찾으면 422 |
| `POST /register/shot?device=&block=B2x2` (JPEG) | 블록 하나 놓은 사진 → 크롭 저장(`{block}/*.jpg` + `meta.csv`). 빈 판 먼저(409), 판 가장자리·크기(기대 면적 0.6~1.8배) 안 맞으면 422 |
| `POST /register/block?device=&block=R2x3S` | 처음 보는 블록 추가. 색·크기·형태는 ID 규칙에서 읽어 `blocks_live.yaml` 에 저장. 규칙 위반·초록(G) 400, 이미 있음 409 |
| `POST /register/clear?device=&block=` | 그 블록 현장 사진 지우기 (앱에서 추가한 블록이면 블록도 지움) |

블록마다 `min_shots`(3)장 이상 찍으면 최근 `shots`(5)장으로 덮어 등록. 기존 블록도 3장 넘게 찍으면 원래 등록 대신 그 사진을 쓴다.

---

## 3. 아직 없는 것 (필요하면 추가)

- 폰 스트림 결과를 REST 기록(`/sessions`)에 자동 저장. 지금 스트림 결과는 `runs/stream/<session>/` 파일로만 남음.
- 인증 없음: 같은 네트워크 안에서만 쓰는 시연용.
