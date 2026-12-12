# AssembleGuide — Track 2 모바일 웹앱 (V11 서버 연동판)

## 1. 구성

스마트폰 후면 카메라 → JPEG binary WebSocket → 팀 공통 AI 서버 → JSON 상태/판정/AR 좌표 → 모바일 UI.
`server/stream.py` 및 `docs/api.md` (통합 브랜치 9f95d2e로 받은 자료)를 기준으로 한다.
Track 2 실시간 브라우저는 `device=phone_live`(= `phone` 설정 + 재투영 허용치 환산 보정 파일, 트러블슈팅 54), TOP 단독, DINOv2 ViT-S/14 + 기기별 Head/registry를 사용한다.
손 판정 및 블록 판정은 서버 설정에 따르며 브라우저가 독립적으로 단계를 승인하지 않는다.
Runtime settle 기본, Hand v4는 별도 검증 후보라는 팀 실행 매뉴얼을 따른다.

## 2. 실행 (Windows Anaconda Prompt, 저장소 루트)

기존 V10 `python -m http.server`가 켜져 있으면 종료한다. 동일 포트의 중복 실행을 방지한다.

```cmd
conda activate assemble
set "PYTHONPATH=%CD%\src"
python scripts\railway_start.py --check-only
```

위 검사는 팀 자산의 설치 여부를 확인한다. `ASSEMBLEGUIDE_ASSET_DIR`가 설정되어 있으면 누락 자산을 복사할 수 있다. 누락 시 팀 제공 자산을 확보한 후 `docs/final_integration_runbook.md`의 설치 절차를 따른다. `scripts/install_final_assets.py --source <팀 자산 폴더>`로 먼저 dry-run 하고, 충돌이 없을 때만 `--apply`한다.

필수 자산은 `configs/device_phone.yaml`과 `scripts/railway_start.py` 기준이다.
- `runs/heads/dinov2_vits14_joint_strict_s0_261204_0737.pt`
- `data/registry/base6_dinov2_vits14_phone.npz`
- `data/d1/` 및 등록 메타데이터
- `%USERPROFILE%\.cache\assembleguide\hand_landmarker.task` (팀 설치 원본의 `models/hand_landmarker.task`에서 배치)
- `configs/calibration/d2.yaml` (임시 D2 보정값; 실제 기기 보정 검증 필요)

사전 검사 후 로컬 테스트:

```cmd
python -m uvicorn server.mobile_app:app --host 127.0.0.1 --port 8000
```

PC Chrome: http://127.0.0.1:8000/mobile/ (API 상태: http://127.0.0.1:8000/health).
`server/mobile_app.py`는 기존 FastAPI 앱에 `/mobile` 정적 파일 경로만 추가하는 별도 실행 진입점이다. 기존 `server/main.py`, `server/stream.py`, Railway 진입점은 수정하지 않았다. 웹앱과 WebSocket은 동일 origin을 사용한다.

실제 폰에서는 신뢰되는 HTTPS 및 WSS가 필요하다. 팀의 접근 제한이 적용된 HTTPS 환경 또는 신뢰된 인증서로 구성한 로컬 네트워크에서 실행한다. 현재 서버에는 자체 인증이 없으므로 공개 ngrok URL이나 공개 Railway 주소에 무방비 노출하지 않는다. Railway에 웹앱을 함께 배포하는 것은 서버 담당자와 협의해야 한다.

## 3. 사용 순서

1. 공식 설계 선택 (D01 1층 권장, 2층은 추가 검증 필요).
2. 후면 카메라 연결. 휴대폰 세로 방향, 조립판과 ArUco 4개를 모두 보이게 고정.
3. AI 서버 연결. 모델 준비 메시지 `ready`를 기다린다.
4. 빈 판 등록 버튼을 누른다. 손/블록이 없는 상태에서 최초 JPEG 전송; 서버가 프레임 결과를 보내기 전에는 조립하지 않는다.
5. 서버 상태와 AR 좌표에 따라 블록 배치. 첫 블록은 위치 사각형이 없을 수 있다.
6. 서버가 허용한 경우에만 맞음/넘어가기 버튼 표시. 자동 정답과 작업자 확인 및 넘김은 구분한다.
7. 조립 종료 또는 마지막 단계 진행 후 `end`를 보내고 `done`을 기다린다. 저장된 서버 로그 경로를 결과 화면에 표시한다. 오류/연결 해제 시 저장 여부는 미확인으로 표시한다.

## 4. 프로토콜 및 영상

- `/ws/frames?design=D01&device=phone_live`; HTTPS에서 WSS, localhost HTTP에서 WS. (녹화 영상 재생 `ws_replay.py` 는 원본 해상도라 `device=phone`)
- 1080×1920, 9:16 중앙 크롭 (화면 preview도 동일 크롭), JPEG 품질 .8, 최대 약 10fps.
- 새 영상만 전송하고 인코딩 중/송신 버퍼 과부하 시 건너뛴다. 서버 모델 준비 전 및 빈 판 등록 전 영상 전송 금지.
- `frame`: `pose_ok`, `hand`, `state`, `hold`, `next`, `step`, `total`, `confirmable`, `skippable`, `complete`를 UI에 반영.
- `next.corners_px`: 서버 1080×1920 좌표를 같은 비율 overlay에 표시. 손/마커 미검출 시 숨긴다. 실시간 영상과 응답 사이 지연이 있으므로 카메라를 고정한다.
- `verdict`: 자동 승인/오류/보류/작업자 확인/넘김 분리. 원본 서버는 작업자 액션에 같은 request_id를 재사용할 수 있으므로 복합 키로 중복 판정을 방지한다.
- `done`: 서버 출력 경로 및 dropped 표시. 단계 완료는 실제 물리 조립이 정확하다는 독립 GT 검증이 아니다.
- `warn`, `error`, 연결 끊김 및 응답 제한 시간 처리. 새 세션은 빈 판부터 다시 시작한다.

## 5. 설계 갤러리

공식 루트 `designs/`의 JSON을 그대로 동기화했다. `mobile_web/designs/`와 `designs.js`의 데이터 일치는 테스트로 검사한다. 표시용 이름만 `DESIGN_LABELS`에 따로 저장한다.

| ID | 단계 | 최대 층 |
|---|---:|---:|
| D01 | 5 | 1 |
| D02 | 6 | 2 |
| D03 | 8 | 2 |
| D04 | 9 | 2 |
| D05 | 10 | 2 |
| D06 | 7 | 2 |

D03-L1/D04-L1은 공식 서버 설계가 아니므로 제거. D06은 공식 JSON을 그대로 동기화했다. D05 및 D06의 새 블록(S/C 형상)은 실제 AI 서버에서 판정하며 가상 연습은 비활성화한다. Track 2 갤러리에는 별도의 1층 권장 문구를 표시하지 않는다. 1층 및 2층 설계 선택을 허용한다. Track 2의 검증 범위는 CLAUDE.md를 따른다. R2x2C만 둥근 모서리로 표시하며 판정 로직은 변경하지 않는다.

## 6. 파일 역할

| 파일 | 역할 |
|---|---|
| index.html / style.css | 기존 갤러리 및 안내 UI, 세로 영상과 AR 오버레이 |
| app.js | 카메라·세션 UI, 서버 상태/결과 반영, 작업자 버튼, 결과 화면 |
| api.js | WebSocket, JPEG 크롭/전송, 준비·종료·오류 처리 |
| ar.js | 공식 설계의 완성 모양 도식 (실제 AR은 서버 좌표 사용) |
| designs.js / designs/ | 공식 설계 사본 및 표시 이름 |
| vision.js / hand.js / mock.js | 이전 시험용 코드 보존. 실제 서버 모드에서는 판정에 사용하지 않음; 가상 연습만 vision.js 사용 |
| test_logic.cjs | 공식 설계 일치/기하/가상 판정 및 전송 단위 테스트 |
| ../server/mobile_app.py | 기존 FastAPI에 모바일 정적 페이지를 마운트하는 로컬 진입점 |

## 7. 검증

```cmd
node mobile_web/test_logic.cjs
node --check mobile_web/app.js
node --check mobile_web/api.js
```

D06 추가 이전 제작 환경에서 공식 설계 5종/38단계 기하 검사, mock WebSocket 송수신·제어·오류 테스트, JavaScript 구문 검사 통과. FastAPI TestClient의 `/health`, `/mobile/`, `/mobile/api.js` 응답은 200 확인. 실제 Chromium 브라우저 실행은 환경의 관리자 네트워크 차단으로 완료하지 못했다. 실제 DINOv2 추론, 휴대폰 후면 카메라, 실제 마커/조립 판정, 응답 지연 및 Railway 배포는 팀 자산 및 실제 기기에서 확인 필요.
