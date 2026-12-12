# AssembleGuide Track 1 — 통합 라이브 앱

최종 웹캠 실행 파일: `app_live_integrated.py`. 기존 `app_auto_calibration_v4_live.py`는 비교/실험 이력으로 보존한다. 모바일 웹앱과 서버, 공통 판정 알고리즘은 변경하지 않는다.

## 간단 실행 (Windows Anaconda Prompt)

저장소 루트에서:

```cmd
conda activate assemble
python app_live_integrated.py
```

인자 없이 실행하면 설정 GUI가 열린다 (`--gui`도 가능). 기존 CLI 방식과 `--check-only`는 그대로 사용할 수 있다. GUI의 사전 검사 버튼은 카메라를 열지 않고 웹캠 자산 및 저장된 보정 파일을 확인한다. 이는 실제 추론 검증이 아니다.

1. 상단/측면 카메라 번호 선택 (필요하면 영상 회전 선택).
2. `카메라 화면 확인`으로 TOP/SIDE 배치 확인 (ESC로 닫기).
3. 웹앱과 같은 완성 모양 갤러리에서 공식 설계 D01~D06 선택 (1층/2층). 기본 손 판정은 settle. Hand v4, 병렬 손 인식은 고급 설정에서 선택하는 실험 옵션.
4. `실시간 조립 시작`. 기본 화면에는 보정 상태만 표시한다. 기존 측정 파일이 유효하면 같은 설치인지 한 번 확인하고 자동 적용한다. 설치가 바뀌었으면 아니요를 선택하여 재보정하고, 보정 파일이 없거나 형식/카메라 번호/회전 검사가 실패하면 최초 보정 안내가 자동으로 열린다. 취소 또는 측정 실패 시 조립은 시작하지 않는다.
5. 블록·손을 제거한 빈 판을 확인하고 공통 라이브 앱의 시작 확인 절차를 따른다. 기존 런타임의 실제 해상도 검사, TOP 마커/안정 상태 확인, 빈 판 확인 및 SIDE 자동 보정을 그대로 수행한다. 보정 또는 해상도 오류로 실행이 중단되면 카메라 점검 및 재보정 안내를 표시한다.

`재보정`, `기존 보정 불러오기`는 고급 설정에 있다. 보정 파일 확인은 GUI 설정 변경 및 실행 준비 단계에서만 수행하며 카메라 프레임을 별도로 수집하거나 실시간 처리 루프에 검사를 추가하지 않는다. 파일 검증 성공은 실제 카메라 설치가 동일하다는 보장이 아니므로 설치 확인 및 기존 런타임 검증을 생략하지 않는다.

## 최초 보정 / 재보정

기존에 **같은 물리 카메라, 해상도, 회전, 초점/줌 및 고정 위치**에서 측정한 `measured_live` YAML이 있으면 불러올 수 있다. 파일이 없으면 GUI 마법사에서 실측한다. 예제/녹화용 D2/webcam YAML을 measured_live로 이름만 바꾸지 않는다.

- 준비물: A4 ArUco 마커 출력물 (실제 크기), 초록 12×6 듀플로 판, 동일한 빨강 일반 블록 두 개(R2x4 권장), 자.
- TOP: 카메라를 고정하고 A4 출력물을 여러 각도·위치로 기울여 12개의 서로 다른 자세를 SPACE로 촬영한다. 마커 4개가 모두 보여야 한다. 내부 파라미터 계산 및 RMS/자세 다양성/화면 커버리지 검사 후 실제 고정 판을 다시 촬영해 재투영 오차 및 ROI를 계산한다.
- 높이: 종이 면에서 블록이 맞물리는 판 표면(돌기 제외)까지 실제 높이(mm)를 한 번 측정하여 입력한다. 미측정 값은 임의 입력하지 않는다.
- SIDE: 빈 판 경계를 검출한다. 같은 깊이/위치에 기준 블록 한 개, 두 개를 쌓아 촬영한다. 검출 박스가 실제 기준 물체인지 ENTER로 확인한다. 두 높이 차이(19.2mm)에서 픽셀 스케일과 기준선을 계산한다. 옆쪽의 새로운 위치(같은 깊이)에서 1층/2층을 다시 확인한 뒤 블록을 제거하고 빈 판을 재확인한다.
- 실패하거나 ESC로 취소하면 새 보정 파일을 저장하지 않는다. 통과하면 `configs/calibration/live.yaml`을 생성하며, 기존 파일을 갱신할 때는 시간 표시 백업을 남긴다. 카메라가 움직였거나 설정이 바뀌면 반드시 다시 측정한다.

이 방식은 사용자에게 행렬, ROI, 픽셀 보정값을 직접 입력시키지 않는 **안내형 실측**이다. 단일 빈 판 영상으로 내부 파라미터 및 높이 스케일을 완전 자동 추정하는 기능은 아니다. 마법사의 실제 카메라/층 측정 정확도와 실패율은 장비 준비 후 검증해야 한다. 통과한 프로필이라도 모든 조립 위치의 층 판정 정확성을 보장하지 않는다. 공통 런타임의 빈 판 검증 및 SIDE 자동 보정은 유지한다.

## 웹캠 전용 자산

`configs/device_webcam.yaml`을 따라 ResNet18 head, 웹캠 registry, `data/d1_fixed` 신규 블록 등록 데이터 및 Hand Landmarker를 검사한다. 폰용 자산만 준비되어 있으면 GUI에서 누락 경로를 표시한다. 필요 시 고급 설정에서 팀의 웹캠용 D1 폴더와 Hand 모델을 선택한다. 모델 로딩이나 추론 성능을 사전 검사가 보장하지 않는다.

## 장비 없이 검사

```cmd
python -m py_compile app_live_integrated.py live_setup.py
python app_live_integrated.py --help
set "PYTHONPATH=%CD%\src"
python -m pytest -q tests/test_live_setup.py tests/test_live_launcher.py tests/test_live_preflight.py tests/test_live_config.py tests/test_layer_calibration.py tests/test_live_runtime_config.py tests/test_runtime_hand_gate.py tests/test_d1_paths.py tests/test_railway_registry.py
```

테스트의 카메라 영상과 보정값은 합성/모의 입력이다. 실제 카메라를 열거나 실제 조립을 승인하지 않는다. GUI 렌더링, 실측 마법사 및 실제 조립은 Windows 장비에서 별도 확인한다.

## Git에 포함할 코드

`app_live_integrated.py`, `live_setup.py`, `tests/test_live_setup.py`, `docs/live_integrated_quickstart.md`만 이번 변경 범위. 로컬 실측 `live.yaml`과 백업, 데이터, 가중치, 영상, 실행 로그는 무분별하게 커밋하지 않는다. 이전 라이브 앱은 삭제하지 않고 실험 이력으로 유지한다.

갤러리 UI 후속 변경: `live_setup.py`, `mobile_web/app.js`, `mobile_web/index.html`, `tests/test_live_setup.py` 및 이 문서. 보정/판정 로직은 변경하지 않는다.
