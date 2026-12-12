# Track 1 웹캠 처리 속도 최적화 실험

- 담당: D (통합 및 실행 성능 검증)
- 실험일: 2026-12-11~12 (KST)
- 상태: 1차 녹화 영상 비교 완료 / 실제 웹캠 및 반복 측정 미완료
- 기준 실험 commit: `95a98904e534e4c7fab2687b134f2aeba4fa64c2` (settle/v4 원본 ZIP에서 확인). 후속 최적화 실행의 commit은 별도 기록되지 않음.

## 1. 목적 및 조건

손 판정 방식과 TOP/SIDE 손 인식 병렬 처리, 손 인식 입력 크기 제한이 전체 처리량 및 조립 판정에 미치는 영향을 비교한다. 모델 재학습, 가중치 변경, 판정 임계값 변경은 하지 않는다. `--hand-max-side`는 손 검출 입력에만 적용한다.

- 영상: `D01_P1_01W_TOP.mp4`, `D01_P1_01W_SIDE.mp4`, `D02_P1_01W_TOP.mp4`, `D02_P1_01W_SIDE.mp4` (각각 515 / 688 영상 쌍 처리)
- 장치: `webcam` / ResNet18 head `runs/heads/resnet18_webmix_r3_s0_261210_0426.pt` / registry `data/registry/base6_resnet18_webcam.npz` / 신규 블록 `data/d1_fixed`
- 손 모델: `C:/AssembleGuide_data/models/hand_landmarker.task`
- 보정: `configs/calibration/webcam.yaml`, side offset 0 s, max skew 40 ms, plate surface z 0 mm
- 공통: preview off, stride 5, AR 2D, 자동 confirm/skip 미사용. 초기 빈 조립판 확인 플래그 사용. 물리적 동기화 검증은 미완료.
- settle 안정 기준: quiet_s 0.41, quiet_frames 5, max_gap_s 0.15. v4는 별도 손 판정 방식 비교군.
- Windows Anaconda `assemble` 환경. PC CPU/GPU 사양, 온도 및 부하 미기록.

| 조건 | 손 판정 | 병렬 | 손 입력 긴 변 제한 |
|---|---|---|---|
| baseline | settle | OFF | 0 (원본) |
| hand_v4 | v4 | OFF | 0 |
| parallel | settle | ON | 0 |
| resize640 | settle | OFF | 640px |
| parallel_resize640 | settle | ON | 640px |

## 2. 측정 결과

| 조건 | D01 FPS | D02 FPS | 통합 FPS | 기준 대비 | D01 진행 | D02 진행 |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 7.84 | 8.86 | 8.40 | +0.0% | 4/5 | 3/6 |
| hand_v4 | 4.47 | 4.55 | 4.52 | -46.2% | 2/5 | 3/6 |
| parallel | 7.15 | 7.36 | 7.26 | -13.5% | 4/5 | 3/6 |
| resize640 | 4.65 | 9.14 | 6.47 | -23.0% | 4/5 | 3/6 |
| parallel_resize640 | 11.75 | 7.85 | 9.15 | +9.0% | 4/5 | 3/6 |

통합 FPS = 두 영상의 처리 쌍 합계 / 두 실행의 wall time 합계 (FPS 단순 평균 아님). 모든 10개 정상 실행은 EOF, runtime error 없음. 진행률은 simulated_accepted_steps / total_steps로 독립 정확도가 아니다. 원자료 요약: [webcam_optimization.csv](results/webcam_optimization.csv).

settle 및 세 최적화 조건의 통과 단계와 판정 집계는 동일했다: D01 4/5 (WRONG_BLOCK 1회), D02 3/6 (UNKNOWN 2회, WRONG_BLOCK 1회). v4는 D01 2/5, D02 3/6. D01 복합 최적화의 개별 판정 순서 전체는 공유된 요약만으로 검증하지 않았다. 실제 정답 영상 라벨과 비교한 정확도는 미평가이며 오조립인지 오인식인지 단정할 수 없다.

## 3. 병목 분석 (D01 복합 최적화 1회)

| 항목 | 총 시간 (s) | 호출당 평균 (ms) | 전체 시간 비중 |
|---|---:|---:|---:|
| hand_pair_parallel | 25.424 | 49.367 | 58.0% |
| change_guard | 5.821 | 232.848 | 13.3% |
| geometry | 4.698 | 187.901 | 10.7% |
| video_decode_pair | 3.102 | 6.012 | 7.1% |
| fewshot | 1.536 | 61.442 | 3.5% |
| 기타 | 3.246 | — | 7.4% |

전체 wall time 43.825 s. 손 검출이 가장 큰 비중을 차지하나 병렬/리사이징의 실제 효과는 영상과 실행 환경에 따라 달랐다. CPU 경합, 리사이징 비용 등의 원인은 가설이며 확인하지 않았다.

## 4. 결론 및 적용 방침

- 복합 최적화는 D01에서 약 49.8% 향상, D02에서 약 11.4% 저하, 통합 약 9.0% 향상. 가장 높은 1차 통합 처리량을 기록했지만 일관된 개선은 아니다.
- 기존 기본 설정(settle, 병렬 OFF, 원본 해상도)을 유지하고 복합 옵션은 후보로 보존한다.
- 실제 실행마다 환경 부하가 달라질 수 있으며 UI/디코딩 등 전체 실행 비용이 포함된다. 실제 웹캠 FPS, 순수 추론 지연 또는 독립 정확도와 동일하지 않다.
- 후속: 조건당 최소 3회 교차 반복, 동일 하드웨어/부하 관리, 중앙값과 변동폭, 판정 시퀀스 비교, 실제 웹캠 검증. 모바일 WebSocket/E2E 검증은 별도 범위다.

## 5. 재현 방법 (Windows CMD / Anaconda Prompt)

레포 루트에서 실행한다. 영상 및 모델은 Git에 넣지 않고 팀 공유 자산을 사용한다. 실제 빈 조립판 시작을 확인한 경우에만 `--confirm-empty-start`를 지정한다.

```cmd
conda activate assemble
set "PYTHONPATH=%CD%\src"
python scripts\run_webcam_optimization.py --help
python scripts\run_webcam_optimization.py --confirm-empty-start --modes baseline parallel_resize640 --repeat 3
```

전체 조건 1회씩 비교:

```cmd
python scripts\run_webcam_optimization.py --confirm-empty-start
```

재현 스크립트는 실행 전 파일/가중치 해시를 확인하고 새 결과 디렉터리를 생성한다. 각 실행 로그, `realtime_summary.json`, `comparison.csv`를 저장한다. 재현 스크립트 자체는 작성 시 문법 검사만 수행했으며 Windows 실제 모델 실행은 아직 검증하지 않았다.

## 6. 자료 출처

기준 및 v4: `final_replay_compare.zip` 내 원본 결과 및 asset hashes. 병렬/축소/복합: 공유된 터미널 로그 및 D01 복합 performance.json 출력. 실패한 명령어(ResNet 가중치를 손 모델 옵션에 전달, 기존 결과 경로 중복)는 정상 실험 집계에서 제외했다. 원본 영상/개인 절대 경로/대용량 모델은 문서에 포함하지 않는다.
