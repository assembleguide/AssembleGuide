# D integration — webcam-independent preparation

Keep the existing `feat/live-camera` branch. Copy these files into the repository root, replacing only `app_realtime_live.py` and `live_camera_setup.py` from the earlier live setup. Existing `live_camera.py`, HD renderer, team models, configuration and server are still required. No measured calibration is invented, and the public user launcher stays live-only.

## Self-tests

```cmd
set "PYTHONPATH=%CD%\src"
python app_realtime_live.py --self-test
python check_d02_integration.py --self-test
```

## D02 recording diagnostic (developer only)

Use matching normal D02_P1_01 recordings. This is not the final live system, nor a repeated backbone/training experiment. First inspect the recording-specific synchronization; do not reuse the D01 offset. The provisional D2 calibration and D02 TOP motion ROI (347,206,746,1009, from the existing hand experiment script) must be checked against the actual recording. After inspecting the contact sheet, set `D02_OFFSET` to the estimated SIDE local time minus TOP local time in seconds. Use `--inspect-start`, and proceed with `--confirm-empty-start` only after actually confirming both views are empty. D02 supports up to six steps. Overlap, occlusion, height estimation and the conservative reverse/residual-change guard can produce UNKNOWN; do not bypass them or substitute the expected layer. Save `frame_votes.csv`, `step_verdicts.csv`, `realtime_summary.json`, `performance.json`. No D02 video or full team source was available in this development runtime; actual D02 inference is untested here.

## Local experiment logs

Live launcher adds anonymized participant ID and optional deferred upload. The active capture loop does not call the API. `experiment_events.csv`, `experiment_result.json`, and `api_pending.json` are saved locally. The wall clock starts after confirmed empty board and fresh-frame check; it ends when the session exits (includes pauses, flagged). For a matched final step the clock freezes at that decision before camera shutdown or upload. Time to decision is from a judge request to the decision, not from actual hand removal. Error episodes count one or more system WRONG/MULTIPLE verdicts at the same unresolved step; UNKNOWN is separate. Correction duration is first detected wrong verdict to accepted step. Unresolved episodes are not treated as zero time. Result dialog shows diagnostic completion only; final-board correctness needs an independent observer. On stop/error the partial result is saved. Existing raw logs remain. To check the new result dialog on Windows without cameras: `python experiment_log.py --mock-result runs\result_ui_mock_01`. Synthetic data are clearly marked and must not be used as study results.

## Server test

Use a separate database; never mix synthetic records with user study data.

Terminal 1:
```cmd
set "ASSEMBLEGUIDE_DB=data\assembleguide_live_mock.sqlite3"
python -m uvicorn server.main:app --host 127.0.0.1 --port 8001
```
Terminal 2:
```cmd
python experiment_api.py --mock --output runs\live_api_mock_01
```
Expected `READBACK OK: 4 events; all pending`. New output directory for each run. For live session upload after capture: check optional upload on start, or use `python experiment_api.py --output runs\live\SESSION_DIR`. Receipt prevents blind duplicate upload; if a request timed out, inspect the server and receipt before retry. API remains compatible with old pending event schema; experiment summaries stay local, not written as final user-study truth. If upload fails, local files remain available.

## Tomorrow's study protocol

Agree on start/end definition for both paper and AR. Record anonymized participant, design, mode, order, elapsed time, true errors, final correctness and any interruptions with independent observer; use `observer_trial_template.csv`. Counterbalance condition order and consider learning effects. System warnings are not ground truth. Do not count simulated/mock or paused/failed runs as formal user trials. Aggregate completion rate only after independent review across trials. Hardware sync, measured calibration, D02 actual inference and target Windows result dialog must still be tested.
