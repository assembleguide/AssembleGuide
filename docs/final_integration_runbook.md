# Final Integration Runbook

## 1. Environment

    cd "$HOME\Desktop\AssembleGuide_team_check"
    & "C:\venvs\assembleguide\Scripts\Activate.ps1"
    $env:PYTHONPATH = "$PWD\src"
    git status -sb

## 2. Install final assets

Place team-provided files in Desktop/AssembleGuide_final_assets.

    python scripts/install_final_assets.py --source "$HOME\Desktop\AssembleGuide_final_assets"

Resolve missing files and conflicts before applying.

    python scripts/install_final_assets.py --source "$HOME\Desktop\AssembleGuide_final_assets" --apply

Do not overwrite existing datasets without a backup.

## 3. Final webcam replay

    & .\scripts\run_final_webcam_replay.ps1

Inspect both recordings and confirm empty initial boards.
Only then execute:

    & .\scripts\run_final_webcam_replay.ps1 -Run

Results: runs/final_validation/

Inspect runtime errors, accepted steps, UNKNOWN,
wrong verdicts and operator actions.
Execution completion is not independent accuracy.

## 4. Physical camera setup

Connect both cameras and secure their positions.

    python -c "from live_camera_setup import scan_cameras; print(scan_cameras())"

Identify actual TOP and SIDE camera indices.
Measure calibration on the physical setup.

Template: configs/calibration/live.example.yaml
Target: configs/calibration/live.yaml

Do not reuse unmeasured calibration values.

    python app_live_integrated.py --help

Run check-only using actual camera indices,
measured calibration and the local hand model.
Proceed to live execution after successful checks.

## 5. Independent evaluation

Use:
- docs/evaluation/assembly_gt_template.csv
- docs/evaluation/final_validation_protocol.md

Freeze code, assets and evaluation rules.
Record correct placements and intentional errors.
Verify final assembly independently.

## 6. Railway local preflight

    $env:ASSEMBLEGUIDE_ASSET_DIR = "$HOME\Desktop\AssembleGuide_final_assets"
    python scripts/railway_start.py --check-only

The deployment package also requires:
models/hand_landmarker.task

## 7. Local server

Terminal A:

    $env:PORT = "8000"
    python scripts/railway_start.py

Terminal B:

    python scripts/railway_smoke.py --help
    python scripts/ws_replay.py --help

Run HTTP smoke checks and phone video replay.
Confirm an empty initial board before replay.

WebSocket endpoint:
ws://127.0.0.1:8000/ws/frames

Verify session, ready, verdict and done messages.
Inspect server errors and client logs.

## 8. Railway deployment

Coordinate with the server owner.

Deployment files:
- Dockerfile
- railway.toml
- requirements-railway.txt
- .dockerignore
- scripts/railway_start.py

Environment:
- PORT: supplied by Railway
- ASSEMBLEGUIDE_ASSET_DIR: provisioned Linux asset directory

Health endpoint: /health

Provision runtime assets before starting.
Do not expose an unauthenticated service publicly.

Linux dependencies, Docker build, memory usage,
remote provisioning and WebSocket inference
remain unverified.

## 9. Git integration

Fetch latest team branches.
Review changes and agree on the PR base.
Run regression tests after new integration.
Do not force-push or commit videos and weights.
Push and merge only after team agreement.

## 10. Submission evidence

- Code commit and asset hashes
- Final D01/D02 replay summaries
- Measured live calibration
- Independent assembly evaluation
- Demo recording
- Railway HTTP and WebSocket verification
- Updated report, presentation and Notion

## 11. Final meeting execution order

1. Agree on the final integration branch and freeze assets.
2. Install final assets using dry-run before apply.
3. Run the full regression suite.
4. Inspect and execute D01/D02 webcam replay.
5. Connect and measure physical TOP/SIDE cameras.
6. Run the integrated live launcher in check-only mode.
7. Execute required independent assembly sessions.
8. Review GT, predictions and final physical completion.
9. Verify local phone server and actual WebSocket inference.
10. Validate Linux container and Railway deployment.
11. Update report, presentation and submission evidence.

Required capture plan:
- docs/evaluation/final_session_plan.csv
- docs/evaluation/final_capture_checklist.md

Four required sessions contain 27 planned events:
22 correct placements and five intentional errors.
D03 is optional and adds eight planned events.

Planned events are not collected ground truth.
Confirm physical feasibility before capture.
Record additional removals and retries separately.

Runtime settle remains the default.
Use v4 as a separate validation candidate.

Replay client timeout options:
- --ready-timeout
- --done-timeout
- --send-timeout

Client logs are preserved on failures and timeouts.

For confirmed independent GT:

    python scripts/evaluate_assembly_e2e.py --help

The evaluator matches the first eligible request per event.
Review subsequent requests and incorrect advances separately.
Independent final physical completion requires separate review.

Do not treat successful execution as successful assembly.
