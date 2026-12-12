# Railway Deployment Preparation

## Status

- Integration commit: 48281fa
- Branch: feat/final-side-integration
- Local HTTP health check: PASS (200)
- WebSocket router registration: PASS
- Full WebSocket inference: NOT VERIFIED
- Linux container build: NOT VERIFIED
- Railway deployment: NOT STARTED

## Server Startup

Run from the repository root.

    python -m pip install -r requirements.txt
    python -m pip install -e .
    python -m uvicorn server.main:app --host 0.0.0.0 --port $PORT

The existing requirements file is for local development.
A separate CPU-only Linux runtime dependency file should
be validated before production deployment.

## API

- GET /health
- /sessions
- /sessions/{id}/steps
- WebSocket /ws/frames?design=D01&device=phone

The WebSocket accepts binary JPEG frames and returns JSON.
The current stream endpoint supports TOP-only devices.

## Required Phone Runtime Assets

- runs/heads/dinov2_vits14_joint_strict_s0_261204_0737.pt
- data/registry/base6_dinov2_vits14_phone.npz
- data/d1 registration crops
- ~/.cache/assembleguide/hand_landmarker.task
- DINOv2 backbone weights
- configs/device_phone.yaml
- configs/calibration/d2.yaml
- designs and board configuration

The legacy head is available on Hugging Face.
The phone-specific registry was not found there.
Registration crops and hand model are not tracked by Git.

## Webcam Track

The current WebSocket endpoint does not support dual-camera
webcam streaming.

Local webcam inference additionally requires:

- runs/heads/resnet18_webmix_r3_s0_261210_0426.pt
- data/registry/base6_resnet18_webcam.npz
- data/d1_fixed
- data/d1_fixed_base (registry preparation)

These assets remain pending from the recognition owner.

## Deployment Checklist

- [x] Server import
- [x] HTTP health check
- [x] WebSocket route registration
- [x] Identify runtime assets
- [ ] Confirm final server branch with team
- [ ] Prepare Linux CPU-only dependencies
- [ ] Verify model downloads and cache paths
- [ ] Prepare phone registry and registration assets
- [ ] Validate OpenCV and MediaPipe Linux compatibility
- [ ] Check GUI dependencies in headless execution
- [ ] Build and test container
- [ ] Verify full WebSocket inference locally
- [ ] Measure memory, CPU usage and latency
- [ ] Configure persistent storage if required
- [ ] Review authentication and resource limits
- [ ] Confirm Railway plan and costs
- [ ] Deploy after team approval
- [ ] Verify HTTPS and WSS endpoints

## Environment

- PORT: provided by hosting environment
- ASSEMBLEGUIDE_DB: SQLite database path
- HF_HOME: optional model cache location
- HF_TOKEN: only if private assets require authentication

SQLite and stream output persistence must be configured
if results need to survive container replacement.

## Limitations

The phone calibration is provisional.
Health endpoint success does not establish inference readiness.
Local Windows dependency versions are not a validated Linux lockfile.
No public deployment URL or hosting cost has been confirmed.

## Deployment Package Update

Prepared on the temporary team integration branch.

### Prepared files

- Dockerfile: Python 3.11 Linux CPU runtime.
- requirements-railway.txt: server dependencies.
- .dockerignore: excludes datasets, runs and local secrets.
- railway.toml: Docker build and HTTP health check.
- scripts/railway_start.py: asset presence check and startup.
- scripts/railway_smoke.py: HTTP endpoint verification.

### Local verification

- Railway TOML parsing: PASS.
- Local HTTP endpoint checks: PASS.
- Windows temporary log cleanup: FAILED (file lock).
- Asset presence validation logic: PASS.
- Actual model loading: NOT VERIFIED.
- Linux dependency installation: NOT VERIFIED.
- Docker image build: NOT VERIFIED.
- Full WebSocket inference: NOT VERIFIED.
- Railway deployment: NOT STARTED.

### Runtime asset provisioning

Set ASSEMBLEGUIDE_ASSET_DIR to a directory containing:

    runs/heads/<configured-phone-head>.pt
    data/registry/<configured-phone-registry>.npz
    data/d1/<registration-crops>
    models/hand_landmarker.task

The startup script copies missing assets to their runtime paths.
The asset directory must be provisioned separately.
No model weights or datasets are included in the Docker image.

DINOv2 backbone weights require network access or a prepared
Torch Hub cache. The startup check does not validate model
contents, backbone availability or inference readiness.

### Deployment procedure

1. Confirm the final server branch with the team.
2. Apply the six deployment configuration files.
3. Provision the required runtime assets.
4. Configure PORT and optional persistent SQLite storage.
5. Build and start the Docker image on Railway.
6. Verify /health and run railway_smoke.py against the URL.
7. Run scripts/ws_replay.py using an approved test video.
8. Verify actual phone UI HTTPS/WSS connectivity.

For HTTP verification:

    python scripts/railway_smoke.py https://<deployment-domain>

For asset presence verification:

    python scripts/railway_start.py --check-only

### Remaining blockers

- Final server integration and team approval.
- Phone-specific registry and runtime asset delivery.
- Linux CPU dependency compatibility.
- Docker build and resource usage verification.
- WebSocket inference and actual mobile UI integration.
- Authentication and resource limits before public exposure.

This package is a deployment candidate, not a verified
production deployment.

## Latest Integration Verification

Tested code commit: 5b8eea9
Full regression: 386 passed.

Verified locally:
- HTTP health and API endpoints.
- WebSocket session and ready messages.
- JPEG decoding and frame delivery.
- Mock verdict and done messages.
- Invalid JPEG and aspect-ratio handling.
- Worker error and disconnect handling.
- Localhost replay transport.
- Replay timeout and failure log preservation.
- Registration metadata and image-path preflight.
- Synthetic asset installation and conflict protection.

Not verified:
- Actual recognition model inference over WebSocket.
- Actual mobile UI integration.
- Final phone registry compatibility.
- Linux dependency installation.
- Docker image build and runtime memory usage.
- Remote asset provisioning.
- Railway deployment and HTTPS/WSS connectivity.

The local Windows environment has no Docker Desktop.
WSL is not operational in the inspected environment.
The deployment package remains a candidate.

Use a team-approved Linux or Docker-capable environment
for container validation. Do not expose an unauthenticated
service publicly.
