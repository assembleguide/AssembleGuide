# Final Evaluation Evidence

## 1. Experiment 3: SIDE Layer Estimation

GT-reviewed retrospective evaluation.

- Total labeled steps: 130
- Reviewed valid steps: 118
- Excluded steps: 12
- Development steps: 36
- Retrospective test steps: 82
- Independent blind test steps: 0

| Method | All reviewed | Retrospective test |
|---|---:|---:|
| Baseline | 82/118 (69.49%) | 58/82 (70.73%) |
| Color | 89/118 (75.42%) | 62/82 (75.61%) |
| Position | 101/118 (85.59%) | 75/82 (91.46%) |
| Combined | 116/118 (98.31%) | 82/82 (100%) |
| Auto calibration | 118/118 (100%) | 82/82 (100%) |

Baseline to auto calibration:
- All reviewed: +30.51 percentage points
- Retrospective test: +29.27 percentage points

Limitations:
- AI-assisted GT review
- Selected step pairs
- Retrospective evaluation
- Not independent end-to-end accuracy
- No improvement over Combined on retrospective test

## 2. Webcam Layer Integration

Development sample evaluation.

| Design | Before | After |
|---|---:|---:|
| D01 | 25/25 | 25/25 |
| D02 | 20/30 | 30/30 |
| Combined | 45/55 | 55/55 |

Combined improvement: +18.18 percentage points.

Negative samples:
- Total: 40
- False positives: 0

The fallback threshold was set to 30 mm2 for webcam.
The D2 fallback remains disabled.

These are development results, not blind test results.

## 3. SIDE Initializer Stress Test

| Scenario | Successful | Total | Rate |
|---|---:|---:|---:|
| Empty | 305 | 305 | 100% |
| Stack | 429 | 500 | 85.80% |
| Wave | 75 | 79 | 94.94% |
| Total | 809 | 884 | 91.52% |

Rejected frames: 75

Initializer success is not layer estimation accuracy.
Rejected frames must remain visible in the report.

## 4. Legacy Full Replay

| Metric | D01 | D02 |
|---|---:|---:|
| Frame pairs | 515 | 688 |
| Decision requests | 5 | 6 |
| Valid layer outputs | 25/25 | 30/30 |
| Accepted steps | 1/5 | 1/6 |
| Retry holds | 4 | 5 |
| Processing pairs/s | 8.13 | 8.33 |

Both runs used legacy recognition assets.
Neither run completed the full assembly.

Recognition errors and UNKNOWN verdicts remain.
Valid layer outputs do not imply correct assembly.

## 5. CPU Backbone Benchmark

Windows CPU, two threads, synthetic inputs.

| Backbone | Mean inference | Parameter size |
|---|---:|---:|
| ResNet18 | 54.65 ms | 42.64 MiB |
| DINOv2 ViT-S/14 | 153.02 ms | 84.14 MiB |

Five measured inferences per backbone.

These are backbone-only measurements.
They are not end-to-end latency or Railway benchmarks.

## 6. Software Integration

- Latest integrated dev: 4a6623b
- Integration merge: 72caeaa
- Regression tests at integration merge: 308 passed
- Live camera pipeline integrated locally
- Railway deployment candidate prepared
- Final asset installer prepared
- Final webcam replay runner prepared
- Independent evaluation protocol prepared
- Final integration runbook prepared

Physical live execution remains unverified.
Final recognition asset compatibility remains unverified.
Railway deployment remains unverified.

## 7. Remaining Blockers

- Final webcam ResNet18 head
- Device-specific registries
- Complete registration datasets
- Physical TOP and SIDE cameras
- Measured live calibration
- Independent assembly ground truth
- Final model replay and live validation
- Team-approved remote integration
- Actual Railway deployment

## 8. Evidence References

- docs/exp3_layer_evaluation.md
- results/exp3_layer/
- docs/webcam_initializer_stress.md
- results/webcam_calibration/
- docs/final_side_integration.md
- results/final_integration/
- docs/railway_deployment.md
- docs/evaluation/final_validation_protocol.md
- docs/final_integration_runbook.md

Do not report retrospective layer accuracy as
independent full-system assembly accuracy.

## 9. Latest Integration Verification

This section supersedes the historical software status
in Section 6.

- Integrated dev: 175ed02
- Integration branch: test/team-integration
- Tested code commit: 5b8eea9
- Full regression: 386 passed
- Ruff undefined-name checks: PASS
- WebSocket protocol tests: PASS with mocked inference
- Localhost replay transport tests: PASS
- Asset installation tests: PASS with synthetic files
- Final capture plan: prepared, not executed

### Runtime hand gate diagnostic

| Metric | Settle | v4 |
|---|---:|---:|
| Eligible events | 39 | 39 |
| Matched events | 30 | 36 |
| Recall | 76.92% | 92.31% |
| Missed events | 9 | 3 |
| Unmatched requests | 1 | 1 |
| Early requests | 0 | 0 |
| Mean matched delay | 515.5 ms | 410.2 ms |

Recall gain: +15.38 percentage points.

This is a TOP-only diagnostic on existing test recordings.
The matched event subsets differ between methods.
It is not independent assembly accuracy or live latency.
Runtime settle remains the default.

### Reporting boundaries

- Exp3: 118 reviewed selected pairs, 12 excluded.
- Auto calibration: 118/118 overall.
- Combined and auto calibration: both 82/82 retrospectively.
- Independent blind Exp3 samples: zero.
- Webcam development samples: 45/55 to 55/55.
- Initializer stress: 809/884 successful.
- Legacy replay: D01 1/5 and D02 1/6 accepted steps.
- Final model replay: pending.
- Independent full assembly evaluation: pending.
- Actual dual-camera live validation: pending.
- Linux container and Railway deployment: pending.

Software test counts are not model accuracy measurements.

Evidence:
- results/exp1/runtime_gate_comparison/aggregate.csv
- results/exp3_layer/step_layer_summary.csv
- docs/evaluation/final_session_plan.csv
- docs/evaluation/final_capture_checklist.md

## 10. Final Integration Status (2026-12-11)

This section supersedes outdated pending statuses in earlier sections.
Historical experiment and software test records are retained.

### Verified software and assets

- Integrated dev: 175ed02.
- Integration branch: test/team-integration.
- Full regression at db221da: 428 passed, 1 warning.
- D06 evaluation plan committed and pushed at 07c8206.
- Hugging Face model revision: 381f366e9ca8b1d9e99bb766ddb503c8fe5aa0ea.
- Final ResNet18 and DINOv2 heads downloaded and hash-verified.
- Webcam and phone base registries downloaded and hash-verified.
- Both base registries contain six standard block classes.
- Actual CPU model initialization and inference smoke checks passed for both profiles.
- Phone slope registration smoke check passed using existing local crops.
- Recognition mistakes observed during smoke checks are not independent accuracy measurements.
- Targeted regression after asset installation: 36 passed, 1 warning.

### Exp3 result verification

- 130 GT rows, 118 confirmed and 12 excluded.
- 590 unique detailed predictions.
- 45 primary summary rows cross-checked with zero mismatches.
- 15 visually_confirmed rows match overall sample counts and accuracy.
- Original experiment results unchanged.
- Independent blind Exp3 samples: zero.

### Final evaluation scope

- Four new webcam sessions: D01/D02 normal and error.
- D06 normal session replaces D03-D05.
- Only layers 1 and 2 are in scope.
- 34 planned events: 29 correct and 5 error events.
- Actual event counts depend on observed retries and placements.
- R2x2C registration and final recognition assets remain pending.
- Recorded replay demo is separate from independent evaluation.

### Remaining blockers

- Final crop repository access: authenticated account receives HTTP 404.
- Complete final registration datasets and R2x2C assets.
- Final D06 design file and new recordings.
- Independent assembly GT and final E2E evaluation.
- Final webcam replay with complete assets.
- Physical dual-camera validation remains unverified.
- Team-approved integration PR to dev.
- Server setup by the responsible teammate.
- Actual Railway deployment and remote smoke checks.

No final full-system accuracy or deployment success is claimed.
