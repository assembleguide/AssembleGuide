# Final Assembly Validation Protocol

## Final session scope (2026-12-11 meeting)

- Required webcam sessions: D01 Normal, D02 Normal,
  D01 Error, D02 Error and D06 Normal.
- D06 contains seven steps and supports layers 1 and 2 only.
- D03-D05 are excluded from the final capture scope.
- R2x2C is a new same-color, same-size part.
- Register R2x2C from reference images without head retraining.
- Keep registration images separate from final test images.
- Verify the final D06 design and registry before evaluation.
- Planned total: 29 correct and 5 incorrect events (34 total).
- Actual event counts must be established from recordings.
- D06 rotations remain pending until D06.json is available.
- Primary evaluation must not use confirm or skip.
- Recorded-video replay is the agreed demonstration mode.
- Demonstration runs and independent evaluation runs must
  remain distinguishable.
- Final runtime hand gate and matching window must be agreed
  before inspecting final test predictions.

## Before testing

- Freeze the code commit, model, registry and configuration.
- Record model and registry hashes.
- Confirm an empty board at the beginning.
- Use measured calibration for live cameras.
- Keep development and independent test sessions separate.

## Independent ground truth

Use assembly_gt_template.csv.

Record physical events independently of system predictions.
Do not copy predicted values into ground truth.

Include correct placement, wrong block, wrong position,
wrong rotation and wrong layer scenarios.

Record actual physical step and event timestamps.
A system request ID is not a physical step ID.
Record retries and corrections as separate events.

## Evaluation

Match predictions to physical events by session and time.
Freeze the matching rule before inspecting test predictions.
Report unmatched events and unmatched requests separately.

Report:
- Automatic verdict accuracy
- Correct placement acceptance rate
- Incorrect placement detection rate
- Incorrect placement acceptance rate
- UNKNOWN and missed-event rates
- Operator confirmations and skips
- Independently verified final assembly completion

Do not treat system progress as independent accuracy.
Do not count repeated warnings as independent mistakes.
Do not exclude UNKNOWN from the primary denominator.

## Existing diagnostic evidence

Legacy webcam replay:
- D01: 1/5 accepted, 3 UNKNOWN, 1 wrong verdict.
- D02: 1/6 accepted, 4 UNKNOWN, 1 wrong verdict.

Local CPU backbone smoke test:
- ResNet18: 512 dimensions, 54.65 ms mean.
- DINOv2 ViT-S/14: 384 dimensions, 153.02 ms mean.
- Five timed synthetic-input inferences per backbone.
- These are not end-to-end latency measurements.

## Remaining blockers

- Final webcam recognition head.
- Device-specific registries.
- Complete registration datasets.
- Measured live camera calibration.
- Independent assembly correctness labels.
- Railway Linux container and WebSocket inference validation.

No independent end-to-end accuracy is claimed.

## Automated E2E evaluator

Run from the repository root with PYTHONPATH=src.

    python scripts/evaluate_assembly_e2e.py --gt GT.csv --run RUN_DIR --session SESSION_ID --output OUTPUT_DIR

Inputs:
- Independently annotated, reviewer-confirmed assembly GT.
- step_verdicts.csv and realtime_summary.json.
- Operator-confirmed correspondence between GT and run.

Outputs:
- summary.json
- event_details.csv
- unmatched_requests.csv

Matching:
- First unused request within 1.5 seconds after hand exit.
- Requests at or after the next hand entry cannot match.
- One request per physical event.
- Missed and UNKNOWN events remain in the accuracy denominator.
- WRONG_ROTATION is normalized to WRONG_ORIENTATION.
- Manual actions do not count as automatic successes.
- Matched manual wrong acceptance is reported separately.
- Input file SHA256 hashes are recorded.

Limitations:
- Matching window requires team approval before final evaluation.
- Session correspondence is operator-supplied, not independently verified.
- Reviewer confirmation alone does not establish reviewer independence.
- Verdict-level accuracy is not separate block, position, rotation,
  or layer accuracy.
- Unmatched requests and subsequent retries require separate review.
- Combined wrong acceptance covers matched requests only.
- Final physical-board completion requires independent inspection.
- Synthetic tests are software validation, not experimental accuracy.
