# Final Capture Checklist

## Before capture

- Freeze code commit, models, registry and configuration.
- Record SHA256 hashes.
- Measure actual TOP and SIDE calibration.
- Confirm camera rotation, resolution and empty board.
- Agree on the evaluation window before viewing predictions.
- Use settle as the default runtime hand gate.
- Assign a participant and an independent reviewer.
- Check that every planned error is physically feasible.

## Required sessions

- FINAL_D01_NORMAL: five correct placements.
- FINAL_D02_NORMAL: six correct placements.
- FINAL_D01_ERROR: block, position and orientation errors.
- FINAL_D02_ERROR: layer errors.

- FINAL_D06_NORMAL: seven correct placements, including R2x2C.
- D06 replaces the previously optional D03 session.
- Only layers 1 and 2 are supported.
- Confirm D06.json and R2x2C registration before evaluation.

## During capture

- Start every session with an empty board.
- Record TOP and SIDE continuously.
- Preserve original recordings.
- Introduce only one intended error at a time.
- Hold the board still after removing hands.
- Correct each error before the next planned step.
- Record removals, retries and unexpected events separately.
- Record actual physical events, not predicted verdicts.
- Do not use operator confirmation or skip in the primary test.
- Stop and document unsafe or incorrect automatic advancement.

## Ground truth

- Use assembly_gt_template.csv.
- Use the recording time origin consistently.
- Fill actual and expected block, x, y, rotation and layer.
- Record actual hand entry and exit timestamps.
- Record reviewer and review status.
- Do not copy predictions into ground truth.
- Planned events are not confirmed ground truth.
- Independently inspect the final physical assembly.

## After capture

- Preserve raw videos and run outputs.
- Check runtime_error and stop_reason.
- Review missed and unmatched requests.
- Report manual actions separately.
- Evaluate confirmed GT with evaluate_assembly_e2e.py.
- Review unmatched retries and incorrect advances separately.
- Report independent final completion separately.
- Do not tune on the final test and report it as independent.
