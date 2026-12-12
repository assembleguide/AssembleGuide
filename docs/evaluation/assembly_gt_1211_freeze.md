# December 11 Assembly GT Freeze

## 1. Freeze status

- Date: 2026-12-11
- Status: REVIEWER_CONFIRMED
- Reviewer: Yang Sookyum
- Integration branch: test/team-integration
- Base commit: 2bb0350
- Total physical events: 47
- Sessions: 7
- Correct events: 39
- Wrong events: 8
- Final model performance: NOT_EVALUATED
- Team evaluation scope approval: PENDING

## 2. Frozen artifacts

- Draft: `docs/evaluation/assembly_gt_1211_draft.csv`
- Final: `docs/evaluation/assembly_gt_1211_final.csv`
- Draft SHA256: `7bd3b9a1f9d7c694ad930072e4054d1170e3f7d403fd5831372e3aaf8c98bd77`
- Final SHA256: `3d858dfbeb9d956089976388c9fefa9e85ae9e8ef391a486fcb70bdb4bf621af`

The original draft is preserved.
Only reviewer and review_status were changed.
All annotations and notes remain unchanged.

## 3. Verdict distribution

| Verdict | Count |
|---|---:|
| CORRECT | 39 |
| WRONG_BLOCK | 1 |
| WRONG_POSITION | 5 |
| MULTIPLE_ERRORS | 2 |
| Total | 47 |

## 4. Proposed evaluation scope

| Session | Events | Correct | Wrong | Scope |
|---|---:|---:|---:|---|
| D01_P1_05W | 5 | 5 | 0 | Primary |
| D01_P2_05W_2 | 8 | 5 | 3 | Primary |
| D01_P3_05W | 6 | 5 | 1 | Supplementary |
| D02_P1_05W | 6 | 6 | 0 | Primary |
| D02_P2_05W | 8 | 6 | 2 | Primary |
| D02_P3_05W | 7 | 6 | 1 | Supplementary |
| D06_P1_01W | 7 | 6 | 1 | Primary |

Primary: 34 events, 28 correct, 6 wrong.
Supplementary: 13 events, 11 correct, 2 wrong.

This scope is proposed and is not recorded
as a confirmed team decision.

## 5. Evaluation protocol

- Use independently reviewed physical-event GT.
- Do not tune the model using the frozen test GT.
- Default matching window: 1.5 seconds.
- Match the first unused request after hand-out
  and before the next hand-in.
- Include missed and unknown events in the
  automatic verdict accuracy denominator.
- Report exact verdict accuracy separately
  from binary wrong detection.
- Report first-attempt and all-attempt
  wrong acceptance separately.
- Manual confirm and skip are not automatic success.
- Primary automatic evaluation should avoid
  operator intervention.
- Record any unavoidable intervention separately.
- Review unattributed and boundary-crossing advances.
- Final assembly completion requires separate verification.

## 6. Timing limitations

- Full 1.5-second available windows: 17/47.
- Shorter available windows: 30/47.
- Correct events with shorter windows: 23/39.
- Wrong events with shorter windows: 7/8.
- All seven final-event video durations were checked.
- Available time does not prove visual stability.
- D01 has 19 events without explicit stable-state tags.
- Missing stability tags were not fabricated.
- D01_P3_05W_E02 has no independently
  confirmed stable scene.
- The evaluator matches request timestamps.
- A decision may finish after the next hand-in.
- Advance auditing detects boundary crossing
  when a step advance occurs.

## 7. Special cases

- Reposition and retry events remain in the GT.
- D06_P1_01W_E03 is an uncorrected position error.
- Actual position: (6, 1).
- Expected position: (7, 1).
- No visible correction before the next step.
- A targeted operator skip may be required.
- Manual skip was not visually verified.
- Manual advancement must not be reported
  as automatic success.

## 8. Exclusion policy

No events were excluded from the current 47-event GT.

The 12 historical exclusions belong to the
previous layer calibration evaluation and
must not be confused with this dataset.

Historical exclusion evidence:
`results/d2_calibration/full_comparison/excluded_gt.csv`

## 9. Validation evidence

- GT structure validation: PASS
- Unique event IDs: 47/47
- Timing review: 47/47
- Placement review: 47/47
- Source annotation comparison: PASS
- Expected design field comparison: PASS
- Verdict recomputation: PASS
- Evaluator session loading: 7/7 PASS
- Evaluator unit and CLI tests: 32/32 PASS
- Test execution time: 2.42 seconds
- Original draft preservation: PASS

These checks validate the GT and evaluator,
not the final model performance.

## 10. Change control

Do not silently overwrite the frozen GT.
Any subsequent correction must preserve
the original version, document the reason,
and generate a new SHA256 fingerprint.

## 11. Remaining work

- Confirm evaluation scope with the team.
- Obtain and verify final model and registry.
- Execute recorded-video E2E evaluation.
- Review all automatic and manual advances.
- Aggregate final quantitative metrics.
- Verify final assembly completion separately.
