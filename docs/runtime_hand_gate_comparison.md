# Runtime Hand Gate Comparison

## Protocol

- Six existing D2 test sessions, repetition 04.
- 39 eligible ground-truth events.
- Identical TOP frames, hand detections and motion inputs.
- Frozen runtime settle and causal v4 implementations.
- Existing Exp1 GT matching evaluator.
- Source commit: f822054f6998b27d0eb07c5a88744584a76fee2d
- Script SHA256: dc1f5a22576c038cd7d28901bf80b09e463dd05c5b4257ef3872e3f4d21b5034

## Results

| Metric | Runtime settle | Runtime v4 |
|---|---:|---:|
| Matched events | 30/39 | 36/39 |
| Recall | 76.92% | 92.31% |
| Missed events | 9 | 3 |
| Unmatched requests | 1 | 1 |
| Early requests | 0 | 0 |
| Mean matched delay | 515.5 ms | 410.2 ms |

Recall improvement: 15.38 percentage points.
Mean matched delay reduction: 20.43%.

## Per-session results

| Session | Method | GT | Matched | Missed | Unmatched |
|---|---|---:|---:|---:|---:|
| D01_P1_04 | runtime_settle | 4 | 4 | 0 | 0 |
| D01_P1_04 | runtime_v4 | 4 | 4 | 0 | 0 |
| D01_P2_04 | runtime_settle | 5 | 3 | 2 | 0 |
| D01_P2_04 | runtime_v4 | 5 | 3 | 2 | 0 |
| D01_P3_04 | runtime_settle | 10 | 5 | 5 | 0 |
| D01_P3_04 | runtime_v4 | 10 | 10 | 0 | 0 |
| D02_P1_04 | runtime_settle | 5 | 5 | 0 | 0 |
| D02_P1_04 | runtime_v4 | 5 | 5 | 0 | 0 |
| D02_P2_04 | runtime_settle | 6 | 5 | 1 | 1 |
| D02_P2_04 | runtime_v4 | 6 | 6 | 0 | 1 |
| D02_P3_04 | runtime_settle | 9 | 8 | 1 | 0 |
| D02_P3_04 | runtime_v4 | 9 | 8 | 1 | 0 |

## Limitations and decision

- TOP-only diagnostic evaluation, not dual-camera live validation.
- Gate-level timing, not assembly correctness accuracy.
- Existing test set reused; not a new independent holdout.
- Three videos decoded one fewer frame than metadata.
- GT duration checks passed; missing-frame cause unverified.
- Delay averages use each method's matched events.
- No claim of measured live processing latency.
- Runtime settle remains the default.
- v4 is a promising candidate for final live validation.

Regression: 340 passed, one deprecation warning.

Evidence: results/exp1/runtime_gate_comparison/
