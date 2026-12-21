# HumanEvalFix (Python): qwen3:8b

Run `v2-single-replace`, 30 tasks, edit tool: `replace`, strategy: `single`.

| Metric | Value |
|---|---|
| **Pass@1 (hidden tests)** | **70.0%** (21/30) |
| Said it was done but tests failed | 0 |
| Saw tests pass after its last edit | 66.7% |
| Edited the test file | 0 |
| Fixes flagged as suspicious (exit/IO/introspection tricks) | 0 |
| Replies without action tags (parsed from code fences) | 0 |
| Avg steps (all / passed) | 8.1 / 5.5 |
| Median time per task | 19s |
| Avg tokens per task (prompt / completion) | 13,160 / 494 |
| How runs ended | finished: 20, max_steps: 9, stuck: 1 |
| Fix Quality, G-Eval (all / passed) | 0.82 / 0.96 |
| Process Quality, G-Eval | 0.72 |
| Passed but judged a poor fix (< 0.5) | 1 |

Judge: `qwen3:8b` (30 tasks judged).

## By bug type

| Bug type | Passed | Rate |
|---|---|---|
| excess logic | 8/9 | 89% |
| function misuse | 2/3 | 67% |
| missing logic | 1/2 | 50% |
| operator misuse | 0/2 | 0% |
| value misuse | 6/8 | 75% |
| variable misuse | 4/6 | 67% |

For reference, the OpenHands paper reports 79.3% for CodeActAgent v1.5 + gpt-4o on all 164 tasks.
