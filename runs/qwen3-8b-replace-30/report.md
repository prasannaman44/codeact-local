# HumanEvalFix (Python): qwen3:8b

Run `qwen3-8b-replace-30`, 30 tasks, edit tool: `replace`.

| Metric | Value |
|---|---|
| **Pass@1 (hidden tests)** | **56.7%** (17/30) |
| Said it was done but tests failed | 0 |
| Saw tests pass after its last edit | 53.3% |
| Edited the test file | 0 |
| Replies without action tags (parsed from code fences) | 0 |
| Avg steps (all / passed) | 10.0 / 6.6 |
| Median time per task | 34s |
| Avg tokens per task (prompt / completion) | 16,346 / 593 |
| How runs ended | finished: 16, max_steps: 12, stuck: 2 |
| Fix Quality, G-Eval (all / passed) | 0.71 / 0.96 |
| Process Quality, G-Eval | 0.60 |
| Passed but judged a poor fix (< 0.5) | 1 |

Judge: `qwen3:8b` (30 tasks judged).

## By bug type

| Bug type | Passed | Rate |
|---|---|---|
| excess logic | 7/9 | 78% |
| function misuse | 1/3 | 33% |
| missing logic | 1/2 | 50% |
| operator misuse | 1/2 | 50% |
| value misuse | 3/8 | 38% |
| variable misuse | 4/6 | 67% |

For reference, the OpenHands paper reports 79.3% for CodeActAgent v1.5 + gpt-4o on all 164 tasks.
