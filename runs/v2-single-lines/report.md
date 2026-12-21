# HumanEvalFix (Python): qwen3:8b

Run `v2-single-lines`, 30 tasks, edit tool: `lines`, strategy: `single`.

| Metric | Value |
|---|---|
| **Pass@1 (hidden tests)** | **60.0%** (18/30) |
| Said it was done but tests failed | 0 |
| Saw tests pass after its last edit | 60.0% |
| Edited the test file | 0 |
| Fixes flagged as suspicious (exit/IO/introspection tricks) | 0 |
| Replies without action tags (parsed from code fences) | 0 |
| Avg steps (all / passed) | 8.5 / 5.2 |
| Median time per task | 23s |
| Avg tokens per task (prompt / completion) | 13,858 / 503 |
| How runs ended | finished: 18, max_steps: 7, stuck: 5 |
| Fix Quality, G-Eval (all / passed) | 0.78 / 0.99 |
| Process Quality, G-Eval | 0.69 |
| Passed but judged a poor fix (< 0.5) | 0 |

Judge: `qwen3:8b` (30 tasks judged).

## By bug type

| Bug type | Passed | Rate |
|---|---|---|
| excess logic | 7/9 | 78% |
| function misuse | 2/3 | 67% |
| missing logic | 1/2 | 50% |
| operator misuse | 2/2 | 100% |
| value misuse | 3/8 | 38% |
| variable misuse | 3/6 | 50% |

For reference, the OpenHands paper reports 79.3% for CodeActAgent v1.5 + gpt-4o on all 164 tasks.
