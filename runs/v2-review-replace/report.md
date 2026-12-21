# HumanEvalFix (Python): qwen3:8b

Run `v2-review-replace`, 30 tasks, edit tool: `replace`, strategy: `review`.

| Metric | Value |
|---|---|
| **Pass@1 (hidden tests)** | **70.0%** (21/30) |
| Said it was done but tests failed | 0 |
| Saw tests pass after its last edit | 66.7% |
| Edited the test file | 0 |
| Fixes flagged as suspicious (exit/IO/introspection tricks) | 0 |
| Replies without action tags (parsed from code fences) | 0 |
| Avg steps (all / passed) | 10.6 / 9.1 |
| Median time per task | 31s |
| Avg tokens per task (prompt / completion) | 15,409 / 593 |
| How runs ended | finished: 20, max_steps: 9, stuck: 1 |
| Reviews / rejections | 21 / 1 |
| Tasks with a rejection that still passed | 1 |
| Reviewer edits undone | 1 |
| Fix Quality, G-Eval (all / passed) | 0.82 / 0.96 |
| Process Quality, G-Eval | 0.67 |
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
