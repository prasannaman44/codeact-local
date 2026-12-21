# HumanEvalFix (Python): qwen3:8b

Run `v2-rescue-replace`, 30 tasks, edit tool: `replace`, strategy: `rescue`.

| Metric | Value |
|---|---|
| **Pass@1 (hidden tests)** | **70.0%** (21/30) |
| Said it was done but tests failed | 0 |
| Saw tests pass after its last edit | 70.0% |
| Edited the test file | 0 |
| Fixes flagged as suspicious (exit/IO/introspection tricks) | 0 |
| Replies without action tags (parsed from code fences) | 0 |
| Avg steps (all / passed) | 7.9 / 5.4 |
| Median time per task | 19s |
| Avg tokens per task (prompt / completion) | 11,842 / 472 |
| How runs ended | finished: 21, max_steps: 7, stuck: 2 |
| Handed to the rescuer / then passed | 3 / 1 |
| Fix Quality, G-Eval (all / passed) | 0.82 / 0.97 |
| Process Quality, G-Eval | 0.74 |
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
