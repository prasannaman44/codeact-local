# HumanEvalFix (Python): model comparison

| Model | Strategy | Edit tool | Tasks | Pass@1 | False "done" | Verified | Avg steps | Median time | Fix Quality | Process Quality |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen3:8b | single | replace | 30 | **70.0%** | 0 | 67% | 8.1 | 19s | 0.82 | 0.72 |
| qwen3:8b | rescue | replace | 30 | **70.0%** | 0 | 70% | 7.9 | 19s | 0.82 | 0.74 |
| qwen3:8b | review | replace | 30 | **70.0%** | 0 | 67% | 10.6 | 31s | 0.82 | 0.67 |
| qwen3:8b | single | lines | 30 | **60.0%** | 0 | 60% | 8.5 | 23s | 0.78 | 0.69 |
| CodeActAgent v1.5 + gpt-4o (paper) | single | – | 164 | 79.3% | – | – | – | – | – | – |
