# HumanEvalFix (Python): model comparison

| Model | Edit tool | Tasks | Pass@1 | False "done" | Verified | Avg steps | Median time | Fix Quality | Process Quality |
|---|---|---|---|---|---|---|---|---|---|
| qwen3:8b | lines | 30 | **56.7%** | 0 | 57% | 9.4 | 26s | 0.72 | 0.61 |
| qwen3:8b | replace | 30 | **56.7%** | 0 | 53% | 10.0 | 34s | 0.71 | 0.60 |
| CodeActAgent v1.5 + gpt-4o (paper) | – | 164 | 79.3% | – | – | – | – | – | – |
