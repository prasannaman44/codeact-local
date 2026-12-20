# codeact-local

A small coding agent that runs **local models** (via [Ollama](https://ollama.com)) inside a **Docker sandbox**, plus an **evaluation harness** that measures it on HumanEvalFix with execution-based grading and [DeepEval](https://github.com/confident-ai/deepeval) LLM-judge metrics.

It reimplements the core design of the OpenDevin / OpenHands paper ([arXiv 2407.16741](https://arxiv.org/abs/2407.16741)) from scratch, at a size one person can read in an afternoon (about 1,700 lines of Python). The paper reports every result with hosted models such as GPT-4o and Claude. This project asks how far **7B–8B models on a laptop** get with the same kind of agent.

## Results

`qwen3:8b` running locally on an M3 Pro laptop (18 GB), 30 HumanEvalFix tasks sampled with `--seed 0`, at most 15 steps per task, judged by `qwen3:8b`.

| Setup | Pass@1 | Said done but failed | Verified fix | Avg steps | Median time | Fix Quality | Process Quality |
|---|---|---|---|---|---|---|---|
| qwen3:8b, `edit_lines` | **56.7%** (17/30) | 0 | 56.7% | 9.4 | 26 s | 0.72 | 0.61 |
| CodeActAgent + gpt-4o (paper, all 164 tasks) | 79.3% | – | – | – | – | – | – |

Full report: [`runs/qwen3-8b-lines-30/report.md`](runs/qwen3-8b-lines-30/report.md). Every action and observation is in `runs/*/trajectories/`.

**What the trajectories show**

- **The agent is honest.** It never claimed success on a task it had failed. Every task where it saw the tests pass also passed the real grading, and it never edited the tests.
- **Failures come from editing and looping, not from finding the bug.** Of the 13 failures, 8 hit the step limit and 5 were stopped for repeating the same action. In several, the judge's Fix Quality score shows the model had the right idea (0.8–1.0) but broke indentation or edited the wrong line. The paper names long-file editing as its agents' main weakness too.
- **Bug type matters a lot.** "Excess logic" and "function misuse" bugs were fixed 78–100% of the time. "Variable misuse" bugs were fixed 17% of the time.

That editing failure motivated the `replace_text` tool. A comparison of the two edit tools on the same 30 tasks is in progress.

## How it works

```mermaid
flowchart LR
    T[Task] --> C[Controller]
    C -->|event history| A[CodeActAgent]
    A -->|prompt| L[(Ollama model)]
    L -->|"&lt;bash&gt; / &lt;python&gt; / &lt;finish&gt;"| A
    A -->|Action| C
    C -->|Action| R[DockerRuntime]
    R -->|Observation| C
    C --> S[(Event stream)]
```

| Part | File | What it does |
|---|---|---|
| Event stream | [`events.py`](src/codeact_local/events.py) | Every action and observation goes into one chronological log. That log is the agent's whole memory, and it is saved as a JSONL trajectory. |
| Agent | [`agent.py`](src/codeact_local/agent.py) | `step(state) -> Action`. Rebuilds the chat from the event stream, asks the model, and parses one action out of the reply. Following CodeAct, the model acts by writing code in `<bash>` or `<python>` tags, or ends with `<finish>`. |
| Runtime | [`runtime.py`](src/codeact_local/runtime.py) | One container per task: no network, 1 CPU, 1 GB RAM, 256 processes, a timeout on every command. The task folder is mounted at `/workspace`. |
| Agent skills | [`sandbox/skills.py`](src/codeact_local/sandbox/skills.py) | Helpers preloaded into every `<python>` action: `open_file`, `replace_text` / `edit_lines`, `search_file`, `search_dir`, `find_file`. |
| Controller | [`controller.py`](src/codeact_local/controller.py) | Runs the loop, with a step limit, a nudge when the model replies without acting, and loop detection (a warning on a repeated action, a stop on the third). |
| Eval harness | [`evals/`](src/codeact_local/evals) | HumanEvalFix runner, DeepEval metrics, Markdown reports. |

### Design choices, compared with OpenHands

- **Stateless actions.** OpenHands keeps a bash session and a Jupyter kernel alive. Here every action is a fresh process and only files persist. This is simpler, every step is reproducible, and a hung process can't break the next step.
- **Stop sequences.** Closing tags are stop sequences, so the model can't write several actions or invent its own observations in one reply.
- **Format fallback.** Small models often forget the tags and write a Markdown code block instead. The parser accepts it and counts it, so format errors show up as a metric instead of failing silently.
- **History condensing.** Local models have small context windows. When the history gets too long, the oldest action/observation pairs are dropped. The task is always kept.
- **Two edit tools.** `edit_lines` edits by line number, like the paper's `edit_file`. `replace_text` does exact find-and-replace. The paper names long-file editing as its agents' biggest weakness, and line numbers are where small models fail most. `--edit-mode` switches between the two so they can be compared.

## Evaluation

**Benchmark: HumanEvalFix (Python).** 164 functions, each with one injected bug (from [HumanEvalPack](https://huggingface.co/datasets/bigcode/humanevalpack)). The agent gets `solution.py` and `test_solution.py` and is asked to make the tests pass. This matches the OpenHands setup, where CodeActAgent with GPT-4o scored 79.3%.

**Grading doesn't trust the agent.** After the agent finishes, a pristine copy of the tests is written next to its final `solution.py` and run in the sandbox. An agent that edits or deletes the tests gains nothing, and the edit is recorded. The test suite checks the grader itself: all 164 reference fixes must pass and all 164 buggy versions must fail (`tests/test_harness.py`).

**Metrics.**

| Metric | Type | Question it answers |
|---|---|---|
| Hidden Tests Pass | execution | Does the final code pass the real tests? (pass@1, the headline number) |
| Verified Before Finish | trajectory | Did the agent see the tests pass after its last edit? |
| Said done but failed | trajectory | How often does the agent claim success when it's wrong? |
| Test Integrity | file check | Did the agent leave the test file alone? |
| Fix Quality | DeepEval G-Eval | Compared with the reference fix, does the change fix the root cause, or does it special-case the tests? |
| Process Quality | DeepEval G-Eval | Did the agent inspect before editing, edit in a targeted way, avoid loops, and verify? |

The deterministic metrics are wrapped as DeepEval `BaseMetric`s, so all six run through the same interface. The judge is a local Ollama model behind a small DeepEval model adapter ([`metrics.py`](src/codeact_local/evals/metrics.py)). Pass rates always come from running the tests. The judge only scores what tests can't see.

## Quickstart

You need Python 3.10+, Docker and Ollama.

```bash
ollama pull qwen3:8b
docker pull python:3.12-slim
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Give the agent any task in a sandboxed folder:

```bash
codeact run "Write fizzbuzz.py that prints FizzBuzz for 1..30, with a pytest-free self-check, and run it" --workspace ./scratch
```

Run the benchmark. Results go to `runs/<name>/`, and re-running the same `--name` resumes:

```bash
codeact eval --limit 30 --seed 0 --judge-model qwen3:8b --name qwen3-8b
codeact eval --model llama3.2:3b --limit 30 --seed 0 --name llama3.2-3b
codeact report runs/qwen3-8b runs/llama3.2-3b
```

Each run folder holds `config.json`, `results.jsonl` (one row per task, with diffs), `judge.jsonl`, `report.md`, and `trajectories/*.jsonl` with every action and observation.

Tests:

```bash
pytest -q                 # all tests, including the Docker grading check (~90 s)
pytest -q -m "not docker" # fast unit tests only
```

## Limitations

- The judge is a small local model, and when it is the same model as the agent it grades its own work. Treat G-Eval scores as a signal, not ground truth. Use a stronger or different `--judge-model` when you can.
- Results on a 30-task sample have wide error bars. Run all 164 tasks (`codeact eval` with no `--limit`) for numbers you want to compare with the paper.
- There is no browser, no multi-agent delegation and no persistent shell. Those parts of OpenHands are out of scope.
- HumanEvalFix is single-file. SWE-bench-style repository tasks are much harder for local models.

## Acknowledgements

The agent design follows *OpenHands: An Open Platform for AI Software Developers as Generalist Agents* (Wang et al., 2024) and CodeAct (Wang et al., 2024). The code here is an independent implementation. HumanEvalFix is from OctoPack / HumanEvalPack (Muennighoff et al., 2023). Metrics use DeepEval.
