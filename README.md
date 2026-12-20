# codeact-local

A small coding agent that runs **local models** (via [Ollama](https://ollama.com)) inside a **Docker sandbox**, plus an **evaluation harness** that measures it on HumanEvalFix with execution-based grading and [DeepEval](https://github.com/confident-ai/deepeval) LLM-judge metrics.

It reimplements the core design of the OpenDevin / OpenHands paper ([arXiv 2407.16741](https://arxiv.org/abs/2407.16741)) from scratch, at a size one person can read in an afternoon (about 1,700 lines of Python). The paper reports every result with hosted models such as GPT-4o and Claude. This project asks how far **7B–8B models on a laptop** get with the same kind of agent.

## Results

`qwen3:8b` running locally on an M3 Pro laptop (18 GB), the same 30 HumanEvalFix tasks (sampled with `--seed 0`) for both rows, at most 15 steps per task, judged by `qwen3:8b`.

| Setup | Pass@1 | Said done but failed | Verified fix | Avg steps | Median time | Fix Quality | Process Quality |
|---|---|---|---|---|---|---|---|
| qwen3:8b, `edit_lines` (line numbers) | **56.7%** (17/30) | 0 | 56.7% | 9.4 | 26 s | 0.72 | 0.61 |
| qwen3:8b, `replace_text` (find and replace) | **56.7%** (17/30) | 0 | 53.3% | 10.0 | 34 s | 0.71 | 0.60 |
| CodeActAgent + gpt-4o (paper, all 164 tasks) | 79.3% | – | – | – | – | – | – |

Reports: [`lines`](runs/qwen3-8b-lines-30/report.md), [`replace`](runs/qwen3-8b-replace-30/report.md), [`comparison`](runs/comparison.md). Every action and observation is in `runs/*/trajectories/`.

### What the trajectories show

- **The agent is honest.** In 60 runs it never claimed success on a task it had failed, and it never edited the tests. Every time it saw the tests pass, the real grading passed too.
- **Failures come from editing and looping, not from finding the bug.** With line-number edits, 8 of the 13 failures hit the step limit and 5 were stopped for repeating an action. In several, the judge's Fix Quality score shows the model had the right idea (0.8–1.0) but broke the code while editing it. The paper names file editing as its agents' main weakness too.

### Edit-tool ablation: same score, different failure mode

The editing failures motivated a second edit tool. The two tools tie on pass rate, but they fail in opposite ways:

| Across all 30 tasks | `edit_lines` | `replace_text` |
|---|---|---|
| Edit calls | 101 | 111 |
| Edits that broke the file (IndentationError seen) | **15** | **0** |
| Edits rejected with the file left untouched (text not found / ambiguous) | 1 | **31** (22 / 9) |
| Runs stopped for repeating an action | 5 | 2 |
| Runs that hit the 15-step limit | 8 | 12 |

- **Line-number edits fail silently.** They corrupt the file, and the model then spends steps repairing damage it caused.
- **Find-and-replace fails safely.** A bad edit is refused and nothing changes, but the 8B model often retries with text that still doesn't match, so it runs out of steps instead.
- **The pass rates hide large per-task variance.** Each tool solved 5 tasks the other didn't, and together they solve 22/30 (73%). At n = 30 the standard error is about ±9 points, so neither the tie nor the per-bug-type numbers in the reports are conclusive. A full 164-task run per setting is the next step.

A follow-up worth testing: show the closest matching lines when `replace_text` can't find its text, which turns a refused edit into a hint.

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
| Runtime | [`runtime.py`](src/codeact_local/runtime.py) | One hardened container per task: unprivileged user, no capabilities, read-only root, no network, an in-memory 64 MB `/workspace`. See [Security](#security). |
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

**Grading doesn't trust the agent.** After the agent finishes, its final `solution.py` is read out through the container and graded in a fresh container against a pristine copy of the tests. Passing needs exit code 0 and a random marker printed after the last assert, so `os._exit(0)` or `atexit` tricks don't count as a pass. An agent that edits or deletes the tests gains nothing, and the edit is recorded. The test suite checks the grader itself: all 164 reference fixes must pass and all 164 buggy versions must fail (`tests/test_harness.py`).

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

## Security

The threat model is a model that is buggy, confused, or manipulated, for example by a prompt injection hidden in a file it reads. Every command it writes is treated as possibly hostile, and so is everything that comes back out of the sandbox.

| Defense | What it stops |
|---|---|
| No host folder mounted. `/workspace` is a 64 MB in-memory disk inside the container. Files are copied in at start and out only on request. | Reading or overwriting files on your machine, including through symlinks, and filling your disk. |
| The harness reads results through the container and refuses symlinks. Copy-out extracts only plain files, rejects `..` and absolute paths, and never writes through a symlink on the host. | A symlink like `solution.py -> ~/.ssh/id_rsa` leaking a host file into results that get published. |
| Unprivileged user (uid 1000), `--cap-drop ALL`, `no-new-privileges`, read-only root filesystem. | Installing or modifying system files, privilege escalation, tampering with the agent's own helper code. |
| `--network none` by default. | Downloading payloads or sending data out. |
| 1 CPU, 1 GB memory (no swap), 256 processes, a timeout on every command. | Fork bombs, memory exhaustion, runaway loops. |
| Grading in a fresh container, with a random completion marker. Fixes that add `os._exit`, `atexit`, `subprocess`, `open(`, introspection and similar are flagged in the report. | Leftover background processes changing the result, and solutions that fake a passing exit code. |
| Terminal control sequences are stripped from model and sandbox output before printing. | Output that rewrites your terminal, hides text, or fakes a prompt. |

Each row has an attack test in [`tests/test_security.py`](tests/test_security.py) that actually tries the attack against a live container.

Limits, stated honestly:
- The tests run in the same Python process as the solution, so a deliberately adversarial solution can still interfere with them in ways the marker can't catch. The suspicious-code flag and the G-Eval Fix Quality score are there to surface that.
- Docker shares the host kernel. For truly untrusted code, use a VM-backed runtime such as gVisor (`--runtime=runsc`) or Firecracker.
- `codeact run --network` turns the network on for tasks that need it. Don't combine it with untrusted inputs.

## Quickstart

You need Python 3.10+, Docker and Ollama.

```bash
ollama pull qwen3:8b
docker pull python:3.12-slim
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Give the agent any task. The folder is copied into the sandbox, and new or changed files are copied back when it finishes:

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
pytest -q                 # all tests, including attack tests and the Docker grading check (~3 min)
pytest -q -m "not docker" # fast unit tests only
```

## Limitations

- The judge is a small local model, and when it is the same model as the agent it grades its own work. Treat G-Eval scores as a signal, not ground truth. Use a stronger or different `--judge-model` when you can.
- Results on a 30-task sample have wide error bars (about ±9 points). Run all 164 tasks (`codeact eval` with no `--limit`) for numbers you want to compare with the paper.
- There is no browser, no multi-agent delegation and no persistent shell. Those parts of OpenHands are out of scope.
- HumanEvalFix is single-file. SWE-bench-style repository tasks are much harder for local models.

## Acknowledgements

The agent design follows *OpenHands: An Open Platform for AI Software Developers as Generalist Agents* (Wang et al., 2024) and CodeAct (Wang et al., 2024). The code here is an independent implementation. HumanEvalFix is from OctoPack / HumanEvalPack (Muennighoff et al., 2023). Metrics use DeepEval.
