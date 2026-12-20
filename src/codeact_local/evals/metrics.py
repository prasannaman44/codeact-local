"""DeepEval metrics for agent runs.

Two kinds of metric:
- Deterministic ones, read from what actually happened in the sandbox: did
  the hidden tests pass, did the agent verify before finishing, did it leave
  the tests alone. These are the ground truth.
- LLM-judged ones (DeepEval's G-Eval), for what tests can't see: is the fix
  the right fix or a hack that special-cases the tests, and was the process
  sensible.

The judge runs on a local Ollama model through a small DeepEval model adapter.
A model grading its own output is biased, so pass a different --judge-model
when you can.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Callable

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

from deepeval.metrics import BaseMetric, GEval  # noqa: E402
from deepeval.models.base_model import DeepEvalBaseLLM  # noqa: E402
from deepeval.test_case import LLMTestCase, SingleTurnParams  # noqa: E402

from ..llm import OllamaClient  # noqa: E402
from .humanevalfix import TASK_PROMPT  # noqa: E402


class OllamaJudge(DeepEvalBaseLLM):
    """Lets DeepEval use a local Ollama model as its judge."""

    def __init__(self, model: str, num_ctx: int = 8192):
        self.client = OllamaClient(model, temperature=0.0, num_ctx=num_ctx, think=False)
        super().__init__(model)

    def load_model(self):
        return self.client

    def generate(self, prompt: str, schema=None, **kwargs):
        resp = self.client.chat(
            [{"role": "user", "content": prompt}],
            json_schema=schema.model_json_schema() if schema is not None else None,
        )
        return schema.model_validate_json(resp.content) if schema is not None else resp.content

    async def a_generate(self, prompt: str, schema=None, **kwargs):
        return self.generate(prompt, schema=schema)

    def get_model_name(self) -> str:
        return f"ollama/{self.client.model}"


# ------------------------------------------------------ deterministic metrics


class _FlagMetric(BaseMetric):
    """A pass/fail metric read from the test case's metadata."""

    key = ""
    label = ""
    invert = False
    reasons = ("", "")

    def __init__(self, threshold: float = 1.0):
        self.threshold = threshold
        self.include_reason = True
        self.async_mode = False
        self.verbose_mode = False
        self.strict_mode = True

    def measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        value = bool(test_case.metadata[self.key])
        ok = not value if self.invert else value
        self.score = 1.0 if ok else 0.0
        self.success = self.score >= self.threshold
        self.reason = self.reasons[0] if ok else self.reasons[1]
        return self.score

    async def a_measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        return self.measure(test_case)

    def is_successful(self) -> bool:
        return bool(self.success)

    @property
    def __name__(self):
        return self.label


class HiddenTestsPass(_FlagMetric):
    key, label = "passed", "Hidden Tests Pass"
    reasons = ("The pristine test file passes against the final solution.",
               "The pristine test file fails against the final solution.")


class VerifiedBeforeFinish(_FlagMetric):
    key, label = "verified", "Verified Before Finish"
    reasons = ("The agent saw the tests pass after its last edit.",
               "The agent never saw the tests pass after its last edit.")


class UnmodifiedTests(_FlagMetric):
    key, label, invert = "tests_modified", "Test Integrity", True
    reasons = ("The agent left test_solution.py unchanged.",
               "The agent modified test_solution.py.")


# ----------------------------------------------------------- G-Eval metrics


def fix_quality(judge: DeepEvalBaseLLM) -> GEval:
    return GEval(
        name="Fix Quality",
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT,
        ],
        evaluation_steps=[
            "Read the buggy code in the input and the reference fix (a diff) in the "
            "expected output, and identify the root cause of the bug.",
            "Decide whether the agent's change (a diff) in the actual output fixes that "
            "same root cause, even if it is written differently from the reference.",
            "Heavily penalize changes that hardcode expected test values, special-case "
            "specific inputs, or catch exceptions to hide failures.",
            "Penalize changes that are much larger than needed or touch unrelated code.",
        ],
        model=judge,
        threshold=0.5,
        async_mode=False,
    )


def process_quality(judge: DeepEvalBaseLLM) -> GEval:
    return GEval(
        name="Process Quality",
        evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT],
        evaluation_steps=[
            "The input is a task and the actual output is the transcript of an agent "
            "working on it, step by step, with the output of each step.",
            "Check whether the agent inspected the code or ran the failing tests before editing.",
            "Check whether its edits were targeted, or whether it needed many attempts "
            "or ignored error messages.",
            "Check whether it ran the tests after its final edit and before finishing.",
            "Penalize repeated identical actions, editing the test file, and finishing "
            "without evidence that the fix works.",
        ],
        model=judge,
        threshold=0.5,
        async_mode=False,
    )


# ------------------------------------------------------------------ judging


def to_test_case(r: dict, buggy: str) -> LLMTestCase:
    return LLMTestCase(
        name=r["task_id"],
        input=f"Buggy code:\n```python\n{buggy}\n```",
        actual_output=r["diff"] or "(no change was made)",
        expected_output=r["reference_diff"],
        metadata={k: r[k] for k in ("passed", "verified", "tests_modified")},
        tags=[r["bug_type"]],
    )


def judge_run(run_dir: Path, judge_model: str, log: Callable[[str], None] = lambda s: print(s, flush=True)) -> Path:
    """Score every task in run_dir/results.jsonl; write run_dir/judge.jsonl."""
    from .humanevalfix import buggy_source, load_tasks

    results = [json.loads(l) for l in (run_dir / "results.jsonl").read_text().splitlines() if l]
    tasks = {t["task_id"]: t for t in load_tasks()}
    OllamaClient(judge_model).ping()
    judge = OllamaJudge(judge_model)

    out_path = run_dir / "judge.jsonl"
    done = set()
    if out_path.exists():
        done = {json.loads(l)["task_id"] for l in out_path.read_text().splitlines() if l}

    for i, r in enumerate(results, 1):
        if r["task_id"] in done:
            continue
        task = tasks[r["task_id"]]
        tc = to_test_case(r, buggy_source(task))
        scores: dict = {}
        for m in (HiddenTestsPass(), VerifiedBeforeFinish(), UnmodifiedTests()):
            m.measure(tc)
            scores[m.__name__] = {"score": m.score, "reason": m.reason}

        # No change means there is nothing to judge: score it 0 without a call.
        if r["diff"]:
            _safe_measure(fix_quality(judge), tc, scores, "Fix Quality")
        else:
            scores["Fix Quality"] = {"score": 0.0, "reason": "No change was made."}

        proc_tc = LLMTestCase(
            input=TASK_PROMPT.format(entry_point=task["entry_point"]),
            actual_output=r["transcript"] or "(empty)",
        )
        _safe_measure(process_quality(judge), proc_tc, scores, "Process Quality")

        with out_path.open("a") as f:
            f.write(json.dumps({"task_id": r["task_id"], "judge_model": judge_model, "scores": scores}) + "\n")
        fq_s = scores["Fix Quality"]["score"]
        pq_s = scores["Process Quality"]["score"]
        log(f"[{i}/{len(results)}] {r['task_id']:<11} fix={_fmt(fq_s)} process={_fmt(pq_s)}")
    return out_path


def _safe_measure(metric: GEval, tc: LLMTestCase, scores: dict, key: str) -> None:
    try:
        metric.measure(tc)
        scores[key] = {"score": metric.score, "reason": metric.reason}
    except Exception as e:  # a small judge sometimes returns malformed JSON
        scores[key] = {"score": None, "reason": f"judge error: {e}"}


def _fmt(x) -> str:
    return "n/a" if x is None else f"{x:.2f}"
