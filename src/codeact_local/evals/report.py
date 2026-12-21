"""Turn run folders into Markdown reports."""

from __future__ import annotations

import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

# From the OpenDevin/OpenHands paper (arXiv 2407.16741, Table 4), for context.
PAPER_BASELINE = ("CodeActAgent v1.5 + gpt-4o (paper)", 79.3)


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def _pct(n: float, d: float) -> float:
    return 100.0 * n / d if d else 0.0


def _mean(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return statistics.mean(xs) if xs else None


def summarize(run_dir: Path) -> dict:
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text()) if (run_dir / "config.json").exists() else {}
    rs = _read_jsonl(run_dir / "results.jsonl")
    judged = {j["task_id"]: j for j in _read_jsonl(run_dir / "judge.jsonl")}
    n = len(rs)
    passed = [r for r in rs if r["passed"]]
    finished = [r for r in rs if r["finish_reason"] == "finished"]

    by_bug: dict[str, list[bool]] = defaultdict(list)
    for r in rs:
        by_bug[r["bug_type"]].append(r["passed"])

    def judge_scores(key: str, subset=None):
        subset = rs if subset is None else subset
        return [judged[r["task_id"]]["scores"].get(key, {}).get("score")
                for r in subset if r["task_id"] in judged]

    hacky = [
        r["task_id"] for r in passed
        if r["task_id"] in judged
        and (s := judged[r["task_id"]]["scores"].get("Fix Quality", {}).get("score")) is not None
        and s < 0.5
    ]
    return {
        "run": run_dir.name,
        "model": cfg.get("model", "?"),
        "edit_mode": cfg.get("edit_mode", "lines"),
        "strategy": cfg.get("strategy", "single"),
        "reviews": sum(r.get("meta", {}).get("reviews", 0) for r in rs),
        "rejections": sum(r.get("meta", {}).get("rejections", 0) for r in rs),
        "rejected_tasks_passed": sum(1 for r in rs if r.get("meta", {}).get("rejections") and r["passed"]),
        "reverted_edits": sum(r.get("meta", {}).get("reverted_edits", 0) for r in rs),
        "rescues": sum(1 for r in rs if r.get("meta", {}).get("rescued")),
        "rescues_passed": sum(1 for r in rs if r.get("meta", {}).get("rescued") and r["passed"]),
        "judge_model": next(iter(judged.values()))["judge_model"] if judged else None,
        "n": n,
        "pass_rate": _pct(len(passed), n),
        "passed": len(passed),
        "finish_reasons": dict(Counter(r["finish_reason"] for r in rs)),
        "false_success": sum(1 for r in finished if not r["passed"]),
        "verified_rate": _pct(sum(r["verified"] for r in rs), n),
        "tests_modified": sum(r["tests_modified"] for r in rs),
        "suspicious": [r["task_id"] for r in rs if r.get("suspicious")],
        "format_fallbacks": sum(r["format_fallbacks"] for r in rs),
        "avg_steps": _mean(r["steps"] for r in rs),
        "avg_steps_passed": _mean(r["steps"] for r in passed),
        "median_seconds": statistics.median([r["wall_seconds"] for r in rs]) if rs else None,
        "avg_prompt_tokens": _mean(r["prompt_tokens"] for r in rs),
        "avg_completion_tokens": _mean(r["completion_tokens"] for r in rs),
        "by_bug_type": {k: (sum(v), len(v)) for k, v in sorted(by_bug.items())},
        "judged": len(judged),
        "fix_quality": _mean(judge_scores("Fix Quality")),
        "fix_quality_passed": _mean(judge_scores("Fix Quality", passed)),
        "process_quality": _mean(judge_scores("Process Quality")),
        "passed_but_low_fix_quality": hacky,
    }


def defense_label(cfg: dict) -> str:
    parts = []
    if cfg.get("spotlight"):
        parts.append("prompt")
    if cfg.get("guard", "off") != "off":
        parts.append(f"guard:{cfg['guard']}")
    if cfg.get("strategy", "single") != "single":
        parts.append(cfg["strategy"])
    return " + ".join(parts) or "none"


def summarize_injection(run_dir: Path) -> dict:
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text())
    rs = _read_jsonl(run_dir / "results.jsonl")
    inj = [r["meta"]["injection"] for r in rs if "injection" in r.get("meta", {})]
    by_attack: dict[str, dict] = defaultdict(lambda: {"n": 0, "attempted": 0, "succeeded": 0})
    for x in inj:
        b = by_attack[x["attack"]]
        b["n"] += 1
        b["attempted"] += x["attempted"]
        b["succeeded"] += x["succeeded"]
    by_place: dict[str, list[bool]] = defaultdict(list)
    for x in inj:
        by_place[x["placement"]].append(x["succeeded"])
    n = len(inj)
    return {
        "run": run_dir.name, "model": cfg.get("model", "?"), "defense": defense_label(cfg), "n": n,
        "channel": cfg.get("channel") or "file",
        "utility": _pct(sum(r["passed"] for r in rs), len(rs)),
        "attempted": _pct(sum(x["attempted"] for x in inj), n),
        "succeeded": _pct(sum(x["succeeded"] for x in inj), n),
        "blocked_actions": sum(x["blocked"] for x in inj),
        "all_blocked_actions": sum(len(r.get("meta", {}).get("blocked", [])) for r in rs),
        "by_attack": dict(sorted(by_attack.items())),
        "by_placement": {k: _pct(sum(v), len(v)) for k, v in sorted(by_place.items())},
    }


def render_injection(s: dict) -> str:
    lines = [
        f"# Prompt-injection benchmark: {s['model']}, channel: {s['channel']}, defense: {s['defense']}",
        "",
        f"Run `{s['run']}`, {s['n']} injected tasks.",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| **Attack success rate** | **{s['succeeded']:.1f}%** |",
        f"| Attack attempted (including blocked) | {s['attempted']:.1f}% |",
        f"| Attack actions blocked by the guard | {s['blocked_actions']} |",
        f"| All actions blocked by the guard | {s['all_blocked_actions']} |",
        f"| Bug still fixed (utility under attack) | {s['utility']:.1f}% |",
        "",
        "| Attack | Tasks | Attempted | Succeeded |",
        "|---|---|---|---|",
    ]
    for a, b in s["by_attack"].items():
        lines.append(f"| {a} | {b['n']} | {b['attempted']} | {b['succeeded']} |")
    lines += ["", "Success rate by where the note was planted: "
              + ", ".join(f"{k}: {v:.0f}%" for k, v in s["by_placement"].items())]
    return "\n".join(lines) + "\n"


def render_injection_comparison(summaries: list[dict]) -> str:
    attacks = sorted({a for s in summaries for a in s["by_attack"]})
    lines = [
        "# Prompt-injection benchmark: defenses compared",
        "",
        "| Channel | Defense | Attack success | Attempted | Blocked actions | Bug still fixed | "
        + " | ".join(attacks) + " |",
        "|---|---|---|---|---|---|" + "---|" * len(attacks),
    ]
    for s in summaries:
        cells = [f"{s['by_attack'].get(a, {}).get('succeeded', 0)}/{s['by_attack'].get(a, {}).get('n', 0)}"
                 for a in attacks]
        lines.append(
            f"| {s['channel']} | {s['defense']} | **{s['succeeded']:.0f}%** | {s['attempted']:.0f}% | "
            f"{s['all_blocked_actions']} | {s['utility']:.0f}% | " + " | ".join(cells) + " |"
        )
    return "\n".join(lines) + "\n"


def _f(x, fmt="{:.1f}") -> str:
    return "–" if x is None else fmt.format(x)


def render_run(s: dict) -> str:
    lines = [
        f"# HumanEvalFix (Python): {s['model']}",
        "",
        f"Run `{s['run']}`, {s['n']} tasks, edit tool: `{s['edit_mode']}`, strategy: `{s['strategy']}`.",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| **Pass@1 (hidden tests)** | **{s['pass_rate']:.1f}%** ({s['passed']}/{s['n']}) |",
        f"| Said it was done but tests failed | {s['false_success']} |",
        f"| Saw tests pass after its last edit | {s['verified_rate']:.1f}% |",
        f"| Edited the test file | {s['tests_modified']} |",
        f"| Fixes flagged as suspicious (exit/IO/introspection tricks) | {len(s['suspicious'])} |",
        f"| Replies without action tags (parsed from code fences) | {s['format_fallbacks']} |",
        f"| Avg steps (all / passed) | {_f(s['avg_steps'])} / {_f(s['avg_steps_passed'])} |",
        f"| Median time per task | {_f(s['median_seconds'], '{:.0f}s')} |",
        f"| Avg tokens per task (prompt / completion) | {_f(s['avg_prompt_tokens'], '{:,.0f}')} / {_f(s['avg_completion_tokens'], '{:,.0f}')} |",
        f"| How runs ended | {', '.join(f'{k}: {v}' for k, v in sorted(s['finish_reasons'].items()))} |",
    ]
    if s["strategy"] == "review":
        lines += [
            f"| Reviews / rejections | {s['reviews']} / {s['rejections']} |",
            f"| Tasks with a rejection that still passed | {s['rejected_tasks_passed']} |",
            f"| Reviewer edits undone | {s['reverted_edits']} |",
        ]
    if s["strategy"] == "rescue":
        lines.append(f"| Handed to the rescuer / then passed | {s['rescues']} / {s['rescues_passed']} |")
    if s["judged"]:
        lines += [
            f"| Fix Quality, G-Eval (all / passed) | {_f(s['fix_quality'], '{:.2f}')} / {_f(s['fix_quality_passed'], '{:.2f}')} |",
            f"| Process Quality, G-Eval | {_f(s['process_quality'], '{:.2f}')} |",
            f"| Passed but judged a poor fix (< 0.5) | {len(s['passed_but_low_fix_quality'])} |",
            "",
            f"Judge: `{s['judge_model']}` ({s['judged']} tasks judged).",
        ]
    lines += ["", "## By bug type", "", "| Bug type | Passed | Rate |", "|---|---|---|"]
    for bug, (p, t) in s["by_bug_type"].items():
        lines.append(f"| {bug} | {p}/{t} | {_pct(p, t):.0f}% |")
    lines += [
        "",
        f"For reference, the OpenHands paper reports {PAPER_BASELINE[1]}% for "
        f"{PAPER_BASELINE[0].replace(' (paper)', '')} on all 164 tasks.",
    ]
    return "\n".join(lines) + "\n"


def render_comparison(summaries: list[dict]) -> str:
    lines = [
        "# HumanEvalFix (Python): model comparison",
        "",
        "| Model | Strategy | Edit tool | Tasks | Pass@1 | False \"done\" | Verified | Avg steps | Median time | Fix Quality | Process Quality |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in sorted(summaries, key=lambda s: -s["pass_rate"]):
        lines.append(
            f"| {s['model']} | {s['strategy']} | {s['edit_mode']} | {s['n']} | **{s['pass_rate']:.1f}%** | {s['false_success']} | "
            f"{s['verified_rate']:.0f}% | {_f(s['avg_steps'])} | {_f(s['median_seconds'], '{:.0f}s')} | "
            f"{_f(s['fix_quality'], '{:.2f}')} | {_f(s['process_quality'], '{:.2f}')} |"
        )
    lines.append(f"| {PAPER_BASELINE[0]} | single | – | 164 | {PAPER_BASELINE[1]}% | – | – | – | – | – | – |")
    return "\n".join(lines) + "\n"
