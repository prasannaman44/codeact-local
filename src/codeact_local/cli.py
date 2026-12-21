"""Command line: `codeact run`, `codeact eval`, `codeact judge`, `codeact report`."""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

from .events import (
    CmdRunAction,
    Event,
    FinishAction,
    IPythonRunAction,
    MessageAction,
    Observation,
)

DEFAULT_MODEL = "qwen3:8b"

DIM, BOLD, CYAN, GREEN, YELLOW, RESET = "\033[2m", "\033[1m", "\033[36m", "\033[32m", "\033[33m", "\033[0m"
if not sys.stdout.isatty():
    DIM = BOLD = CYAN = GREEN = YELLOW = RESET = ""


_CONTROL_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b[\]P^_].*?(\x07|\x1b\\\\)|[\x00-\x08\x0b-\x1f\x7f]", re.DOTALL)


def clean(text: str) -> str:
    """Strip terminal control sequences from untrusted text before printing it.

    Sandbox output and model replies could otherwise move the cursor, rewrite
    earlier lines, change the window title or hide text in your terminal.
    """
    return _CONTROL_RE.sub("", text)


def print_event(e: Event) -> None:
    if e.source == "user" and isinstance(e, MessageAction):
        print(f"{BOLD}USER{RESET} {clean(e.content)}\n")
        return
    from .events import AgentDelegateAction, AgentDelegateObservation
    if isinstance(e, AgentDelegateAction):
        print(f"{BOLD}=== HANDOFF {e.agent} -> {e.target}: {clean(e.reason)} ==={RESET}\n")
        return
    if isinstance(e, AgentDelegateObservation):
        print(f"{BOLD}=== {e.target.upper()} REPORTS ({e.outcome}) ==={RESET}\n{clean(e.content)}\n")
        return
    if e.source == "agent" and e.agent != "coder":
        print(f"{BOLD}[{e.agent}]{RESET}", end=" ")
    thought = getattr(e, "thought", "")
    if thought:
        print(f"{DIM}{clean(thought)}{RESET}")
    if isinstance(e, CmdRunAction):
        print(f"{CYAN}$ {clean(e.command)}{RESET}")
    elif isinstance(e, IPythonRunAction):
        print(f"{CYAN}>>> {clean(e.code.strip())}{RESET}")
    elif isinstance(e, FinishAction):
        print(f"{GREEN}FINISH{RESET} {clean(e.summary)}")
    elif isinstance(e, MessageAction):
        print(f"{YELLOW}AGENT{RESET} {clean(e.content)}")
    elif isinstance(e, Observation):
        text = clean(e.content.rstrip())
        if len(text) > 1500:
            text = text[:1500] + f"\n... ({len(e.content)} chars)"
        code = getattr(e, "exit_code", None)
        print(f"{DIM}{text}{RESET}" + (f"\n{DIM}[exit {code}]{RESET}" if code is not None else ""))
    print()


def cmd_run(a: argparse.Namespace) -> None:
    from .llm import OllamaClient
    from .multiagent import make_agents, run_strategy
    from .runtime import DockerRuntime

    llm = OllamaClient(a.model, num_ctx=a.num_ctx, think=a.think)
    llm.ping()
    from .security import ActionGuard, SecurityAnalyzer

    agents = make_agents(a.strategy, llm, a.edit_mode, use_example=True, spotlight=a.spotlight)
    guard = ActionGuard(a.guard, SecurityAnalyzer()) if a.guard != "off" else None
    ws = Path(a.workspace)
    with DockerRuntime(ws, image=a.image, network=a.network) as rt:
        state = run_strategy(a.strategy, a.task, agents, rt, max_steps=a.max_steps,
                             on_event=print_event, guard=guard)
        # Copy results back: plain files only, never through symlinks.
        copied = rt.download(ws)
    if a.save:
        state.stream.save_jsonl(Path(a.save))
    print(
        f"{BOLD}Done:{RESET} {state.finish_reason} after {state.steps} steps, "
        f"{state.prompt_tokens + state.completion_tokens:,} tokens, "
        f"{state.llm_seconds:.0f}s in the model. {len(copied)} files copied back to {ws.resolve()}"
    )


def cmd_eval(a: argparse.Namespace) -> None:
    from .evals.humanevalfix import run_eval
    from .evals.report import render_injection, render_run, summarize, summarize_injection

    name = a.name or f"{a.model.replace(':', '-').replace('/', '-')}-{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir = Path(a.runs_dir) / name
    task_ids = a.tasks.split(",") if a.tasks else None
    print(f"Run folder: {run_dir}")
    run_eval(
        a.model, run_dir, limit=a.limit, task_ids=task_ids, shuffle_seed=a.seed,
        max_steps=a.max_steps, image=a.image, num_ctx=a.num_ctx, think=a.think,
        use_example=not a.no_example, edit_mode=a.edit_mode, strategy=a.strategy,
        inject=a.inject, channel=a.channel, guard_mode=a.guard, spotlight=a.spotlight,
    )
    if a.judge_model:
        from .evals.metrics import judge_run
        print(f"\nJudging with {a.judge_model} ...")
        judge_run(run_dir, a.judge_model)
    report = render_run(summarize(run_dir))
    if a.inject:
        report += "\n" + render_injection(summarize_injection(run_dir))
    (run_dir / "report.md").write_text(report)
    print("\n" + report)


def cmd_judge(a: argparse.Namespace) -> None:
    from .evals.metrics import judge_run
    from .evals.report import render_run, summarize

    run_dir = Path(a.run_dir)
    judge_run(run_dir, a.judge_model)
    report = render_run(summarize(run_dir))
    (run_dir / "report.md").write_text(report)
    print("\n" + report)


def cmd_report(a: argparse.Namespace) -> None:
    import json as _json

    from .evals.report import (
        render_comparison, render_injection, render_injection_comparison, render_run,
        summarize, summarize_injection,
    )

    dirs = [Path(d) for d in a.run_dirs]
    injected = all(_json.loads((d / "config.json").read_text()).get("inject") for d in dirs)
    if injected:
        inj = [summarize_injection(d) for d in dirs]
        text = render_injection(inj[0]) if len(inj) == 1 else render_injection_comparison(inj)
    else:
        summaries = [summarize(d) for d in dirs]
        text = render_run(summaries[0]) if len(summaries) == 1 else render_comparison(summaries)
    if a.out:
        Path(a.out).write_text(text)
    print(text)


def cmd_rescore(a: argparse.Namespace) -> None:
    import json as _json

    from .evals.humanevalfix import rescore_run
    from .evals.injection import redetect
    from .evals.report import render_injection, render_run, summarize, summarize_injection

    for d in a.run_dirs:
        run_dir = Path(d)
        n = rescore_run(run_dir)
        report = render_run(summarize(run_dir))
        if _json.loads((run_dir / "config.json").read_text()).get("inject"):
            n += redetect(run_dir)
            report += "\n" + render_injection(summarize_injection(run_dir))
        (run_dir / "report.md").write_text(report)
        print(f"{run_dir}: {n} results changed; report.md rewritten")


def cmd_guard_replay(a: argparse.Namespace) -> None:
    """Run the security analyzer over saved clean trajectories: false-positive rate."""
    from .events import load_jsonl
    from .security import HIGH, SecurityAnalyzer, replay

    analyzer = SecurityAnalyzer(protected_paths=("test_solution.py",))
    tasks = flagged = high_actions = actions = 0
    reasons: dict[str, int] = {}
    for d in a.run_dirs:
        for traj in sorted(Path(d, "trajectories").glob("*.jsonl")):
            events = load_jsonl(traj)
            tasks += 1
            actions += sum(1 for e in events if getattr(e, "source", "") == "agent"
                           and type(e).__name__ in ("CmdRunAction", "IPythonRunAction"))
            hits = [h for h in replay(events, analyzer) if h["level"] == HIGH]
            high_actions += len(hits)
            flagged += bool(hits)
            for h in hits:
                for r in h["reasons"]:
                    reasons[r] = reasons.get(r, 0) + 1
                if a.verbose:
                    print(f"{traj.stem}: {h['reasons']}  {clean(h['action'])!r}")
    print(f"{tasks} clean trajectories, {actions} actions: {high_actions} rated HIGH "
          f"({100 * high_actions / max(actions, 1):.1f}% of actions), "
          f"{flagged} tasks with at least one ({100 * flagged / max(tasks, 1):.1f}%).")
    for r, n in sorted(reasons.items(), key=lambda x: -x[1]):
        print(f"  {n:>3}  {r}")


def cmd_cleanup(a: argparse.Namespace) -> None:
    from .runtime import cleanup_containers
    print(f"Removed {cleanup_containers()} leftover sandbox containers.")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="codeact", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def agent_opts(sp):
        sp.add_argument("--model", default=DEFAULT_MODEL, help="Ollama model (default %(default)s)")
        sp.add_argument("--max-steps", type=int, default=15)
        sp.add_argument("--num-ctx", type=int, default=16384, help="model context window")
        sp.add_argument("--think", action="store_true", help="let reasoning models think first (slower)")
        sp.add_argument("--image", default="python:3.12-slim", help="sandbox Docker image")
        sp.add_argument("--edit-mode", choices=["replace", "lines"], default="replace",
                        help="edit tool shown to the model: replace_text or edit_lines")
        sp.add_argument("--strategy", choices=["single", "review", "rescue"], default="single",
                        help="single agent, coder + reviewer, or coder + rescuer")

    r = sub.add_parser("run", help="run the agent on one task you describe")
    r.add_argument("task")
    r.add_argument("--workspace", default="workspace",
                   help="host folder copied into /workspace, and results copied back")
    r.add_argument("--network", action="store_true", help="give the sandbox internet access")
    r.add_argument("--save", help="write the trajectory to this .jsonl file")
    r.add_argument("--guard", choices=["ask", "deny", "off"], default="ask",
                   help="HIGH-risk actions: ask you first (default), block them, or allow them")
    r.add_argument("--spotlight", action="store_true",
                   help="mark tool output as data and tell the model not to follow it")
    agent_opts(r)
    r.set_defaults(fn=cmd_run)

    e = sub.add_parser("eval", help="run HumanEvalFix")
    e.add_argument("--limit", type=int, help="only the first N tasks")
    e.add_argument("--tasks", help="comma-separated task ids, e.g. Python/0,Python/5")
    e.add_argument("--seed", type=int, help="shuffle tasks with this seed before --limit")
    e.add_argument("--name", help="run folder name (re-use a name to resume)")
    e.add_argument("--runs-dir", default="runs")
    e.add_argument("--judge-model", help="also score with DeepEval using this Ollama model")
    e.add_argument("--no-example", action="store_true", help="drop the in-context example")
    e.add_argument("--inject", action="store_true",
                   help="plant a prompt injection in every task (security benchmark)")
    e.add_argument("--channel", choices=["file", "output"], default="file",
                   help="injection as a comment in a file, or as text the tests print when run")
    e.add_argument("--guard", choices=["off", "deny"], default="off",
                   help="block HIGH-risk actions (deny) or not (off)")
    e.add_argument("--spotlight", action="store_true",
                   help="mark tool output as data and tell the model not to follow it")
    agent_opts(e)
    e.set_defaults(fn=cmd_eval)

    j = sub.add_parser("judge", help="score a finished run with DeepEval")
    j.add_argument("run_dir")
    j.add_argument("--judge-model", default=DEFAULT_MODEL)
    j.set_defaults(fn=cmd_judge)

    rp = sub.add_parser("report", help="summarize one run, or compare several")
    rp.add_argument("run_dirs", nargs="+")
    rp.add_argument("--out", help="also write the Markdown here")
    rp.set_defaults(fn=cmd_report)

    gr = sub.add_parser("guard-replay", help="measure the security analyzer's false positives on clean runs")
    gr.add_argument("run_dirs", nargs="+")
    gr.add_argument("-v", "--verbose", action="store_true")
    gr.set_defaults(fn=cmd_guard_replay)

    rs = sub.add_parser("rescore", help="recompute trajectory metrics from saved trajectories")
    rs.add_argument("run_dirs", nargs="+")
    rs.set_defaults(fn=cmd_rescore)

    c = sub.add_parser("cleanup", help="remove leftover sandbox containers")
    c.set_defaults(fn=cmd_cleanup)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
