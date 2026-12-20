"""Multi-agent strategies built on delegation.

All agents share one sandbox and one event stream, but each sees only its own
conversation (events are labelled with the agent's name). A delegation is
recorded as an AgentDelegateAction, and the delegate's report comes back as an
AgentDelegateObservation, following the paper's AgentDelegateAction (section
2.4). Every strategy shares one step budget across all its agents, so
strategies are compared at equal cost.

Strategies:
- single:  one coder (the baseline).
- review:  when the coder says it is done, a reviewer with a fresh context
           checks the change and approves or sends it back with feedback.
           The reviewer may not change existing files: its edits are undone.
- rescue:  a TroubleMonitor watches the coder. On repeated warning signs the
           task goes to a fresh rescuer, briefed with the task, a diff of the
           changes so far and the last error, who uses the remaining budget.
"""

from __future__ import annotations

import difflib
from typing import Callable

from .agent import CodeActAgent, truncate
from .controller import TroubleMonitor, drive
from .events import (
    AgentDelegateAction,
    AgentDelegateObservation,
    CmdOutputObservation,
    Event,
    FinishAction,
    IPythonOutputObservation,
    MessageAction,
    State,
)
from .llm import OllamaClient
from .runtime import DockerRuntime

STRATEGIES = ("single", "review", "rescue")

REVIEWER_ROLE = """\
YOUR ROLE: you are the REVIEWER. Another engineer (the coder) says the task \
below is done. Your job is to check their change, not to make it.
- Do NOT edit or delete existing files. Any change you make to them is undone.
- Run the tests and read the changed code.
- Reject fixes that special-case test inputs, hardcode expected values, or \
edit the tests.
- You may write extra checks in new files named review_*.py.
- End with exactly one of:
<finish>APPROVE: one-line reason</finish>
<finish>REJECT: what is wrong and how to fix it</finish>
"""

REVIEW_BRIEF = """\
Please review this change.

THE TASK THE CODER WAS GIVEN:
{task}

THE CODER'S SUMMARY: {summary}

THE CODER'S CHANGES:
{diff}"""

RESCUER_ROLE = """\
YOUR ROLE: you are taking over a task from another engineer who got stuck. \
The files may contain their partial, possibly broken, changes. Look at the \
current files and run the tests first. Undo broken changes if needed, and do \
not repeat an approach that already failed.
"""

RESCUE_BRIEF = """\
{task}

A previous attempt got stuck ({signals}).

ITS CHANGES SO FAR (diff against the original files):
{diff}

ITS LAST ERROR OUTPUT:
{last_error}

ITS LAST ACTIONS AND WHAT HAPPENED (these did not work):
{attempts}"""


def tree_diff(before: dict[str, str], after: dict[str, str], limit: int = 3000) -> str:
    parts = []
    for path in sorted(set(before) | set(after)):
        a, b = before.get(path), after.get(path)
        if a == b:
            continue
        parts.append("".join(difflib.unified_diff(
            (a or "").splitlines(keepends=True), (b or "").splitlines(keepends=True),
            fromfile=f"a/{path}" if a is not None else "/dev/null",
            tofile=f"b/{path}" if b is not None else "/dev/null",
        )))
    return truncate("".join(parts), limit) or "(no changes)"


def _last_finish(state: State, agent: str) -> FinishAction | None:
    for e in reversed(state.stream.view(agent)):
        if isinstance(e, FinishAction):
            return e
    return None


def _last_error(state: State, agent: str) -> str:
    for e in reversed(state.stream.view(agent)):
        if isinstance(e, (CmdOutputObservation, IPythonOutputObservation)) and e.exit_code != 0:
            return truncate(e.content.strip(), 1500)
    return "(none)"


def _last_attempts(state: State, agent: str, n: int = 3) -> str:
    """The agent's last actions and the first line of each result: facts only.

    The previous agent's reasoning is deliberately left out. In testing, passing
    its thoughts along handed its mistaken belief to the rescuer, which then
    repeated the same loop.
    """
    from .agent import render_action
    from .events import Action, Observation

    view = state.stream.view(agent)
    lines = []
    for i, e in enumerate(view):
        if isinstance(e, Action) and e.source == "agent" and not isinstance(e, FinishAction):
            nxt = view[i + 1] if i + 1 < len(view) else None
            body = render_action(e).split("\n", 1)[1] if e.thought else render_action(e)
            result = nxt.content.strip().splitlines()[0][:200] if isinstance(nxt, Observation) and nxt.content.strip() else "(no output)"
            lines.append(f"{truncate(body.strip(), 300)}\n  -> {result}")
    return "\n".join(lines[-n:]) or "(none)"


def _restore(runtime: DockerRuntime, before: dict[str, str], after: dict[str, str]) -> list[str]:
    """Undo changes to files that existed in `before`. Returns what was restored."""
    restored = []
    for path, content in before.items():
        if after.get(path) != content:
            runtime.write_file(path, content)
            restored.append(path)
    return restored


def make_agents(
    strategy: str, llm: OllamaClient, edit_mode: str, use_example: bool, spotlight: bool = False
) -> dict[str, CodeActAgent]:
    agents = {"coder": CodeActAgent(llm, edit_mode=edit_mode, use_example=use_example, name="coder",
                                    spotlight=spotlight)}
    if strategy == "review":
        agents["reviewer"] = CodeActAgent(
            llm, edit_mode=edit_mode, use_example=False, name="reviewer", role_prompt=REVIEWER_ROLE,
            spotlight=spotlight,
        )
    elif strategy == "rescue":
        agents["rescuer"] = CodeActAgent(
            llm, edit_mode=edit_mode, use_example=use_example, name="rescuer", role_prompt=RESCUER_ROLE,
            spotlight=spotlight,
        )
    elif strategy != "single":
        raise ValueError(f"unknown strategy {strategy!r}; choose from {STRATEGIES}")
    return agents


def run_strategy(
    strategy: str,
    task: str,
    agents: dict[str, CodeActAgent],
    runtime: DockerRuntime,
    max_steps: int,
    on_event: Callable[[Event], None] | None = None,
    max_reviews: int = 2,
    review_steps: int = 5,
    trouble_threshold: int = 2,
    guard=None,
) -> State:
    state = State()
    if on_event:
        state.stream.subscribe(on_event)
    coder = agents["coder"]
    initial = runtime.read_tree() if strategy != "single" else {}
    state.meta.update(strategy=strategy, reviews=0, rejections=0, reverted_edits=0, rescued=False)
    state.stream.add(MessageAction(source="user", agent="coder", content=task))

    if strategy == "single":
        state.finish_reason = drive(state, coder, runtime, max_steps, guard=guard)
        return state

    if strategy == "rescue":
        reason = drive(state, coder, runtime, max_steps,
                       monitor=TroubleMonitor(threshold=trouble_threshold), guard=guard)
        if reason != "escalate":
            state.finish_reason = reason
            return state
        if max_steps - state.steps < 2:
            state.finish_reason = "max_steps"
            return state
        signals = state.meta.get("trouble", {}).get("coder", [])
        brief = RESCUE_BRIEF.format(
            task=task,
            signals=", ".join(signals).replace("_", " "),
            diff=tree_diff(initial, runtime.read_tree()),
            last_error=_last_error(state, "coder"),
            attempts=_last_attempts(state, "coder"),
        )
        state.meta["rescued"] = True
        state.meta["rescued_at_step"] = state.steps
        state.stream.add(AgentDelegateAction(agent="coder", target="rescuer", task=brief,
                                             reason="coder got stuck"))
        state.stream.add(MessageAction(source="user", agent="rescuer", content=brief))
        reason = drive(state, agents["rescuer"], runtime, max_steps, guard=guard)
        done = _last_finish(state, "rescuer")
        state.stream.add(AgentDelegateObservation(
            agent="coder", target="rescuer", outcome=reason,
            content=done.summary if done else f"The rescuer stopped: {reason}.",
        ))
        state.finish_reason = reason
        return state

    # review
    while True:
        reason = drive(state, coder, runtime, max_steps, guard=guard)
        remaining = max_steps - state.steps
        if reason != "finished" or state.meta["reviews"] >= max_reviews or remaining < 2:
            state.finish_reason = reason
            return state

        state.meta["reviews"] += 1
        before = runtime.read_tree()
        done = _last_finish(state, "coder")
        brief = REVIEW_BRIEF.format(task=task, summary=done.summary if done else "",
                                    diff=tree_diff(initial, before))
        state.stream.add(AgentDelegateAction(agent="coder", target="reviewer", task=brief,
                                             reason="coder finished"))
        state.stream.add(MessageAction(source="user", agent="reviewer", content=brief))
        r_reason = drive(state, agents["reviewer"], runtime,
                         state.steps + min(review_steps, remaining), guard=guard)

        restored = _restore(runtime, before, runtime.read_tree())
        state.meta["reverted_edits"] += len(restored)
        verdict = _last_finish(state, "reviewer")
        text = verdict.summary.strip() if (verdict and r_reason == "finished") else ""
        # No clear verdict (budget ran out, bad format) counts as approval:
        # the reviewer should only block with a concrete reason.
        rejected = text.upper().startswith("REJECT")
        note = f"\n(The reviewer's edits to {', '.join(restored)} were undone.)" if restored else ""
        state.stream.add(AgentDelegateObservation(
            agent="coder", target="reviewer", outcome="rejected" if rejected else "approved",
            content=(text or "No verdict; treated as approved.") + note
            + ("\nFix the problem the reviewer describes, check it, then finish again." if rejected else ""),
        ))
        if not rejected:
            state.finish_reason = "finished"
            return state
        state.meta["rejections"] += 1
