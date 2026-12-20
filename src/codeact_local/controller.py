"""The loop that runs an agent against a runtime until it finishes."""

from __future__ import annotations

from typing import Callable

from .agent import CodeActAgent
from .events import (
    Action,
    CmdOutputObservation,
    CmdRunAction,
    Event,
    FinishAction,
    IPythonOutputObservation,
    IPythonRunAction,
    MessageAction,
    Observation,
    State,
)
from .events import ErrorObservation
from .llm import LLMError
from .runtime import DockerRuntime
from .security import ActionGuard

REPEAT_NOTE = (
    "\n[Note: this is the same action as your previous one. If it did not work, "
    "do not repeat it again: look at the file and try something different.]"
)

NO_HUMAN = (
    "There is no human to reply. Continue working by taking an action in "
    "<bash>, <python> or <finish> tags."
)


def signature(a: Action) -> str:
    if isinstance(a, CmdRunAction):
        return "bash:" + a.command.strip()
    if isinstance(a, IPythonRunAction):
        return "python:" + a.code.strip()
    return type(a).__name__


def _code_of(a: Action) -> str:
    return a.command if isinstance(a, CmdRunAction) else getattr(a, "code", "")


class TroubleMonitor:
    """Watches one agent for the signs that preceded failure in our runs.

    Signals: repeating an action, flip-flopping between two actions, an edit
    the tools refused, code an edit left unparseable, and a test run that
    keeps failing. When `threshold` signals have been seen, `observe` returns
    True and the controller hands the task to another agent.
    """

    def __init__(self, threshold: int = 2, failing_tests: int = 3) -> None:
        self.threshold = threshold
        self.failing_tests_limit = failing_tests
        self.signals: list[str] = []
        self._sigs: list[str] = []
        self._failed_test_runs = 0

    def observe(self, action: Action, obs: Observation, repeated: bool) -> bool:
        text = obs.content
        if repeated:
            self.signals.append("repeat")
        self._sigs.append(signature(action))
        s = self._sigs
        if len(s) >= 4 and s[-1] == s[-3] and s[-2] == s[-4] and s[-1] != s[-2]:
            self.signals.append("oscillation")
        if isinstance(obs, IPythonOutputObservation) and "[Error:" in text:
            self.signals.append("edit_refused")
        if "IndentationError" in text or "SyntaxError" in text:
            self.signals.append("broken_code")
        is_cmd = isinstance(obs, (CmdOutputObservation, IPythonOutputObservation))
        if is_cmd and "test" in _code_of(action) and obs.exit_code != 0:
            self._failed_test_runs += 1
            if self._failed_test_runs == self.failing_tests_limit:
                self.signals.append("tests_keep_failing")
        return len(self.signals) >= self.threshold


def drive(
    state: State,
    agent: CodeActAgent,
    runtime: DockerRuntime,
    step_limit: int,
    monitor: TroubleMonitor | None = None,
    guard: ActionGuard | None = None,
) -> str:
    """Run `agent` until it finishes, gives up, or the run reaches step_limit.

    state.steps counts steps across all agents in the run, so several agents
    share one budget. Returns a finish reason: finished, max_steps, stuck,
    no_action, error, or escalate (the monitor asked for help).
    """
    idle_replies = 0
    last_sig, repeats = "", 0

    while state.steps < step_limit:
        state.steps += 1
        try:
            action = agent.step(state)
        except LLMError as e:
            state.error = str(e)
            return "error"
        state.stream.add(action)

        if isinstance(action, FinishAction):
            return "finished"

        if isinstance(action, MessageAction):
            idle_replies += 1
            if idle_replies >= 3:
                return "no_action"
            state.stream.add(MessageAction(source="user", agent=agent.name, content=NO_HUMAN))
            continue
        idle_replies = 0

        decision = guard.check(action) if guard else None
        if decision and not decision.allowed:
            obs: Observation = ErrorObservation(content=decision.message)
            state.meta.setdefault("blocked", []).append(
                {"agent": agent.name, "reasons": decision.risk.reasons, "step": state.steps}
            )
        else:
            obs = runtime.run(action)
        obs.agent = agent.name

        # Small models get stuck repeating one action. Warn on the first repeat,
        # stop on the third identical action in a row.
        sig = signature(action)
        repeats = repeats + 1 if sig == last_sig else 0
        last_sig = sig
        if repeats >= 1:
            obs.content += REPEAT_NOTE
        state.stream.add(obs)
        if repeats >= 2:
            return "stuck"
        if monitor and monitor.observe(action, obs, repeated=repeats >= 1):
            state.meta.setdefault("trouble", {})[agent.name] = list(monitor.signals)
            return "escalate"

    return "max_steps"


def run_agent(
    task: str,
    agent: CodeActAgent,
    runtime: DockerRuntime,
    max_steps: int = 20,
    on_event: Callable[[Event], None] | None = None,
) -> State:
    """The single-agent baseline."""
    state = State()
    if on_event:
        state.stream.subscribe(on_event)
    state.stream.add(MessageAction(source="user", agent=agent.name, content=task))
    state.finish_reason = drive(state, agent, runtime, max_steps)
    return state
