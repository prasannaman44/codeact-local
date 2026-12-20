"""The loop that runs an agent against a runtime until it finishes."""

from __future__ import annotations

from typing import Callable

from .agent import CodeActAgent
from .events import (
    Action,
    CmdRunAction,
    Event,
    FinishAction,
    IPythonRunAction,
    MessageAction,
    Observation,
    State,
)
from .llm import LLMError
from .runtime import DockerRuntime

REPEAT_NOTE = (
    "\n[Note: this is the same action as your previous one. If it did not work, "
    "do not repeat it again: look at the file and try something different.]"
)

NO_HUMAN = (
    "There is no human to reply. Continue working by taking an action in "
    "<bash>, <python> or <finish> tags."
)


def _signature(a: Action) -> str:
    if isinstance(a, CmdRunAction):
        return "bash:" + a.command.strip()
    if isinstance(a, IPythonRunAction):
        return "python:" + a.code.strip()
    return type(a).__name__


def run_agent(
    task: str,
    agent: CodeActAgent,
    runtime: DockerRuntime,
    max_steps: int = 20,
    on_event: Callable[[Event], None] | None = None,
) -> State:
    state = State()
    if on_event:
        state.stream.subscribe(on_event)
    state.stream.add(MessageAction(source="user", content=task))

    idle_replies = 0
    last_sig, repeats = "", 0  # for loop detection

    while state.steps < max_steps:
        state.steps += 1
        try:
            action = agent.step(state)
        except LLMError as e:
            state.finish_reason, state.error = "error", str(e)
            return state
        state.stream.add(action)

        if isinstance(action, FinishAction):
            state.finish_reason = "finished"
            return state

        if isinstance(action, MessageAction):
            idle_replies += 1
            if idle_replies >= 3:
                state.finish_reason = "no_action"
                return state
            state.stream.add(MessageAction(source="user", content=NO_HUMAN))
            continue
        idle_replies = 0

        obs: Observation = runtime.run(action)

        # Small models get stuck repeating one action. Warn on the first repeat,
        # stop on the third identical action in a row.
        sig = _signature(action)
        repeats = repeats + 1 if sig == last_sig else 0
        last_sig = sig
        if repeats >= 1:
            obs.content += REPEAT_NOTE
        state.stream.add(obs)
        if repeats >= 2:
            state.finish_reason = "stuck"
            return state

    state.finish_reason = "max_steps"
    return state
