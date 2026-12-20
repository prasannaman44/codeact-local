"""Actions, observations and the event stream.

Everything the agent does is an Action; everything the sandbox (or a human)
sends back is an Observation. Both go into a single chronological
EventStream, which is the agent's whole memory. This follows the event-stream
design of the OpenDevin/OpenHands paper (arXiv 2407.16741, section 2.1).
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable


@dataclass(kw_only=True)
class Event:
    source: str = "agent"  # "agent", "user" or "environment"
    agent: str = "coder"  # whose conversation this event belongs to
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["type"] = type(self).__name__
        return d


# ---------------------------------------------------------------- actions


@dataclass(kw_only=True)
class Action(Event):
    thought: str = ""  # free text the model wrote before the action
    raw: str = ""  # the full model response, replayed into the prompt


@dataclass(kw_only=True)
class CmdRunAction(Action):
    command: str


@dataclass(kw_only=True)
class IPythonRunAction(Action):
    code: str


@dataclass(kw_only=True)
class MessageAction(Action):
    content: str


@dataclass(kw_only=True)
class FinishAction(Action):
    summary: str = ""


@dataclass(kw_only=True)
class AgentDelegateAction(Action):
    """Hands a subtask to another agent (paper, section 2.4)."""

    source: str = "controller"
    target: str
    task: str
    reason: str = ""


# ----------------------------------------------------------- observations


@dataclass(kw_only=True)
class Observation(Event):
    source: str = "environment"
    content: str


@dataclass(kw_only=True)
class CmdOutputObservation(Observation):
    command: str
    exit_code: int


@dataclass(kw_only=True)
class IPythonOutputObservation(Observation):
    exit_code: int


@dataclass(kw_only=True)
class ErrorObservation(Observation):
    pass


@dataclass(kw_only=True)
class AgentDelegateObservation(Observation):
    """What a delegate reported back."""

    target: str
    outcome: str  # approved | rejected | took_over | ...


# ------------------------------------------------------------ event stream


class EventStream:
    """An append-only list of events that other parts can subscribe to."""

    def __init__(self) -> None:
        self.events: list[Event] = []
        self._subscribers: list[Callable[[Event], None]] = []

    def subscribe(self, fn: Callable[[Event], None]) -> None:
        self._subscribers.append(fn)

    def add(self, event: Event) -> Event:
        self.events.append(event)
        for fn in self._subscribers:
            fn(event)
        return event

    def actions(self, agent: str | None = None) -> list[Action]:
        return [
            e for e in self.events
            if isinstance(e, Action) and e.source == "agent" and (agent is None or e.agent == agent)
        ]

    def view(self, agent: str) -> list[Event]:
        """The events one agent sees: only its own conversation."""
        return [e for e in self.events if e.agent == agent]

    def __iter__(self):
        return iter(self.events)

    def __len__(self) -> int:
        return len(self.events)

    def save_jsonl(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as f:
            for e in self.events:
                f.write(json.dumps(e.to_dict()) + "\n")


EVENT_TYPES = {
    cls.__name__: cls
    for cls in (
        CmdRunAction, IPythonRunAction, MessageAction, FinishAction, AgentDelegateAction,
        CmdOutputObservation, IPythonOutputObservation, ErrorObservation,
        AgentDelegateObservation,
    )
}


def load_jsonl(path: Path) -> list[Event]:
    """Read a saved trajectory back into event objects."""
    events = []
    for line in path.read_text().splitlines():
        if line.strip():
            d = json.loads(line)
            events.append(EVENT_TYPES[d.pop("type")](**d))
    return events


@dataclass
class State:
    """Everything the controller tracks for one run."""

    stream: EventStream = field(default_factory=EventStream)
    steps: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    llm_seconds: float = 0.0
    format_fallbacks: int = 0  # responses with no tag that we parsed from a code fence
    finish_reason: str = ""  # finished | max_steps | stuck | no_action | error
    error: str = ""
    meta: dict = field(default_factory=dict)  # strategy bookkeeping (reviews, rescues, ...)
