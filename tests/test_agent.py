from codeact_local.agent import CodeActAgent, parse_action, render_action, truncate
from codeact_local.events import (
    CmdOutputObservation,
    CmdRunAction,
    FinishAction,
    IPythonRunAction,
    MessageAction,
    State,
)


def test_parse_bash_with_thought():
    a, fb = parse_action("Let me look.\n<bash>\nls -la\n</bash>")
    assert isinstance(a, CmdRunAction) and not fb
    assert a.command == "ls -la"
    assert a.thought == "Let me look."


def test_parse_unclosed_tag_after_stop_sequence():
    # The closing tag is a stop sequence, so Ollama cuts it off.
    a, _ = parse_action("<python>\nopen_file('x.py')\n")
    assert isinstance(a, IPythonRunAction)
    assert a.code.strip() == "open_file('x.py')"


def test_parse_strips_code_fence_inside_tag():
    a, _ = parse_action("<bash>\n```bash\npython t.py\n```\n</bash>")
    assert a.command == "python t.py"


def test_parse_first_action_wins():
    a, _ = parse_action("<bash>echo 1</bash> then <python>print(2)</python>")
    assert isinstance(a, CmdRunAction) and a.command == "echo 1"


def test_parse_finish():
    a, _ = parse_action("Done.\n<finish>Fixed the sign.</finish>")
    assert isinstance(a, FinishAction) and a.summary == "Fixed the sign."


def test_parse_fallback_to_code_fence():
    a, fb = parse_action("I will run:\n```python\nprint(1)\n```")
    assert isinstance(a, IPythonRunAction) and fb
    assert a.code.strip() == "print(1)"


def test_parse_plain_text_is_message():
    a, fb = parse_action("I think the bug is on line 3.")
    assert isinstance(a, MessageAction) and not fb


def test_render_round_trip():
    a, _ = parse_action("<bash>\nls\n</bash>")
    assert parse_action(render_action(a))[0].command == "ls"


def test_truncate_keeps_head_and_tail():
    t = truncate("a" * 50 + "b" * 50, 20)
    assert t.startswith("a" * 10) and t.endswith("b" * 10) and "cut" in t


class _NoLLM:
    pass


def test_condense_keeps_task_and_recent_turns():
    agent = CodeActAgent(_NoLLM(), max_history_chars=600, use_example=False)
    state = State()
    state.stream.add(MessageAction(source="user", content="TASK"))
    for i in range(30):
        state.stream.add(CmdRunAction(command=f"echo {i}"))
        state.stream.add(CmdOutputObservation(content="x" * 50, command=f"echo {i}", exit_code=0))
    msgs = agent.build_messages(state)
    assert msgs[0]["role"] == "system"
    assert msgs[1]["content"].startswith("TASK") and "removed" in msgs[1]["content"]
    assert msgs[2]["role"] == "assistant"
    assert "echo 29" in msgs[-2]["content"]
    assert sum(len(m["content"]) for m in msgs[1:]) < 800


class _FakeLLM:
    """Replays canned replies, so the controller can be tested without a model."""

    def __init__(self, replies):
        self.replies = list(replies)

    def chat(self, messages, stop=None, json_schema=None):
        from codeact_local.llm import LLMResponse
        return LLMResponse(self.replies.pop(0), 10, 5, 0.01)


class _EchoRuntime:
    def run(self, action):
        return CmdOutputObservation(content="ok", command=action.command, exit_code=0)


def test_controller_warns_then_stops_on_repeats():
    from codeact_local.controller import run_agent

    agent = CodeActAgent(_FakeLLM(["<bash>ls</bash>"] * 5), use_example=False)
    state = run_agent("task", agent, _EchoRuntime(), max_steps=10)
    assert state.finish_reason == "stuck" and state.steps == 3
    obs = [e for e in state.stream if isinstance(e, CmdOutputObservation)]
    assert "same action" not in obs[0].content and "same action" in obs[1].content


def test_controller_nudges_when_no_action_then_finishes():
    from codeact_local.controller import run_agent

    agent = CodeActAgent(_FakeLLM(["hmm", "<finish>done</finish>"]), use_example=False)
    state = run_agent("task", agent, _EchoRuntime(), max_steps=10)
    assert state.finish_reason == "finished" and state.steps == 2
    assert state.prompt_tokens == 20


def test_prompt_never_ends_with_raw_tool_output():
    # Ollama appends " /no_think" to the last user message; it must not land in file content.
    from codeact_local.agent import END_OF_TURN

    agent = CodeActAgent(_NoLLM(), use_example=False)
    state = State()
    state.stream.add(MessageAction(source="user", content="TASK"))
    state.stream.add(CmdRunAction(command="cat a.py"))
    state.stream.add(CmdOutputObservation(content="return x", command="cat a.py", exit_code=0))
    msgs = agent.build_messages(state)
    assert msgs[-1]["content"].endswith(END_OF_TURN)
    assert "return x" + END_OF_TURN in msgs[-1]["content"]
