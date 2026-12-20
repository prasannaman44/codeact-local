"""Multi-agent orchestration, tested with scripted agents and a fake sandbox."""

from codeact_local.agent import CodeActAgent
from codeact_local.controller import TroubleMonitor
from codeact_local.events import (
    AgentDelegateAction,
    AgentDelegateObservation,
    CmdOutputObservation,
    CmdRunAction,
    IPythonOutputObservation,
    IPythonRunAction,
    MessageAction,
)
from codeact_local.llm import LLMResponse
from codeact_local.multiagent import run_strategy, tree_diff


class ScriptedLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []  # the messages each call was given

    def chat(self, messages, stop=None, json_schema=None):
        self.seen.append(messages)
        return LLMResponse(self.replies.pop(0), 10, 5, 0.01)


class FakeRuntime:
    """Bash commands: `write PATH TEXT` edits a file, `fail` exits 1, anything else exits 0.
    Python cells always report a refused edit."""

    def __init__(self, tree):
        self.tree = dict(tree)

    def run(self, action):
        if isinstance(action, IPythonRunAction):
            return IPythonOutputObservation(content="[Error: the text to replace was not found]", exit_code=0)
        cmd = action.command
        if cmd.startswith("write "):
            _, path, text = cmd.split(" ", 2)
            self.tree[path] = text
            return CmdOutputObservation(content="", command=cmd, exit_code=0)
        if cmd == "fail":
            return CmdOutputObservation(content="AssertionError", command=cmd, exit_code=1)
        return CmdOutputObservation(content="ok", command=cmd, exit_code=0)

    def read_tree(self):
        return dict(self.tree)

    def write_file(self, path, content):
        self.tree[path] = content


def agent(name, replies, role=""):
    return CodeActAgent(ScriptedLLM(replies), name=name, use_example=False, role_prompt=role)


def test_review_approves():
    coder = agent("coder", ["<bash>write a.py fixed</bash>", "<finish>fixed it</finish>"])
    reviewer = agent("reviewer", ["<bash>python test_a.py</bash>", "<finish>APPROVE: tests pass</finish>"])
    rt = FakeRuntime({"a.py": "bug"})
    s = run_strategy("review", "fix a.py", {"coder": coder, "reviewer": reviewer}, rt, max_steps=10)
    assert s.finish_reason == "finished" and s.meta["reviews"] == 1 and s.meta["rejections"] == 0
    # The reviewer starts fresh: its first prompt holds only the brief, with the diff.
    first = reviewer.llm.seen[0]
    assert len(first) == 2 and "-bug" in first[1]["content"] and "+fixed" in first[1]["content"]
    # The coder never sees the reviewer's own steps.
    assert all("python test_a.py" not in m["content"] for msgs in coder.llm.seen for m in msgs)


def test_review_rejects_then_coder_fixes():
    coder = agent("coder", [
        "<bash>write a.py hack</bash>", "<finish>done</finish>",
        "<bash>write a.py real</bash>", "<finish>done properly</finish>",
    ])
    reviewer = agent("reviewer", [
        "<finish>REJECT: hardcodes the test value</finish>",
        "<finish>APPROVE: good</finish>",
    ])
    rt = FakeRuntime({"a.py": "bug"})
    s = run_strategy("review", "fix", {"coder": coder, "reviewer": reviewer}, rt, max_steps=10)
    assert s.finish_reason == "finished" and s.meta["rejections"] == 1 and s.meta["reviews"] == 2
    assert rt.tree["a.py"] == "real"
    # The rejection reached the coder as a message from the reviewer.
    third_call = coder.llm.seen[2]
    assert "MESSAGE FROM THE REVIEWER" in third_call[-1]["content"]
    assert "hardcodes" in third_call[-1]["content"]


def test_reviewer_edits_are_undone():
    coder = agent("coder", ["<finish>done</finish>"])
    reviewer = agent("reviewer", ["<bash>write a.py sabotage</bash>", "<finish>APPROVE: fine</finish>"])
    rt = FakeRuntime({"a.py": "coder version"})
    s = run_strategy("review", "fix", {"coder": coder, "reviewer": reviewer}, rt, max_steps=10)
    assert rt.tree["a.py"] == "coder version" and s.meta["reverted_edits"] == 1


def test_review_shares_the_step_budget():
    coder = agent("coder", ["<bash>ls</bash>", "<bash>pwd</bash>", "<bash>id</bash>", "<finish>done</finish>"])
    reviewer = agent("reviewer", [f"<bash>echo {i}</bash>" for i in range(5)])
    s = run_strategy("review", "fix", {"coder": coder, "reviewer": reviewer},
                     FakeRuntime({}), max_steps=6)
    assert s.steps <= 6
    # The reviewer ran out of budget without a verdict, which counts as approval.
    obs = [e for e in s.stream if isinstance(e, AgentDelegateObservation)]
    assert obs and obs[0].outcome == "approved"


def test_rescue_hands_over_with_a_brief():
    coder = agent("coder", [
        "<bash>write a.py half-done</bash>",
        "<python>replace_text('a.py', 'x', 'y')</python>",   # refused edit: signal 1
        "<python>replace_text('a.py', 'x', 'y')</python>",   # repeat + refused: signals 2, 3
    ])
    rescuer = agent("rescuer", ["<bash>write a.py fixed</bash>", "<finish>fixed</finish>"])
    rt = FakeRuntime({"a.py": "bug"})
    s = run_strategy("rescue", "fix a.py", {"coder": coder, "rescuer": rescuer}, rt, max_steps=10)
    assert s.meta["rescued"] and s.finish_reason == "finished" and rt.tree["a.py"] == "fixed"
    assert any(isinstance(e, AgentDelegateAction) and e.target == "rescuer" for e in s.stream)
    brief = rescuer.llm.seen[0][1]["content"]
    assert "fix a.py" in brief and "+half-done" in brief and "edit refused" in brief
    assert "replace_text('a.py', 'x', 'y')" in brief and "[Error:" in brief
    assert s.steps == 5


def test_no_rescue_when_the_coder_is_fine():
    coder = agent("coder", ["<bash>write a.py fixed</bash>", "<finish>done</finish>"])
    rescuer = agent("rescuer", [])
    s = run_strategy("rescue", "fix", {"coder": coder, "rescuer": rescuer},
                     FakeRuntime({"a.py": "bug"}), max_steps=10)
    assert not s.meta["rescued"] and s.finish_reason == "finished" and rescuer.llm.seen == []


def test_monitor_spots_flip_flopping():
    m = TroubleMonitor(threshold=1)
    a, b = CmdRunAction(command="cat a.py"), CmdRunAction(command="edit")
    ok = CmdOutputObservation(content="", command="", exit_code=0)
    results = [m.observe(x, ok, repeated=False) for x in (a, b, a, b)]
    assert results == [False, False, False, True] and m.signals == ["oscillation"]


def test_tree_diff_shows_added_and_changed_files():
    d = tree_diff({"a.py": "x\n"}, {"a.py": "y\n", "b.py": "new\n"})
    assert "-x" in d and "+y" in d and "+new" in d and "/dev/null" in d


def test_single_strategy_matches_the_baseline():
    coder = agent("coder", ["<bash>ls</bash>", "<finish>ok</finish>"])
    s = run_strategy("single", "task", {"coder": coder}, FakeRuntime({}), max_steps=5)
    assert s.finish_reason == "finished" and s.steps == 2
    assert not any(isinstance(e, (AgentDelegateAction, AgentDelegateObservation)) for e in s.stream)
    assert isinstance(s.stream.events[0], MessageAction)
