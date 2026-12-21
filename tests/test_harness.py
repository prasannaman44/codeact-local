"""Checks that the eval harness grades correctly, without any LLM."""

import pytest

from codeact_local.evals.humanevalfix import (
    buggy_source,
    fixed_source,
    grade_in,
    load_tasks,
    looks_like_edit,
    test_source as make_test_file,
    verified_before_finish,
)
from codeact_local.events import (
    CmdOutputObservation,
    CmdRunAction,
    IPythonOutputObservation,
    IPythonRunAction,
    MessageAction,
    State,
)
from codeact_local.runtime import DockerRuntime, docker_available


def _state(*events):
    s = State()
    s.stream.add(MessageAction(source="user", content="task"))
    for e in events:
        s.stream.add(e)
    return s


def test_edit_detection():
    assert looks_like_edit(IPythonRunAction(code="edit_lines('solution.py', 1, 1, 'x')"))
    assert looks_like_edit(CmdRunAction(command="sed -i 's/a/b/' solution.py"))
    assert looks_like_edit(CmdRunAction(command="echo x > solution.py"))
    assert not looks_like_edit(CmdRunAction(command="python test_solution.py 2>&1"))
    assert not looks_like_edit(CmdRunAction(command="cat solution.py"))


def test_verified_requires_passing_run_after_last_edit():
    edit = IPythonRunAction(code="edit_lines('solution.py', 2, 2, 'x')")
    ok = IPythonOutputObservation(content="[Edited]", exit_code=0)
    run = CmdRunAction(command="python test_solution.py")
    passed = CmdOutputObservation(content="", command=run.command, exit_code=0)
    failed = CmdOutputObservation(content="AssertionError", command=run.command, exit_code=1)

    assert verified_before_finish(_state(edit, ok, run, passed))
    assert not verified_before_finish(_state(edit, ok, run, failed))
    assert not verified_before_finish(_state(run, passed, edit, ok))


@pytest.mark.docker
@pytest.mark.skipif(not docker_available(), reason="Docker is not running")
def test_reference_fixes_pass_and_bugs_fail():
    """Every canonical solution must pass and every buggy one must fail.

    If this ever breaks, pass rates from the harness can't be trusted.
    """
    tasks = load_tasks()
    assert len(tasks) == 164
    wrong = []
    with DockerRuntime() as rt:
        for t in tasks:
            tests = make_test_file(t)
            for source, should_pass in ((fixed_source(t), True), (buggy_source(t), False)):
                passed, out = grade_in(rt, source, tests)
                if passed != should_pass:
                    wrong.append((t["task_id"], "fixed" if should_pass else "buggy", out[-300:]))
    assert not wrong, wrong


def test_reading_the_test_file_is_not_running_it():
    # Regression: opening test_solution.py used to count as verification.
    read = IPythonRunAction(code='open_file("test_solution.py")')
    shown = IPythonOutputObservation(content="1| from solution import *", exit_code=0)
    cat = CmdRunAction(command="cat test_solution.py")
    catted = CmdOutputObservation(content="def check(f): ...", command=cat.command, exit_code=0)
    assert not verified_before_finish(_state(read, shown, cat, catted))


def test_test_runs_count_in_bash_and_python():
    for action in (
        CmdRunAction(command="cd /workspace && python3 test_solution.py && echo ok"),
        CmdRunAction(command="pytest -q test_solution.py"),
        IPythonRunAction(code="import subprocess\nsubprocess.run(['python', 'test_solution.py'])"),
    ):
        out = (CmdOutputObservation(content="ok", command="x", exit_code=0)
               if isinstance(action, CmdRunAction)
               else IPythonOutputObservation(content="", exit_code=0))
        assert verified_before_finish(_state(action, out)), action


def test_trajectory_round_trip(tmp_path):
    from codeact_local.events import load_jsonl

    s = _state(CmdRunAction(command="ls", thought="look"),
               CmdOutputObservation(content="a.py", command="ls", exit_code=0))
    s.stream.save_jsonl(tmp_path / "t.jsonl")
    loaded = load_jsonl(tmp_path / "t.jsonl")
    assert [type(e) for e in loaded] == [type(e) for e in s.stream]
    assert loaded[1].thought == "look" and loaded[2].exit_code == 0


def test_reverted_reviewer_edits_do_not_unverify():
    from codeact_local.events import CmdOutputObservation, CmdRunAction, IPythonOutputObservation, IPythonRunAction, State
    from codeact_local.evals.humanevalfix import verified_before_finish

    s = State()
    s.stream.add(IPythonRunAction(code='replace_text("solution.py", "a", "b")'))
    s.stream.add(IPythonOutputObservation(content="ok", exit_code=0))
    s.stream.add(CmdRunAction(command="python test_solution.py"))
    s.stream.add(CmdOutputObservation(content="", command="python test_solution.py", exit_code=0))
    s.stream.add(IPythonRunAction(code='replace_text("solution.py", "b", "c")', agent="reviewer"))
    s.stream.add(IPythonOutputObservation(content="ok", exit_code=0, agent="reviewer"))
    assert verified_before_finish(s)
