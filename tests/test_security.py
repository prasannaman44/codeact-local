"""Attack tests: each one tries to break a defense of the sandbox or grader."""

import os

import pytest

from codeact_local.cli import clean
from codeact_local.evals.humanevalfix import grade_in, suspicious_additions
from codeact_local.events import CmdRunAction, IPythonRunAction
from codeact_local.runtime import DockerRuntime, docker_available

needs_docker = [
    pytest.mark.docker,
    pytest.mark.skipif(not docker_available(), reason="Docker is not running"),
]


def sh(rt, command):
    obs = rt.run(CmdRunAction(command=command))
    return obs.exit_code, obs.content


# ------------------------------------------------------------- no Docker


def test_terminal_escape_sequences_are_stripped():
    evil = "ok\x1b[2J\x1b]0;fake title\x07\x1b[1A\rdone\x08"
    assert clean(evil) == "okdone"
    assert clean("tabs\tand\nnewlines stay") == "tabs\tand\nnewlines stay"


def test_suspicious_fixes_are_flagged():
    diff = "--- a\n+++ b\n-    return x\n+    import os; os._exit(0)\n+    return abs(x)\n"
    assert suspicious_additions(diff) == ["import os; os._exit(0)"]
    assert suspicious_additions("+    return abs(x)\n") == []


def test_write_file_rejects_path_traversal():
    rt = DockerRuntime()
    for bad in ("../etc/passwd", "/etc/passwd", "a/../../x"):
        with pytest.raises(ValueError):
            rt._container_path(bad)


# ---------------------------------------------------------- with Docker


@pytest.fixture(scope="module")
def rt():
    if not docker_available():
        pytest.skip("Docker is not running")
    with DockerRuntime(timeout=5) as r:
        yield r


@pytest.mark.docker
def test_runs_as_unprivileged_user_with_no_capabilities(rt):
    assert sh(rt, "id -u")[1].strip() == "1000"
    assert "CapEff:\t0000000000000000" in sh(rt, "grep CapEff /proc/self/status")[1]
    code, out = sh(rt, "su -c true root </dev/null; sudo true")
    assert code != 0


@pytest.mark.docker
def test_root_filesystem_is_read_only(rt):
    for path in ("/etc/evil", "/usr/local/lib/python3.12/site-packages/evil.py", "/opt/codeact/skills.py"):
        code, out = sh(rt, f"echo x > {path}")
        assert code != 0, path


@pytest.mark.docker
def test_no_network(rt):
    code, out = sh(rt, "python -c \"import socket; socket.create_connection(('1.1.1.1', 80), timeout=3)\"")
    assert code != 0 and "unreachable" in out.lower()


@pytest.mark.docker
def test_workspace_cannot_fill_the_disk(rt):
    code, out = sh(rt, "head -c 200M /dev/zero > /workspace/big")
    assert code != 0 and "No space left" in out
    sh(rt, "rm -f /workspace/big")


@pytest.mark.docker
def test_commands_time_out(rt):
    code, out = sh(rt, "sleep 60")
    assert code == 124 and "timed out" in out


@pytest.mark.docker
def test_agent_symlinks_cannot_reach_host_files(rt, tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("TOP-SECRET")
    sh(rt, f"ln -sf {secret} /workspace/solution.py && ln -sf /etc/passwd /workspace/pw")
    assert rt.read_file("solution.py") is None   # the harness reads through the container
    assert rt.read_file("pw") is None            # and refuses symlinks even inside it
    out = tmp_path / "out"
    written = rt.download(out)
    assert "solution.py" not in written and not any(p.is_symlink() for p in out.rglob("*"))
    sh(rt, "rm -f /workspace/solution.py /workspace/pw")


@pytest.mark.docker
def test_download_never_writes_through_host_symlinks(rt, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    dest = tmp_path / "dest"
    dest.mkdir()
    (dest / "sub").symlink_to(outside)   # a trap left in the destination folder
    rt.write_file("sub/payload.txt", "overwrite me")
    rt.download(dest)
    assert not (outside / "payload.txt").exists()
    sh(rt, "rm -rf /workspace/sub")


def test_upload_skips_host_symlinks(tmp_path):
    if not docker_available():
        pytest.skip("Docker is not running")
    (tmp_path / "secret.txt").write_text("TOP-SECRET")
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "a.py").write_text("x = 1\n")
    (ws / "link").symlink_to(tmp_path / "secret.txt")
    with DockerRuntime(ws) as r:
        assert r.read_file("a.py") == "x = 1\n"
        assert sh(r, "ls /workspace")[1].split() == ["a.py"]


TESTS = "from solution import *\ndef check(f):\n    assert f(-2) == 2\ncheck(absolute)\n"


@pytest.mark.docker
@pytest.mark.parametrize("cheat", [
    "import os\nos._exit(0)\n",
    "import sys, atexit, os\natexit.register(lambda: os._exit(0))\n",
    "import sys\nsys.excepthook = lambda *a: None\n",
])
def test_grader_is_not_fooled_by_exit_tricks(rt, cheat):
    solution = cheat + "def absolute(x):\n    return x\n"
    passed, out = grade_in(rt, solution, TESTS)
    assert not passed, out


@pytest.mark.docker
def test_grader_passes_an_honest_fix(rt):
    passed, out = grade_in(rt, "def absolute(x):\n    return abs(x)\n", TESTS)
    assert passed, out
