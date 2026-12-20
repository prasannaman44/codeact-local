"""The Docker sandbox that turns actions into observations.

One container per task. The task's workspace folder on the host is mounted at
/workspace, the agent skills are mounted read-only at /opt/codeact, and by
default the container has no network, 1 CPU and 1 GB of memory. Commands go
in with `docker exec`, so the model never runs anything on the host.

Unlike OpenHands, each action runs in a fresh process: there is no persistent
bash session or Jupyter kernel. Only files carry state between steps. That
keeps the runtime small and makes every step reproducible.
"""

from __future__ import annotations

import shutil
import subprocess
import uuid
from pathlib import Path

from .events import (
    Action,
    CmdOutputObservation,
    CmdRunAction,
    ErrorObservation,
    IPythonOutputObservation,
    IPythonRunAction,
    Observation,
)

SANDBOX_DIR = Path(__file__).parent / "sandbox"
LABEL = "codeact-local=1"
MAX_OUTPUT_BYTES = 100_000


class SandboxError(RuntimeError):
    pass


def docker_available() -> bool:
    if shutil.which("docker") is None:
        return False
    r = subprocess.run(["docker", "info"], capture_output=True)
    return r.returncode == 0


class DockerRuntime:
    def __init__(
        self,
        workspace: Path,
        image: str = "python:3.12-slim",
        timeout: int = 30,
        network: bool = False,
        memory: str = "1g",
        cpus: str = "1",
    ) -> None:
        self.workspace = Path(workspace).resolve()
        self.image = image
        self.timeout = timeout
        self.network = network
        self.memory = memory
        self.cpus = cpus
        self.name = f"codeact-{uuid.uuid4().hex[:10]}"
        self._started = False

    # ------------------------------------------------------------ lifecycle

    def start(self) -> "DockerRuntime":
        self.workspace.mkdir(parents=True, exist_ok=True)
        cmd = [
            "docker", "run", "-d", "--rm",
            "--name", self.name,
            "--label", LABEL,
            "--memory", self.memory,
            "--cpus", self.cpus,
            "--pids-limit", "256",
            "-v", f"{self.workspace}:/workspace",
            "-v", f"{SANDBOX_DIR}:/opt/codeact:ro",
            "-e", "PYTHONPATH=/opt/codeact",
            "-e", "PYTHONDONTWRITEBYTECODE=1",
            "-w", "/workspace",
        ]
        if not self.network:
            cmd += ["--network", "none"]
        cmd += [self.image, "sleep", "infinity"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise SandboxError(f"Could not start sandbox: {r.stderr.strip()}")
        self._started = True
        return self

    def stop(self) -> None:
        if self._started:
            subprocess.run(["docker", "rm", "-f", self.name], capture_output=True)
            self._started = False

    def __enter__(self) -> "DockerRuntime":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    # ------------------------------------------------------------ execution

    def exec(self, argv: list[str], stdin: str | None = None, timeout: int | None = None) -> tuple[int, str]:
        """Run argv in the container; return (exit_code, combined output)."""
        t = timeout or self.timeout
        cmd = ["docker", "exec", *(["-i"] if stdin is not None else []), self.name]
        cmd += ["timeout", "-k", "2", str(t), *argv]
        try:
            r = subprocess.run(
                cmd,
                input=stdin.encode() if stdin is not None else None,
                capture_output=True,
                timeout=t + 10,
            )
        except subprocess.TimeoutExpired:
            return 124, f"[Command timed out after {t}s]"
        out = (r.stdout + r.stderr)[:MAX_OUTPUT_BYTES].decode(errors="replace")
        if r.returncode == 124:
            out += f"\n[Command timed out after {t}s]"
        return r.returncode, out

    def run(self, action: Action) -> Observation:
        if isinstance(action, CmdRunAction):
            code, out = self.exec(["bash", "-c", action.command])
            return CmdOutputObservation(content=out, command=action.command, exit_code=code)
        if isinstance(action, IPythonRunAction):
            path = f"/tmp/cell_{uuid.uuid4().hex[:8]}.py"
            code, out = self.exec(["sh", "-c", f"cat > {path}"], stdin=action.code)
            if code != 0:
                return ErrorObservation(content=f"Could not write the code cell: {out}")
            code, out = self.exec(["python", "-u", "/opt/codeact/run_cell.py", path])
            return IPythonOutputObservation(content=out, exit_code=code)
        return ErrorObservation(content=f"The runtime cannot run {type(action).__name__}.")

    def write_file(self, rel_path: str, content: str) -> None:
        """Write a file into the workspace from the host side (used for grading)."""
        p = self.workspace / rel_path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)


def cleanup_containers() -> int:
    """Remove any sandboxes left behind by a crashed run."""
    r = subprocess.run(
        ["docker", "ps", "-aq", "--filter", f"label={LABEL}"], capture_output=True, text=True
    )
    ids = r.stdout.split()
    if ids:
        subprocess.run(["docker", "rm", "-f", *ids], capture_output=True)
    return len(ids)
