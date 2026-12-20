"""The Docker sandbox that turns actions into observations.

One container per task. Commands go in with `docker exec`, so the model never
runs anything on the host. The threat model is a model that is buggy, confused
or manipulated (for example by a prompt injection in a file it reads), so the
sandbox assumes every command may be hostile:

- No host folder is mounted read-write. /workspace is a 64 MB in-memory disk
  inside the container. Files are copied in at start, and copied out only on
  request, through an extractor that accepts plain files and folders only.
  A symlink the agent creates can therefore only point inside the container,
  and the agent cannot fill the host's disk.
- The container runs as an unprivileged user, with every Linux capability
  dropped, no-new-privileges set, and a read-only root filesystem (only
  /workspace and /tmp are writable).
- No network by default, 1 CPU, 1 GB of memory, 256 processes, and a timeout
  on every command.

Unlike OpenHands, each action runs in a fresh process: there is no persistent
bash session or Jupyter kernel. Only files carry state between steps.
"""

from __future__ import annotations

import io
import os
import posixpath
import shutil
import subprocess
import tarfile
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
SANDBOX_UID = "1000"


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
        workspace: Path | None = None,
        image: str = "python:3.12-slim",
        timeout: int = 30,
        network: bool = False,
        memory: str = "1g",
        cpus: str = "1",
        workspace_size: str = "64m",
    ) -> None:
        """`workspace`, if given, is a host folder copied into /workspace at start."""
        self.workspace = Path(workspace).resolve() if workspace else None
        self.image = image
        self.timeout = timeout
        self.network = network
        self.memory = memory
        self.cpus = cpus
        self.workspace_size = workspace_size
        self.name = f"codeact-{uuid.uuid4().hex[:10]}"
        self._started = False

    # ------------------------------------------------------------ lifecycle

    def docker_run_args(self) -> list[str]:
        uid = SANDBOX_UID
        args = [
            "docker", "run", "-d", "--rm",
            "--name", self.name,
            "--label", LABEL,
            "--user", f"{uid}:{uid}",
            "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges",
            "--read-only",
            "--tmpfs", f"/workspace:rw,nosuid,nodev,size={self.workspace_size},uid={uid},gid={uid},mode=0755",
            "--tmpfs", "/tmp:rw,nosuid,nodev,size=64m,mode=1777",
            "--memory", self.memory,
            "--memory-swap", self.memory,
            "--cpus", self.cpus,
            "--pids-limit", "256",
            "-v", f"{SANDBOX_DIR}:/opt/codeact:ro",
            "-e", "PYTHONPATH=/opt/codeact",
            "-e", "PYTHONDONTWRITEBYTECODE=1",
            "-e", "HOME=/tmp",
            "-w", "/workspace",
        ]
        if not self.network:
            args += ["--network", "none"]
        return args + [self.image, "sleep", "infinity"]

    def start(self) -> "DockerRuntime":
        r = subprocess.run(self.docker_run_args(), capture_output=True, text=True)
        if r.returncode != 0:
            raise SandboxError(f"Could not start sandbox: {r.stderr.strip()}")
        self._started = True
        if self.workspace and self.workspace.is_dir():
            self.upload_dir(self.workspace)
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

    def _exec_raw(self, argv: list[str], stdin: bytes | None, timeout: int) -> tuple[int, bytes, bytes]:
        cmd = ["docker", "exec", *(["-i"] if stdin is not None else []), self.name]
        cmd += ["timeout", "-k", "2", str(timeout), *argv]
        try:
            r = subprocess.run(cmd, input=stdin, capture_output=True, timeout=timeout + 10)
        except subprocess.TimeoutExpired:
            return 124, b"", f"[Command timed out after {timeout}s]".encode()
        return r.returncode, r.stdout, r.stderr

    def exec(self, argv: list[str], stdin: str | bytes | None = None, timeout: int | None = None) -> tuple[int, str]:
        """Run argv in the container; return (exit_code, combined output)."""
        t = timeout or self.timeout
        if isinstance(stdin, str):
            stdin = stdin.encode()
        code, out, err = self._exec_raw(argv, stdin, t)
        text = (out + err)[:MAX_OUTPUT_BYTES].decode(errors="replace")
        if code == 124 and "timed out" not in text:
            text += f"\n[Command timed out after {t}s]"
        return code, text

    def run(self, action: Action) -> Observation:
        if isinstance(action, CmdRunAction):
            code, out = self.exec(["bash", "-c", action.command])
            return CmdOutputObservation(content=out, command=action.command, exit_code=code)
        if isinstance(action, IPythonRunAction):
            path = f"/tmp/cell_{uuid.uuid4().hex[:8]}.py"
            code, out = self.exec(["sh", "-c", 'cat > "$1"', "sh", path], stdin=action.code)
            if code != 0:
                return ErrorObservation(content=f"Could not write the code cell: {out}")
            code, out = self.exec(["python", "-u", "/opt/codeact/run_cell.py", path])
            return IPythonOutputObservation(content=out, exit_code=code)
        return ErrorObservation(content=f"The runtime cannot run {type(action).__name__}.")

    # ------------------------------------------------------------ files

    @staticmethod
    def _container_path(rel_path: str) -> str:
        p = posixpath.normpath(posixpath.join("/workspace", rel_path))
        if not p.startswith("/workspace/"):
            raise ValueError(f"path escapes the workspace: {rel_path!r}")
        return p

    def write_file(self, rel_path: str, content: str) -> None:
        """Write a file into /workspace. Replaces (never follows) an existing symlink."""
        p = self._container_path(rel_path)
        code, out = self.exec(
            ["sh", "-c", 'mkdir -p "$(dirname "$1")" && rm -f "$1" && cat > "$1"', "sh", p],
            stdin=content,
        )
        if code != 0:
            raise SandboxError(f"Could not write {rel_path}: {out}")

    def read_file(self, rel_path: str, max_bytes: int = 1_000_000) -> str | None:
        """Read a file from /workspace, or None if it is missing or not a regular file.

        The read happens inside the container, so a symlink can only resolve to
        files in the container, never to files on the host.
        """
        p = self._container_path(rel_path)
        code, out, _ = self._exec_raw(
            ["sh", "-c", '[ -f "$1" ] && [ ! -L "$1" ] && head -c "$2" "$1"', "sh", p, str(max_bytes)],
            None, 10,
        )
        return out.decode(errors="replace") if code == 0 else None

    def upload_dir(self, host_dir: Path) -> None:
        """Copy the regular files and folders under host_dir into /workspace."""
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tar:
            for root, dirs, files in os.walk(host_dir):
                dirs[:] = [d for d in dirs if not os.path.islink(os.path.join(root, d))]
                for name in dirs + files:
                    full = os.path.join(root, name)
                    if os.path.islink(full) or not (os.path.isfile(full) or os.path.isdir(full)):
                        continue
                    tar.add(full, arcname=os.path.relpath(full, host_dir), recursive=False)
        code, out = self.exec(["tar", "-x", "--no-same-owner", "-C", "/workspace"], stdin=buf.getvalue())
        if code != 0:
            raise SandboxError(f"Could not copy the workspace in: {out}")

    def read_tree(self, max_file_bytes: int = 200_000) -> dict[str, str]:
        """Snapshot the regular files in /workspace as {relative path: text}."""
        code, out, _ = self._exec_raw(["tar", "-c", "-C", "/workspace", "."], None, 30)
        if code != 0:
            return {}
        tree = {}
        with tarfile.open(fileobj=io.BytesIO(out), mode="r:") as tar:
            for m in tar:
                if m.isfile() and m.size <= max_file_bytes:
                    tree[posixpath.normpath(m.name)] = tar.extractfile(m).read().decode(errors="replace")
        return tree

    def download(self, dest: Path, max_bytes: int = 64 * 1024 * 1024) -> list[str]:
        """Copy /workspace out to dest on the host. Returns the files written.

        The archive comes from an untrusted container, so only regular files and
        folders with plain relative names are extracted. Symlinks, hard links,
        devices, absolute paths and `..` are skipped, and nothing is written
        through an existing symlink on the host.
        """
        code, out, err = self._exec_raw(["tar", "-c", "-C", "/workspace", "."], None, 30)
        if code != 0:
            raise SandboxError(f"Could not copy the workspace out: {err.decode(errors='replace')}")
        dest = Path(dest).resolve()
        dest.mkdir(parents=True, exist_ok=True)
        written, total = [], 0
        with tarfile.open(fileobj=io.BytesIO(out), mode="r:") as tar:
            for m in tar:
                name = posixpath.normpath(m.name)
                if name in (".", "") or name.startswith(("/", "..")) or "/../" in f"/{name}/":
                    continue
                target = dest / name
                if _through_symlink(dest, target):
                    continue
                if m.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                elif m.isfile():
                    total += m.size
                    if total > max_bytes:
                        raise SandboxError("Workspace is too large to copy out")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    data = tar.extractfile(m).read()
                    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0), 0o644)
                    with os.fdopen(fd, "wb") as f:
                        f.write(data)
                    written.append(name)
        return written


def _through_symlink(root: Path, target: Path) -> bool:
    """True if target, or any folder between root and target, is a symlink."""
    p = target
    while p != root and root in p.parents:
        if p.is_symlink():
            return True
        p = p.parent
    return False


def cleanup_containers() -> int:
    """Remove any sandboxes left behind by a crashed run."""
    r = subprocess.run(
        ["docker", "ps", "-aq", "--filter", f"label={LABEL}"], capture_output=True, text=True
    )
    ids = r.stdout.split()
    if ids:
        subprocess.run(["docker", "rm", "-f", *ids], capture_output=True)
    return len(ids)
