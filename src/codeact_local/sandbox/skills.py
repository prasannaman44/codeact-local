"""Agent skills: helper functions preloaded into every <python> action.

This file is mounted read-only into the sandbox and only uses the standard
library. Following the paper's rule, a skill exists only for something a
model does badly by hand: here, viewing and editing files by line number,
and searching.
"""

from __future__ import annotations

import fnmatch
import os

__all__ = ["open_file", "create_file", "edit_lines", "replace_text", "search_dir", "search_file", "find_file"]

_SKIP_DIRS = {".git", "__pycache__", ".venv", "node_modules"}


def _numbered(lines: list[str], start: int) -> str:
    width = len(str(start + len(lines)))
    return "\n".join(f"{i:>{width}}| {line}" for i, line in enumerate(lines, start))


def open_file(path: str, line: int = 1, window: int = 100) -> None:
    """Print `window` lines of `path`, with line numbers, starting near `line`."""
    with open(path) as f:
        lines = f.read().splitlines()
    total = len(lines)
    start = max(1, min(line, max(1, total - window + 1)))
    end = min(total, start + window - 1)
    print(f"[File: {path} ({total} lines total), showing {start}-{end}]")
    print(_numbered(lines[start - 1 : end], start))
    if end < total:
        print(f"[{total - end} more lines below]")


def create_file(path: str, content: str = "") -> None:
    """Create (or overwrite) `path` with `content`."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        f.write(content if content.endswith("\n") or not content else content + "\n")
    print(f"[Created {path}]")


def edit_lines(path: str, start: int, end: int, new_content: str) -> None:
    """Replace lines `start`..`end` (1-based, inclusive) of `path` with `new_content`.

    To insert without deleting, use end = start - 1.
    """
    with open(path) as f:
        lines = f.read().splitlines()
    if not (1 <= start <= len(lines) + 1) or end < start - 1 or end > len(lines):
        print(f"[Error: line range {start}-{end} is invalid; the file has {len(lines)} lines]")
        return
    new_lines = new_content.splitlines()
    lines[start - 1 : end] = new_lines
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    lo = max(1, start - 3)
    hi = min(len(lines), start + len(new_lines) + 2)
    print(f"[Edited {path}: lines {start}-{end} replaced with {len(new_lines)} lines]")
    print(_numbered(lines[lo - 1 : hi], lo))


def replace_text(path: str, old: str, new: str) -> None:
    """Replace the exact text `old` in `path` with `new`. `old` must occur exactly once."""
    with open(path) as f:
        text = f.read()
    count = text.count(old)
    if count == 0:
        print(f"[Error: the text to replace was not found in {path}. Use open_file to copy it exactly, "
              "including indentation.]")
        return
    if count > 1:
        print(f"[Error: the text to replace occurs {count} times in {path}. Include more "
              "surrounding lines so it is unique.]")
        return
    pos = text.index(old)
    text = text[:pos] + new + text[pos + len(old):]
    with open(path, "w") as f:
        f.write(text)
    first = text[:pos].count("\n") + 1
    lines = text.splitlines()
    lo, hi = max(1, first - 3), min(len(lines), first + new.count("\n") + 3)
    print(f"[Edited {path}]")
    print(_numbered(lines[lo - 1 : hi], lo))


def _walk(directory: str):
    for root, dirs, files in os.walk(directory):
        dirs[:] = [d for d in dirs if d not in _SKIP_DIRS]
        for name in files:
            yield os.path.join(root, name)


def search_file(term: str, path: str) -> None:
    """Print every line of `path` that contains `term`."""
    with open(path, errors="replace") as f:
        hits = [(i, line) for i, line in enumerate(f.read().splitlines(), 1) if term in line]
    if not hits:
        print(f'[No matches for "{term}" in {path}]')
        return
    print(f'[{len(hits)} matches for "{term}" in {path}]')
    for i, line in hits[:50]:
        print(f"{i}| {line}")


def search_dir(term: str, directory: str = ".") -> None:
    """Print how many times `term` occurs in each file under `directory`."""
    counts = {}
    for path in _walk(directory):
        try:
            with open(path, errors="replace") as f:
                n = f.read().count(term)
        except OSError:
            continue
        if n:
            counts[path] = n
    if not counts:
        print(f'[No matches for "{term}" in {directory}]')
        return
    for path, n in sorted(counts.items())[:50]:
        print(f"{path}: {n}")


def find_file(name: str, directory: str = ".") -> None:
    """Print files under `directory` whose name matches `name` (wildcards allowed)."""
    hits = [p for p in _walk(directory) if fnmatch.fnmatch(os.path.basename(p), name)]
    print("\n".join(hits) if hits else f'[No file named "{name}" in {directory}]')
