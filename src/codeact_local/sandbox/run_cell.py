"""Runs one <python> action inside the sandbox with the agent skills preloaded."""

import sys

from skills import *  # noqa: F401,F403

with open(sys.argv[1]) as f:
    source = f.read()

exec(compile(source, "<cell>", "exec"), {"__name__": "__main__", **globals()})
