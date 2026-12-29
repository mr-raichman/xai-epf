"""The program the environment names, told each command that ends before another begins.

Whoever launches a chain of commands names it, to know how far the chain has got.
"""

from xai_epf.system import System

_NOTIFY = "XAI_EPF_NOTIFY"


def call(system: System, name: str) -> None:
    """Nothing the program writes reaches the terminal, nor that it ended in failure."""
    import os
    import shlex

    line = os.environ.get(_NOTIFY)
    if line is not None:
        system.start([*shlex.split(line), name], detached=True).wait()
