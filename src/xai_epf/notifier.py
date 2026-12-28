"""The program the environment names, told each command that ends before another begins.

Whoever launches a chain of commands names it, to know how far the chain has got.
"""

from xai_epf.door import Door

# The environment variable that names the program, with its arguments. Without it
# nothing is run.
_NOTIFY = "XAI_EPF_NOTIFY"


def call(door: Door, name: str) -> None:
    """Run the program, if any, with `name` after its words.

    Nothing of the program reaches the terminal, and nothing is said of one that ends in
    failure. `OSError` is raised where it cannot be run.
    """
    import os
    import shlex

    line = os.environ.get(_NOTIFY)
    if line is not None:
        door.start([*shlex.split(line), name], detached=True).wait()
