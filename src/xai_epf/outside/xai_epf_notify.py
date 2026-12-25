"""The program `XAI_EPF_NOTIFY` names, called as a command of `xai-epf start` ends."""

from xai_epf.door import Door

# The environment variable that names a program, with its arguments, which
# `xai-epf start` runs with the name of each subject that ends but the last, the one
# that ends the command. Without it nothing is run.
_NOTIFY = "XAI_EPF_NOTIFY"


def called(door: Door, name: str) -> None:
    """Run the program the environment names, if any, with `name` after its words.

    Nothing of the program reaches the terminal, and nothing is said of one that ends in
    failure. `OSError` is raised where it cannot be run.
    """
    import os

    from xai_epf.outside import sh

    line = os.environ.get(_NOTIFY)
    if line is not None:
        door.start([*sh.words(line), name], detached=True).wait()
