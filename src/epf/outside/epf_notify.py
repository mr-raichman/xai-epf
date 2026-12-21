"""The program `EPF_NOTIFY` names, called as each command of `epf start` ends."""

from epf.outside import os, sh, subprocess

# The environment variable that names a program, with its arguments, which `epf start`
# runs with the name of each subject that ends but the last, the one that ends the
# command. Without it nothing is run.
_NOTIFY = "EPF_NOTIFY"


def called(name):
    """Run the program the environment names, if any, with `name` after its words.

    Nothing of the program reaches the terminal. `OSError` is raised where it cannot be
    run.
    """
    line = os.variable(_NOTIFY)
    if line is not None:
        subprocess.run([*sh.words(line), name])
