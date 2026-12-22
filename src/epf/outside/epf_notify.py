"""The program `EPF_NOTIFY` names, called as each command of `epf start` ends."""

# The environment variable that names a program, with its arguments, which `epf start`
# runs with the name of each subject that ends but the last, the one that ends the
# command. Without it nothing is run.
_NOTIFY = "EPF_NOTIFY"


def called(name):
    """Run the program the environment names, if any, with `name` after its words.

    Nothing of the program reaches the terminal. `OSError` is raised where it cannot be
    run.
    """
    import os

    from epf.outside import sh, subprocess

    line = os.environ.get(_NOTIFY)
    if line is not None:
        subprocess.run([*sh.words(line), name])
