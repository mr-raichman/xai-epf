"""The program that starts programs: another could start them with the same project."""


def run(command):
    """Run the program the words of `command` are, and wait for it to end.

    Nothing of what it writes reaches the terminal. `OSError` is raised where it cannot
    be run; where it ends in failure, nothing.
    """
    import subprocess

    subprocess.run(
        command,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
