"""Everything typed by hand: one command, `epf`, declared once and read from the declaration."""

import signal
import sys

from epf import Declined, Refusal
from epf.grammar import Action, Command, Subject

# The environment variable that names a program, with its arguments, which `epf start`
# runs with the name of each subject that ends but the last, the one that ends the
# command. Without it nothing is run.
_NOTIFY = "EPF_NOTIFY"


def _timed(step, *handed):
    """Run the step with the elapsed time on the terminal, and say it finished."""
    from epf import terminal

    with terminal.Clock():
        step(*handed)
    print("Finalitzat", file=sys.stderr)


def _do_download():
    from epf.dataset.build import download

    download()


def _do_dataset():
    from epf.dataset.build import main

    main()


# `import epf.run.run` rather than `from epf.run import run`: the subject's function is
# `_run`, and `epf.run.run` is the module that holds a pass.
def _do_run(arguments):
    import epf.run.run

    epf.run.run.main(arguments)


def _do_figures(arguments):
    import epf.run.figures

    epf.run.figures.main(arguments)


def _do_start(arguments):
    steps = (
        ("download", _do_download),
        ("dataset", _do_dataset),
        ("run", lambda: _do_run(arguments)),
    )
    for position, (name, step) in enumerate(steps):
        step()
        if position < len(steps) - 1:
            _notify(name)


def _notify(name):
    """Run the program `_NOTIFY` names with the subject's name, if the environment has one.

    Nothing of the program reaches the terminal, where it would break the clock. One that
    cannot be run is told.
    """
    import os
    import shlex
    import subprocess

    if _NOTIFY in os.environ:
        try:
            subprocess.run(
                [*shlex.split(os.environ[_NOTIFY]), name],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        except OSError as error:
            print(
                f"error: no s'ha pogut avisar del final de {name}: {error}",
                file=sys.stderr,
            )


def _download(typed):
    _timed(_do_download)


def _dataset(typed):
    _timed(_do_dataset)


def _run(typed):
    arguments = _read(typed, _set, _smoke, _family, _replace, _continue)
    _timed(_do_run, arguments)


def _figures(typed):
    arguments = _read(typed, _set, _smoke)
    _timed(_do_figures, arguments)


def _start(typed):
    arguments = _read(typed, _set, _smoke, _replace, _continue)
    _timed(_do_start, arguments)


def _read(typed, *actions):
    """Return what the flags typed ask of a subject, each by the field it is read from.

    `set_name` is the information set's name, `smoke` the name of the trial variant or
    false for a measurement, `family` the names of the families chosen or none for every
    one, and `answer` `replace`, `continue` or none. A flag the subject does not declare
    is never typed, and its field keeps its default.
    """
    import types

    arguments = types.SimpleNamespace(
        set_name=None, smoke=False, family=None, answer=None
    )
    for action in actions:
        typed.run(action, arguments)
    if arguments.set_name is None:
        raise Refusal("--set takes the name of an information set, and none was typed")
    return arguments


def _set(arguments, values):
    arguments.set_name = values[0]


def _smoke(arguments, values=()):
    """Choose the trial variant: `--smoke` the base one, `--smoke 1` the numbered one.

    `epf figures` declares the flag with no value, as its trial pass is one for every
    variant.
    """
    from epf import parameters

    arguments.smoke = parameters.variant(*values)


def _family(arguments, values):
    arguments.family = list(values)


def _replace(arguments):
    arguments.answer = "replace"


def _continue(arguments):
    if arguments.answer is not None:
        raise Refusal("--replace and --continue are typed together")
    arguments.answer = "continue"


_COMMAND = Command(
    "epf",
    (
        Subject("download", _download, "baixa les dades d'ESIOS"),
        Subject(
            "dataset",
            _dataset,
            "crea el dataset a partir dels fitxers baixats, el comprova i fa l'estudi "
            "d'outliers",
        ),
        Subject(
            "run",
            _run,
            "cerca els hiperparàmetres, entrena els models i descriu el preu amb el "
            "protocol de Trebbien et al. (2023)",
            (
                Action(
                    "--set",
                    "l'information set d'aquest nom a information.py",
                    value="name",
                    bare=False,
                ),
                Action(
                    "--smoke",
                    "els valors de SMOKE de parameters.py, o de SMOKE_N amb un número, "
                    "en lloc dels de la mesura",
                    value="variant",
                    optional=True,
                    bare=False,
                ),
                Action(
                    "--family",
                    "només aquestes famílies o models",
                    value="name",
                    many=True,
                    bare=False,
                ),
                Action("--replace", "substitueix el que hi ha en disc", bare=False),
                Action(
                    "--continue",
                    "continua la passada en disc si es pot i, si no, s'atura",
                    bare=False,
                ),
            ),
        ),
        Subject(
            "figures",
            _figures,
            "torna a dibuixar les figures i a escriure els números de la passada en "
            "disc",
            (
                Action(
                    "--set",
                    "l'information set d'aquest nom a information.py",
                    value="name",
                    bare=False,
                ),
                Action(
                    "--smoke",
                    "la passada d'assaig, a assaig_output/, en lloc de la de mesura",
                    bare=False,
                ),
            ),
        ),
        Subject(
            "start",
            _start,
            'fa "download", "dataset" i "run", en ordre',
            (
                Action(
                    "--set",
                    "l'information set d'aquest nom a information.py",
                    value="name",
                    bare=False,
                ),
                Action(
                    "--smoke",
                    "els valors de SMOKE de parameters.py, o de SMOKE_N amb un número, "
                    "en lloc dels de la mesura",
                    value="variant",
                    optional=True,
                    bare=False,
                ),
                Action("--replace", "substitueix el que hi ha en disc", bare=False),
                Action(
                    "--continue",
                    "continua la passada en disc si es pot i, si no, s'atura",
                    bare=False,
                ),
            ),
        ),
    ),
)


def _stopped(signum, frame):
    """Stop the command at the first Ctrl+C; the next ones no longer cut its shutdown."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    raise KeyboardInterrupt


def main():
    """Run the words typed and return 0, 1 if refused or 130 if stopped with Ctrl+C.

    A subject writes the elapsed time while it runs and at its end, then `Finalitzat`;
    a refusal or a stop is told instead.
    """
    from epf.grammar import run

    signal.signal(signal.SIGINT, _stopped)
    try:
        # A value typed empty, or of spaces alone, is no value.
        run(_COMMAND, [word for word in sys.argv[1:] if word.strip()])
    except Refusal as refusal:
        print(f"error: {refusal}", file=sys.stderr)
        return 1
    except Declined:
        print("Aturat", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Aturat", file=sys.stderr)
        return 130
    return 0
