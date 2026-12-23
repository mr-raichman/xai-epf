"""Everything typed by hand: one command, `epf`, declared once and read from the declaration."""

from typing import NamedTuple

from epf import Refusal
from epf.grammar import Action, Command, Option, Subject
from epf.outside.sys import tell


def _timed(step, *handed):
    """Run the step with the elapsed time on the terminal, and say it finished."""
    from epf import terminal

    with terminal.Clock():
        step(*handed)
    tell("Finalitzat")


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
    """Dibuixa de nou les figures de la passada del seu tipus, la comanda `epf figures`.

    De mesura, o d'assaig amb `--smoke`, de l'information set `--set`, i de les
    seves famílies completes. Refusa un information set que no existeix i que no hi
    hagi cap passada.
    """
    from epf import pass_names, paths, resolved_set
    from epf.run.figures import draw

    set_name = resolved_set.resolved(arguments.set_name).name
    found = pass_names.named_runs(arguments.smoke, set_name)
    if not found:
        kind = "d'assaig" if arguments.smoke else "de mesura"
        runs = paths.relative(paths.runs(arguments.smoke, set_name))
        raise Refusal(f"no hi ha cap passada {kind} a {runs}/")
    where = found[-1]
    tell(f"Passada {where.name}\n")
    draw(where)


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
    """Run the program the environment names with the subject's name, if it names one.

    One that cannot be run is told.
    """
    from epf.outside import epf_notify

    try:
        epf_notify.called(name)
    except OSError as error:
        tell(f"error: no s'ha pogut avisar del final de {name}: {error}")


def _download(typed):
    _timed(_do_download)


def _dataset(typed):
    _timed(_do_dataset)


def _run(typed):
    typed.run(_train, typed)


def _train(typed):
    _timed(_do_run, _read(typed, _train))


def _figures(typed):
    typed.run(_draw, typed)


def _draw(typed):
    _timed(_do_figures, _read(typed, _draw))


def _start(typed):
    typed.run(_chain, typed)


def _chain(typed):
    _timed(_do_start, _read(typed, _chain))


class _Arguments(NamedTuple):
    """What the options typed ask of a subject: a field each, as `_read` says."""

    set_name: str
    smoke: str | bool
    family: list[str] | None
    answer: str | None


def _read(typed, action):
    """Return what the options typed after the subject ask of it, each by its field.

    `set_name` is the information set's name, `smoke` the name of the trial variant or
    false for a measurement, `family` the names of the families chosen or none for every
    one, and `answer` `replace`, `continue` or none. An option the subject does not
    declare is never typed, and its field keeps its default. `epf figures` declares
    `--smoke` with no value, as its trial pass is one for every variant.
    """
    from epf import parameters

    smoke = parameters.variant(*typed.option(action, "--smoke"))
    replace = typed.given(action, "--replace")
    if replace and typed.given(action, "--continue"):
        raise Refusal("--replace and --continue are typed together")
    set_name = typed.option(action, "--set")
    if not set_name:
        raise Refusal("--set takes the name of an information set, and none was typed")
    return _Arguments(
        set_name=set_name[0],
        smoke=smoke if typed.given(action, "--smoke") else False,
        family=list(typed.option(action, "--family")) or None,
        answer="replace"
        if replace
        else "continue"
        if typed.given(action, "--continue")
        else None,
    )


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
                    "train",
                    options=(
                        Option(
                            "--set",
                            "l'information set d'aquest nom a information.py",
                            value="name",
                        ),
                        Option(
                            "--smoke",
                            "els valors de SMOKE de parameters.py, o de SMOKE_N amb un "
                            "número, en lloc dels de la mesura",
                            value="variant",
                            optional=True,
                        ),
                        Option(
                            "--family",
                            "només aquestes famílies o models",
                            value="name",
                            many=True,
                        ),
                        Option("--replace", "substitueix el que hi ha en disc"),
                        Option(
                            "--continue",
                            "continua la passada en disc si es pot i, si no, s'atura",
                        ),
                    ),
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
                    "draw",
                    options=(
                        Option(
                            "--set",
                            "l'information set d'aquest nom a information.py",
                            value="name",
                        ),
                        Option(
                            "--smoke",
                            "la passada d'assaig, a assaig_output/, en lloc de la de "
                            "mesura",
                        ),
                    ),
                ),
            ),
        ),
        Subject(
            "start",
            _start,
            'fa "download", "dataset" i "run", en ordre',
            (
                Action(
                    "chain",
                    options=(
                        Option(
                            "--set",
                            "l'information set d'aquest nom a information.py",
                            value="name",
                        ),
                        Option(
                            "--smoke",
                            "els valors de SMOKE de parameters.py, o de SMOKE_N amb un "
                            "número, en lloc dels de la mesura",
                            value="variant",
                            optional=True,
                        ),
                        Option("--replace", "substitueix el que hi ha en disc"),
                        Option(
                            "--continue",
                            "continua la passada en disc si es pot i, si no, s'atura",
                        ),
                    ),
                ),
            ),
        ),
    ),
)


def main():
    """Run the words typed and return the exit status.

    It is 0 where they ran, 2 where refused, 1 where the person answered no and 130
    where stopped with Ctrl+C. A subject writes the elapsed time while it runs and at
    its end, then `Finalitzat`; a refusal or a stop is told instead.
    """
    import sys

    from epf import Declined
    from epf.grammar import run
    from epf.outside import signal

    signal.stop_at_interrupt()
    try:
        run(_COMMAND, sys.argv[1:])
    except Refusal as refusal:
        tell(f"error: {refusal}")
        return 2
    except Declined:
        tell("Aturat")
        return 1
    except KeyboardInterrupt:
        tell("Aturat")
        return 130
    return 0
