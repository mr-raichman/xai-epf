"""Everything typed by hand: one command, `epf`, declared once and read from the declaration.

A subject runs under a clock: in a terminal the elapsed time is the last line while the
command runs, written again each second, so that it is seen not to hang.
"""

import time
from typing import NamedTuple

from epf import Refusal
from epf.grammar import Action, Command, Option, Subject
from epf.outside.sys import tell


def _timed(step, *handed):
    """Run the step with the elapsed time on the terminal, and say it finished."""
    with _Clock():
        step(*handed)
    tell("Finalitzat")


def _do_download():
    from epf.build import download

    download()


def _do_dataset():
    from epf.build import main

    main()


# `import epf.run` rather than `from epf import run`: the subject's function is `_run`,
# and `epf.run` is the unit that holds a pass.
def _do_run(arguments):
    import epf.run

    epf.run.main(arguments)


def _do_figures(arguments):
    """Dibuixa de nou les figures de la passada del seu tipus, la comanda `epf figures`.

    De mesura, o d'assaig amb `--smoke`, de l'information set `--set`, i de les
    seves famílies completes. Refusa un information set que no existeix i que no hi
    hagi cap passada.
    """
    from epf.shared import pass_names, paths
    from epf.shared.information_sets import resolved_set
    from epf.shared.figures import draw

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


def _elapsed(seconds):
    """Torna una durada com `h:mm:ss`."""
    hours, rest = divmod(int(seconds), 3600)
    return f"{hours}:{rest // 60:02d}:{rest % 60:02d}"


class _Clock:
    """El temps transcorregut d'una comanda, l'última línia de stderr dins d'un `with`.

    Mentre dura, stderr és el rellotge, que treu el temps abans de cada escriptura
    i el torna a posar a sota quan una línia s'acaba. En sortir, per bé o per una
    excepció, deixa el temps final i una línia en blanc. Fora d'un terminal només
    escriu el final.
    """

    def __init__(self):
        from epf.outside import threading
        from epf.outside.sys import make_stderr
        from epf.shared.terminal import live

        self.stderr = make_stderr(self)
        self.live = live()
        self.lock = threading.make_lock()
        self.ticker = threading.make_ticker(self.lock, self._beat)
        # Els dos últims caràcters escrits, al principi com després d'una línia buida.
        self.tail = "\n\n"
        # Les files que el temps té per sobre de la seva, o `None` si no hi és.
        self.shown = None

    def __enter__(self):
        self.started = time.monotonic()
        self.stderr.take()
        if self.live:
            with self.lock:
                self._show()
            self.ticker.start()
        return self

    def __exit__(self, *exception):
        self.ticker.stop()
        with self.lock:
            self._hide()
            self.stderr.give()
            self._raw(self._line() + "\n\n")

    def write(self, text):
        with self.lock:
            self._hide()
            self._raw(text)
            self.tail = (self.tail + text)[-2:]
            self._show()
        return len(text)

    def echoed(self, text):
        """Compta `text`, que el terminal ja ha escrit, com escrit a la sortida."""
        with self.lock:
            self.tail = (self.tail + text)[-2:]
            self._show()

    def _line(self):
        """Torna el temps, separat per una línia en blanc del que hi ha a sobre."""
        newlines = len(self.tail) - len(self.tail.rstrip("\n"))
        seconds = time.monotonic() - self.started
        return "\n" * (2 - newlines) + f"Temps transcorregut: {_elapsed(seconds)}"

    def _show(self):
        """Escriu el temps a sota, en un terminal i a l'inici d'una línia."""
        if self.live and not self.ticker.stopped() and self.tail.endswith("\n"):
            line = self._line()
            self._raw(line)
            self.shown = line.count("\n")

    def _hide(self):
        """Esborra el temps i torna el cursor on era abans d'escriure'l."""
        from epf.shared.terminal import ERASE_BELOW, UP

        if self.shown is not None:
            # Amb 0, el codi per pujar el cursor en puja una.
            up = UP.format(self.shown) if self.shown else ""
            self._raw("\r" + up + ERASE_BELOW)
            self.shown = None

    def _beat(self):
        if self.shown is not None:
            self._hide()
            self._show()

    def _raw(self, text):
        self.stderr.raw(text)
