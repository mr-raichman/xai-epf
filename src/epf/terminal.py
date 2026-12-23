"""El que s'escriu al terminal mentre es fa una comanda.

En un terminal, el temps transcorregut és l'última línia mentre la comanda es fa, i es
torna a escriure cada segon, de manera que es veu que no s'ha penjat.
"""

import time

from epf.outside import os, sys

# Puja el cursor n línies, i esborra del cursor al final de la pantalla.
UP = "\x1b[{}A"
ERASE_BELOW = "\x1b[J"


def live():
    """Diu si stderr és un terminal que actua sobre els codis del cursor."""
    from epf.outside import ctypes

    if not sys.stderr_is_terminal():
        return False
    if not os.on_windows():
        return True
    return ctypes.enabled_codes()


def asked(question):
    """Fa a stderr una pregunta de sí o no, i torna cert per `y` i fals per `n`.

    Llegeix la resposta d'stdin, en majúscula o en minúscula, i torna a fer la pregunta
    a qualsevol altra. Torna `None` si l'entrada s'acaba sense cap resposta.
    """
    while True:
        line = sys.asked(question)
        if not line:
            return None
        answer = line.strip().lower()
        if answer in ("y", "n"):
            return answer == "y"


def _elapsed(seconds):
    """Torna una durada com `h:mm:ss`."""
    hours, rest = divmod(int(seconds), 3600)
    return f"{hours}:{rest // 60:02d}:{rest % 60:02d}"


class Clock:
    """El temps transcorregut d'una comanda, l'última línia de stderr dins d'un `with`.

    Mentre dura, stderr és el rellotge, que treu el temps abans de cada escriptura
    i el torna a posar a sota quan una línia s'acaba. En sortir, per bé o per una
    excepció, deixa el temps final i una línia en blanc. Fora d'un terminal només
    escriu el final.
    """

    def __init__(self):
        from epf.outside import threading

        self.stderr = sys.make_stderr(self)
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
