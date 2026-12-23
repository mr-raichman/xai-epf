"""Where each thing stands under the repository's root, the commands' output too."""

import pathlib

# La carpeta del paquet, que conté la d'aquest mòdul, i l'arrel del repositori, de la qual
# surt cada camí: la carpeta que conté `src/`, on hi ha el paquet, perquè uv l'instal·la
# editable; instal·lat d'una altra manera, seria `site-packages`.
PACKAGE = pathlib.Path(__file__).resolve().parent.parent
_ROOT = PACKAGE.parent.parent
KEYS = _ROOT / "api-keys"

# La versió exacta de cada biblioteca, que `uv run` instal·la abans de cada comanda.
LOCK = _ROOT / "uv.lock"

# Tot el que escriuen les comandes, i a part, la passada i les cerques d'un assaig.
_OUTPUT = _ROOT / "output"
_SMOKE_OUTPUT = _ROOT / "assaig_output"

# Els fitxers tal com els serveix ESIOS, on només escriu la baixada: una carpeta per
# indicador, `output/downloads/<sèrie>_<número>/<any>.json`.
DOWNLOADS = _OUTPUT / "downloads"

# El dataset, el registre dels fitxers baixats d'on es va fer, i les figures que el
# descriuen, una carpeta per sèrie.
DATA = _OUTPUT / "data"
DATASET = DATA / "dataset.csv"
DATASET_RECORD = DATA / "dataset.json"
DATA_FIGURES = DATA / "figures"


def runs(smoke, set_name):
    """Torna la carpeta de les passades d'assaig o de mesura d'un information set."""
    return (_SMOKE_OUTPUT if smoke else _OUTPUT) / "runs" / set_name.lower()


def searches(smoke, set_name):
    """Torna la carpeta de les cerques d'assaig o de mesura d'un information set.

    Hi ha una carpeta per família.
    """
    return (_SMOKE_OUTPUT if smoke else _OUTPUT) / "searches" / set_name.lower()


def relative(path):
    """Torna un camí relatiu a l'arrel i amb `/`, com el mostra la consola."""
    return pathlib.Path(path).relative_to(_ROOT, walk_up=True).as_posix()
