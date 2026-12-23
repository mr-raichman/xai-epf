"""The files whose rows a `day` column names: the dataset read, the matrices written."""

from epf.shared import paths

_DAY = "day"

# Cada matriu que van llegir els models d'una passada, la diària i la per hora, a dalt
# de la passada.
_MATRIX = "matrix_{name}.csv"


def _refuse_stale():
    """Refusa un dataset que no hi és o que no és el dels fitxers d'ara.

    Els fitxers que va llegir han de ser com eren, i `dataset.csv` com es va escriure.
    Una baixada torna a escriure el fitxer de cada any que encara no és complet, de
    manera que una baixada que no s'ha seguit d'`epf dataset` també es refusa.
    """
    from epf import Refusal
    from epf.shared import file_digest
    from epf.outside import json

    again = 'recrear amb "uv run epf dataset"'
    if not (paths.DATASET.is_file() and paths.DATASET_RECORD.is_file()):
        raise Refusal(
            f"no hi ha cap dataset a {paths.relative(paths.DATA)}/; crear amb "
            f'"uv run epf dataset"'
        )
    record = json.read(paths.DATASET_RECORD)
    changed = [
        name
        for name, digest in record["files"].items()
        if not (paths.DOWNLOADS / name).is_file()
        or file_digest.digest(paths.DOWNLOADS / name) != digest
    ]
    if changed:
        first = paths.relative(paths.DOWNLOADS / changed[0])
        counted = (
            f"1 dels fitxers baixats que va llegir ha canviat o no hi és, {first}"
            if len(changed) == 1
            else f"{len(changed)} dels fitxers baixats que va llegir han canviat o no "
            f"hi són, el primer {first}"
        )
        raise Refusal(f"el dataset és desfasat: {counted}; {again}")
    if file_digest.digest(paths.DATASET) != record["dataset"]:
        raise Refusal(
            f"{paths.relative(paths.DATASET)} ha canviat des que es va fer; {again}"
        )


def series():
    """Llegeix cada sèrie del dataset, pel seu nom, en dies per hores.

    Cada una va del primer al darrer dia amb algun valor: un dia buit fora del tram
    d'una sèrie faria una fila amb el preu que s'ha de predir absent. Refusa un conjunt
    de dades que no hi és o que és desfasat.
    """
    import pandas as pd

    from epf.shared.calendar.calendar_columns import HOUR
    from epf.shared.calendar.hour_columns import HOUR_COLUMNS

    _refuse_stale()
    # `round_trip`, l'únic lector de pandas que torna exactament el que es va escriure:
    # el de per defecte canvia `0.1 + 0.2`.
    table = pd.read_csv(paths.DATASET, float_precision="round_trip", encoding="utf-8")
    wide = table.pivot(index=_DAY, columns=HOUR)
    days = pd.DatetimeIndex(pd.to_datetime(wide.index, format="%Y-%m-%d"), name=_DAY)
    found = {}
    for name in table.columns.drop([_DAY, HOUR]):
        frame = pd.DataFrame(wide[name].to_numpy(), index=days, columns=HOUR_COLUMNS)
        present = frame.index[frame.notna().any(axis="columns")]
        found[name] = frame.loc[present[0] : present[-1]]
    return found


def write(found, folder):
    """Desa a `folder` les dues matrius, `found`, amb el preu que se'n prediu.

    A la diària, el del dia, de `price_h00` a `price_h23`, i a la per hora, el de
    l'hora, `price`; i, amb una referència, la del dia de cada fila, `reference`, de la
    qual la família prediu la distància. Una que ja hi és no es torna a escriure: una
    passada que es continua és de les mateixes matrius que la va començar.
    """
    import numpy as np

    from epf.shared.whole_files import write_whole
    from epf.shared.calendar.hours_per_day import HOURS_PER_DAY
    from epf.shared.information_sets.information import PRICE

    X, rows = found.daily[0], found.hourly[0]
    daily = X.join(found.actual.add_prefix(f"{PRICE}_"))
    hourly = rows.assign(**{PRICE: found.actual.to_numpy().ravel()})
    if found.reference is not None:
        daily = daily.assign(reference=found.reference)
        hourly = hourly.assign(
            reference=np.repeat(found.reference.to_numpy(), HOURS_PER_DAY)
        )
    for name, frame in (("daily", daily), ("hourly", hourly)):
        path = folder / _MATRIX.format(name=name)
        if not path.exists():
            write_whole.write_whole(
                path, frame.to_csv(index_label=_DAY, lineterminator="\n")
            )
