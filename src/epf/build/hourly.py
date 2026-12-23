"""The values ESIOS serves of an indicator as days by hours, a clock change repaired."""

# Hora local que falta l'últim diumenge de març i es repeteix l'últim d'octubre.
_DST_HOUR = 2


def _repair_dst(hours):
    """Torna sempre 24 hores, corregint els dies de canvi d'hora amb mitjanes.

    El dia de 23 hores rep la mitjana de les dues veïnes a l'hora que falta, i el de 25
    fusiona les dues hores repetides en la seva mitjana. Falla amb un dia de qualsevol
    altre nombre d'hores.
    """
    from epf.shared.calendar.hours_per_day import HOURS_PER_DAY
    from epf.outside import statistics

    if len(hours) == HOURS_PER_DAY:
        return hours
    if len(hours) == HOURS_PER_DAY - 1:
        inserted = statistics.mean(hours[_DST_HOUR - 1 : _DST_HOUR + 1])
        return hours[:_DST_HOUR] + [inserted] + hours[_DST_HOUR:]
    if len(hours) == HOURS_PER_DAY + 1:
        merged = statistics.mean(hours[_DST_HOUR : _DST_HOUR + 2])
        return hours[:_DST_HOUR] + [merged] + hours[_DST_HOUR + 2 :]
    raise ValueError(f"un dia de {len(hours)} hores")


def _counted(instants, one, many):
    """Torna `3 valors fora de l'hora en punt, el primer a 2019-05-01 08:15 UTC`.

    `instants` són en UTC, i `one` i `many` el nom en singular i en plural.
    """
    first = f"{instants[0]:%Y-%m-%d %H:%M} UTC"
    if len(instants) == 1:
        return f"1 {one}, a {first}"
    return f"{len(instants)} {many}, el primer a {first}"


def hourly(values, anchor=None):
    """Torna uns valors d'ESIOS com a dies per hores.

    `anchor` són els instants que va publicar l'àncora de l'indicador: una hora absent
    que l'àncora va publicar hi val zero, també abans del primer dia publicat de
    l'indicador i passat l'últim. Sense cap valor, torna buit. Refusa un valor fora de
    l'hora en punt, que la graella deixaria fora sense dir-ho, com tres de cada quatre
    d'un indicador servit per quarts d'hora; i dos valors al mateix instant, que d'una
    sola geografia són una hora repetida i sumats la doblarien.
    """
    import pandas as pd

    from epf import Refusal
    from epf.shared.calendar.hour_columns import HOUR_COLUMNS
    from epf.outside import zoneinfo

    if not values:
        return pd.DataFrame(
            columns=HOUR_COLUMNS, index=pd.DatetimeIndex([], name="day")
        )
    # `datetime` i no `datetime_utc`, que etiqueta malament la primera 02:00 del canvi
    # d'hora d'octubre.
    instants = pd.to_datetime(
        [value["datetime"] for value in values], format="ISO8601", utc=True
    )
    off = instants[instants != instants.floor("h")]
    if len(off):
        raise Refusal(
            _counted(
                off, "valor fora de l'hora en punt", "valors fora de l'hora en punt"
            )
        )
    repeated = instants[instants.duplicated()]
    if len(repeated):
        raise Refusal(
            _counted(
                repeated, "instant amb més d'un valor", "instants amb més d'un valor"
            )
        )
    series = pd.Series([value["value"] for value in values], index=instants)

    published = set(zoneinfo.market_dates(series.index))
    first, last = min(published), max(published)
    if anchor:
        anchored = zoneinfo.market_dates(list(anchor))
        first, last = min(first, min(anchored)), max(last, max(anchored))

    grid = zoneinfo.market_hours(first, last)
    zero = grid.tz_convert("UTC").isin(list(anchor or ()))
    frame = pd.DataFrame(
        {
            "day": grid.tz_localize(None).normalize(),
            "value": series.reindex(grid.tz_convert("UTC")).to_numpy(),
            "zero": zero,
        }
    )
    frame.loc[frame["zero"], "value"] = frame.loc[frame["zero"], "value"].fillna(0.0)
    zero_days = set(frame.loc[frame["zero"], "day"].dt.date)
    frame = frame[frame["day"].dt.date.isin(published | zero_days)]

    rows = {
        day: _repair_dst(hours.tolist()) for day, hours in frame.groupby("day")["value"]
    }
    index = pd.DatetimeIndex(list(rows), name="day")
    return pd.DataFrame(list(rows.values()), index=index, columns=HOUR_COLUMNS)
