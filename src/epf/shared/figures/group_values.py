"""The value each group of columns takes at each row of a fitted model."""


def group_values(model, count):
    """Return the value of each group of a fitted model at each of `count` rows.

    A group of one column, the column; one of 24, that of the row's hour; the calendar,
    the day of the week, Monday 0; any other, NaN. The network saves the inputs per day,
    and each day stands there for its 24 rows.
    """
    import numpy as np

    from epf.shared.calendar.calendar_columns import DAY_OF_WEEK
    from epf.shared.groups.seriesless_groups import CALENDAR
    from epf.shared.calendar.hour_columns import HOUR_COLUMNS

    inputs = np.asarray(model["inputs"], dtype=np.float64)
    if len(inputs) < count:
        inputs = np.repeat(inputs, count // len(inputs), axis=0)
    hours = np.arange(count) % len(HOUR_COLUMNS)
    columns = [str(column) for column in model["columns"]]
    groups = np.array([str(group) for group in model["groups"]])
    found = {}
    for name in dict.fromkeys(groups):
        members = np.flatnonzero(groups == name)
        if len(members) == 1:
            found[name] = inputs[:, members[0]]
        elif len(members) == len(HOUR_COLUMNS):
            found[name] = inputs[:, members][np.arange(count), hours]
        elif name == CALENDAR:
            days = [j for j in members if columns[j].startswith(DAY_OF_WEEK)]
            found[name] = (
                inputs[:, days[0]]
                if len(days) == 1
                else inputs[:, days].argmax(axis=1).astype(float)
            )
        else:
            found[name] = np.full(count, np.nan)
    return found
