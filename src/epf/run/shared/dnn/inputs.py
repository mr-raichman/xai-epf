"""The network's inputs: the matrix with the day of the week in one column."""


def inputs(X):
    """Torna les entrades de la xarxa, `X` amb `DAY_OF_WEEK` per les set dummies."""
    from epf.shared.calendar.calendar_columns import DAY_OF_WEEK, DAY_OF_WEEK_COLUMNS

    found = X.drop(columns=DAY_OF_WEEK_COLUMNS).astype(float)
    # El dia de la setmana del dia que es prediu, de dilluns 0 a diumenge 6, en una sola
    # columna com al codi de l'article, que per error hi posa una funció del número de
    # fila.
    found.insert(
        0, DAY_OF_WEEK, X[DAY_OF_WEEK_COLUMNS].to_numpy().argmax(axis=1).astype(float)
    )
    return found
