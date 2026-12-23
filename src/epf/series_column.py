"""The name of a series's column at a lag: `price_lag1`, the series's own at lag 0."""


def column(name, lag):
    """Torna el nom d'una sèrie a un retard, `price_lag1`, o tal qual al retard 0."""
    return f"{name}_lag{lag}" if lag else name
