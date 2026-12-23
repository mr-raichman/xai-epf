"""The name of a series's column at a lag: `price_lag1`, the series's own at lag 0."""


def column(name: str, lag: int) -> str:
    """Return the name of a series at a lag, `price_lag1`, or as it is at lag 0."""
    return f"{name}_lag{lag}" if lag else name
