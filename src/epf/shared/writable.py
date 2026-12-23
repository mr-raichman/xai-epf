"""What a record is written as: plain values, which JSON holds."""


def plain(value):
    """Return a value as it can be written to JSON, without losing what it was.

    It converts the dates, the tuples and the keys, and lets anything else make the
    writing fail, instead of writing it as text without saying so.
    """
    import datetime

    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(item) for item in value]
    if isinstance(value, datetime.date):
        return str(value)
    return value
