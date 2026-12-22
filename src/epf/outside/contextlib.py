"""How a resource is closed on leaving a block: another way could close it with the same project."""

import contextlib


def closing(resource):
    """Return what closes `resource`, through its `close`, on leaving a `with` that holds it."""
    return contextlib.closing(resource)
