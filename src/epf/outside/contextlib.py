"""How a resource is closed on leaving a block: another way could close it with the same project."""


def closing(resource):
    """Return what closes `resource`, through its `close`, on leaving a `with` that holds it."""
    import contextlib

    return contextlib.closing(resource)
