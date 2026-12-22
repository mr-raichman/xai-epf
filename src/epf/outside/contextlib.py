"""How a resource is closed on leaving a block: another way could close it with the same project."""


def closing(resource):
    """Return what closes `resource`, through its `close`, on leaving a `with` that holds it.

    Entering it gives `resource`.
    """
    return _Closing(resource)


class _Closing:
    """A resource that is closed on leaving the `with` that holds it."""

    def __init__(self, resource):
        """Keep the `resource` to close."""
        import contextlib

        self._closing = contextlib.closing(resource)

    def __enter__(self):
        """Give the resource."""
        return self._closing.__enter__()

    def __exit__(self, *failure):
        """Close the resource."""
        return self._closing.__exit__(*failure)
