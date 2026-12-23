"""How a resource is closed on leaving a block: through its own `close`."""


def closing(resource):
    """Return what closes `resource`, by its `close`, on leaving the `with` holding it.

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
