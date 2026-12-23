"""Where a file is written before it carries its name, none left half-written."""


def partial(path):
    """Return where a file is written before it bears its name, `<name>.part`."""
    return path.with_name(path.name + ".part")
