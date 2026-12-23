"""Where a file is written before it carries its name, none left half-written."""


def partial(path):
    """Torna on s'escriu un fitxer abans de portar el seu nom, `<nom>.part`."""
    return path.with_name(path.name + ".part")
