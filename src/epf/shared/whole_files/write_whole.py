"""A text written to a file whole: a writing that stops leaves the file as it was."""


def write_whole(path, text):
    """Escriu un text en UTF-8 sense deixar mai el fitxer a mitges.

    Un procés que s'atura mentre escriu deixa el fitxer com era, i `<nom>.part` al
    costat.
    """
    from epf.shared.whole_files.partial_file import partial

    partial(path).write_text(text, encoding="utf-8")
    partial(path).replace(path)
