"""A text written to a file whole: a writing that stops leaves the file as it was."""


def write_whole(path, text):
    """Write a text in UTF-8 without ever leaving the file half written.

    A process that stops while it writes leaves the file as it was, and `<name>.part`
    beside it.
    """
    from epf.shared.whole_files.partial_file import partial

    partial(path).write_text(text, encoding="utf-8")
    partial(path).replace(path)
