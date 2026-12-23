"""The file where the processes of a pass write their output, and the parent of them."""


def add(log, text):
    """Add `text`, which carries its own line ends, to the end of the file `log`."""
    with open(log, "a", encoding="utf-8") as handle:
        handle.write(text)
