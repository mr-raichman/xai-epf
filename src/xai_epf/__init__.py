"""How the Spanish day-ahead price is predicted and explained, from data to figures."""


class Refusal(ValueError):
    """The refusal of a command that cannot continue, or that ends with failed tasks.

    The reason goes in the message, and it is caused by the data, the parameters, what
    was typed, the machine running out of memory or of disk, or the failures, which have
    already been shown. The command line writes it as `error: <message>`; any other
    exception is an error of the code, that of a failed task among them, and it shows
    its traceback.
    """


class Declined(Exception):
    """The stop of a command because whoever runs it answered no.

    The command line writes it as `Stopped`, like a Ctrl+C, but ends there as a
    refusal.
    """
