"""How the thesis writes a number."""

_DECIMAL_SEPARATOR = ","
_THOUSANDS_SEPARATOR = "."


def catalan(text: str) -> str:
    """Return a number written with a decimal point with the thesis's separators.

    It groups the integer digits in threes and writes the minus sign, that of the axes'
    digits, also in the mantissa and the exponent of a number in scientific notation. It
    returns as it is what is not a number.
    """
    mantissa, marker, exponent = text.partition("e")
    if marker and exponent.lstrip("+-").isdigit():
        return catalan(mantissa) + marker + catalan(exponent)
    negative = text[:1] in ("-", "\N{MINUS SIGN}")
    whole, point, decimals = text[negative:].partition(".")
    if not whole.isdigit() or (point and not decimals.isdigit()):
        return text
    groups = [whole[max(0, end - 3) : end] for end in range(len(whole), 0, -3)]
    return (
        ("\N{MINUS SIGN}" if negative else "")
        + _THOUSANDS_SEPARATOR.join(reversed(groups))
        + (_DECIMAL_SEPARATOR + decimals if point else "")
    )
