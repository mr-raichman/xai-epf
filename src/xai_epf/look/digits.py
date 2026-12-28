"""How the thesis writes a number."""

_DECIMAL_SEPARATOR = ","
_THOUSANDS_SEPARATOR = "."


def catalan(text: str) -> str:
    """Write a number, given with a decimal point; return as it is what is none."""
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
