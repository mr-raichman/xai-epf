import re

import pytest

from xai_epf.shared import paths

REFERENCES = paths._ROOT / "references.bib"

# A citation by author and year: the first surname, the others after commas and an
# «and», or «et al.», and the year between parentheses or, inside a parenthesis, after
# a comma. A surname can carry an apostrophe after the initial, O'Sullivan, which
# without it would be read as another surname. Any other form is not seen.
SURNAME = r"[A-ZÀ-Ý](?:'[A-ZÀ-Ý])?[a-zà-ÿ]+"
AUTHORS = rf"({SURNAME})(?:, {SURNAME})*(?: and {SURNAME})?(?: et al\.)?"
CITATIONS = (
    re.compile(rf"\b{AUTHORS} \((\d{{4}}[a-z]?)\)"),
    re.compile(rf"\({AUTHORS}, (\d{{4}}[a-z]?)\)"),
)

# A line break inside a comment or a docstring, with the indentation and the `#` of the
# next line, so that a citation split between two lines is read whole.
LINE_BREAK = re.compile(r"\s*\n\s*(?:#\s*)?")


def keys(text):
    """Return the key of each citation of the text.

    The key is the first surname without accents and the year.
    """
    import unicodedata

    flat = LINE_BREAK.sub(" ", text)
    found = set()
    for citation in CITATIONS:
        for surname, year in citation.findall(flat):
            plain = (
                unicodedata.normalize("NFKD", surname)
                .encode("ascii", "ignore")
                .decode()
            )
            found.add(plain.lower() + year)
    return found


@pytest.mark.parametrize(
    "text, key",
    [
        (
            "the test Bergmeir, Hyndman and Koo (2018) make on the cross-validation",
            "bergmeir2018",
        ),
        (
            "the fraction of hits (Nowotarski and Weron,\n    2018). Made hour by hour",
            "nowotarski2018",
        ),
        (
            "that of Trebbien et al.\n    (2023): the mean of the absolute value",
            "trebbien2023",
        ),
        (
            "in the code of Marcjasz et al.\n# (2023): `FLOOR + STRETCH * softplus`",
            "marcjasz2023",
        ),
        (
            "as Hyndman and\n# Athanasopoulos (2021) advise for a seasonal series",
            "hyndman2021",
        ),
        (
            "the unconditional coverage test of Kupiec (1995) at each hour",
            "kupiec1995",
        ),
    ],
)
def test_a_citation_gives_its_first_author_and_year(text, key):
    assert keys(text) == {key}


def test_every_citation_in_the_code_has_its_entry():
    cited = set()
    for path in sorted((paths._ROOT / "src" / "xai_epf").rglob("*.py")):
        cited |= keys(path.read_text(encoding="utf-8"))
    listed = set(
        re.findall(r"@\w+\{([^,\s]+),", REFERENCES.read_text(encoding="utf-8"))
    )
    assert cited, "no citation was found in the code"
    assert not cited - listed, (
        f"citations with no entry in {REFERENCES.name}: {sorted(cited - listed)}"
    )
