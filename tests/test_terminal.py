def _shown(capsys):
    import re

    return re.sub(r"\d+:\d\d:\d\d", "h:mm:ss", capsys.readouterr().err)


def test_without_a_terminal_the_time_comes_once_after_a_blank_line(capsys):
    # Like `xai-epf dataset`, which writes nothing; `xai-epf figures`, which ends
    # with a blank line; and a block, which ends with the line of a family.
    import sys

    from xai_epf import cli

    with cli._Clock():
        pass
    assert _shown(capsys) == "Elapsed time: h:mm:ss\n\n"
    with cli._Clock():
        print("Pass 2026-10-18_14-30\n", file=sys.stderr)
    assert _shown(capsys) == "Pass 2026-10-18_14-30\n\nElapsed time: h:mm:ss\n\n"
    with cli._Clock():
        print("lightgbm: 1/2 seeds    10/20 trials", file=sys.stderr)
    assert (
        _shown(capsys)
        == "lightgbm: 1/2 seeds    10/20 trials\n\nElapsed time: h:mm:ss\n\n"
    )
