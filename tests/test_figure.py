def test_a_number_is_written_with_the_memorias_separators():
    # Digits that the figures write: the demand in MW, a difference with a sign, the
    # minus that matplotlib already puts there, an R², a tiny slope and a month name,
    # which is no number.
    from xai_epf.shared.look import figure

    assert figure.catalan("30000") == "30.000"
    assert figure.catalan("1234567.5") == "1.234.567,5"
    assert figure.catalan("-12.3") == "\N{MINUS SIGN}12,3"
    assert figure.catalan("\N{MINUS SIGN}150") == "\N{MINUS SIGN}150"
    assert figure.catalan("0.87") == "0,87"
    assert figure.catalan("999") == "999"
    assert figure.catalan("-3.98e-05") == "\N{MINUS SIGN}3,98e\N{MINUS SIGN}05"
    assert figure.catalan("gener") == "gener"
