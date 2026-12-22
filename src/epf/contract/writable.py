"""What a record is written as: plain values, which JSON holds."""


def plain(value):
    """Torna un valor tal com es pot escriure a JSON, sense perdre què era.

    Converteix les dates, les tuples i les claus, i deixa que qualsevol altra cosa faci
    fallar l'escriptura, en lloc d'escriure-la com a text sense dir-ho.
    """
    import datetime

    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(item) for item in value]
    if isinstance(value, datetime.date):
        return str(value)
    return value
