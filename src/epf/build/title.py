"""How a series is called in the figures of the dataset."""


def title(name):
    """Torna com es diu una sèrie a les figures del dataset.

    Com a les dels models, amb la primera lletra en majúscula.
    """
    from epf.shared.information_sets import information

    label = information.SERIES[name].label
    return label[0].upper() + label[1:]
