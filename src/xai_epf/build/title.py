"""How a series is called in the figures of the dataset."""


def title(name: str) -> str:
    """Return what a series is called in the figures of the dataset.

    As in those of the models, with the first letter in capitals.
    """
    from xai_epf.shared.information_sets import information

    label = information.SERIES[name].label
    return label[0].upper() + label[1:]
