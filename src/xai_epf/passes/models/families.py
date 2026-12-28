"""Every family, in the order all is carried out, written and drawn in."""

from collections.abc import Collection

from xai_epf.passes.models.dnn import declaration as dnn
from xai_epf.passes.models.elastic_net import declaration as elastic_net
from xai_epf.passes.models.family import Family, Searcher
from xai_epf.passes.models.floor import declaration as floor
from xai_epf.passes.models.lightgbm import declaration as lightgbm
from xai_epf.passes.models.naive import declaration as naive

FAMILIES: dict[str, Family] = {
    family.name: family
    for family in (
        *dnn.FAMILIES,
        *elastic_net.FAMILIES,
        *lightgbm.FAMILIES,
        *floor.FAMILIES,
        *naive.FAMILIES,
    )
}

EVERY = tuple(FAMILIES)

SEARCHERS: dict[str, Searcher] = {
    name: family.searcher
    for name, family in FAMILIES.items()
    if family.searcher is not None
}

MODEL_OF = {name: family.model for name, family in FAMILIES.items()}

# A model may have the name of one of its families, which then says all of them.
_MODELS = {
    model: tuple(family for family in EVERY if MODEL_OF[family] == model)
    for model in dict.fromkeys(MODEL_OF.values())
}


def meanings() -> dict[str, str]:
    found = {}
    for model, families in _MODELS.items():
        found |= _meanings(model, families)
    return found


def _meanings(model: str, families: tuple[str, ...]) -> dict[str, str]:
    others = {one: FAMILIES[one].meaning for one in families if one != model}
    listed = ", ".join(others)
    if model not in FAMILIES:
        return {model: f"the families {listed}"} | others
    meaning = FAMILIES[model].meaning
    return {model: f"{meaning}, and {listed} with it" if others else meaning} | others


def in_order(named: Collection[str]) -> list[str]:
    return [family for family in EVERY if family in named]


def named(names: list[str] | None) -> list[str]:
    from xai_epf import Refusal

    if names is None:
        return list(EVERY)
    unknown = [name for name in names if name not in _MODELS and name not in EVERY]
    if unknown:
        quoted = ", ".join(f'"{name}"' for name in unknown)
        verb = "is" if len(unknown) == 1 else "are"
        raise Refusal(
            f"{quoted} {verb} no family or model; the families: "
            f"{', '.join(EVERY)}; the models: {', '.join(_MODELS)}"
        )
    return in_order({family for name in names for family in _MODELS.get(name, (name,))})
