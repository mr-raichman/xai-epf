"""The secondary measures of Part II: how stable the explanations are, how far they agree.

Among the models of a family, between its seeds and between families.
"""

import itertools
import math

import numpy as np

# Els grups primers que comparen dos acords de Krishna et al. (2024).
_TOP = 3


def part_ii_secondary(models, stabilities, counters):
    """Torna les files de les mesures secundàries de la Part II.

    `models` és com a `part_ii_main`, sense les files de cada model; `stabilities`
    dona, per família i seed, la desviació i la magnitud de cada grup; i `counters`, per
    família i
    `(seed, configuració)`, la part del comptador de dies de cada model ajustat de la
    família que en té. Un model sense cap contribució no hi entra. L'índex d'estabilitat
    fa la mitjana de les seeds amb dos models o més, i no en té un grup que cap model no
    llegeix; dos grups empatats en un model hi compten com un canvi d'ordre al ritme de
    canvis.
    """
    import collections

    from epf.shared.units import UNITLESS
    from epf.shared.shared.spearman_pairs import spearman_pairs

    rows = []

    def add(measure, family, value, unit=UNITLESS, **keys):
        rows.append(
            {"measure": measure, "family": family, **keys, "value": value, "unit": unit}
        )

    means = {}
    for family, fits in models.items():
        kept = {key: found for key, found in fits.items() if found}
        if not kept:
            continue
        first = next(iter(kept.values()))
        unit = first["unit"]
        for (seed, rank), found in kept.items():
            for name, value in found["shares"].items():
                add("model_share", family, value, seed=seed, rank=rank, subject=name)
        for (seed, rank), found in kept.items():
            for name, value in found["slopes"].items():
                add(
                    "model_slope",
                    family,
                    value,
                    f"{unit} per GW",
                    seed=seed,
                    rank=rank,
                    subject=name,
                )
        # Caraker et al. (2026b); un sol model no en fa cap parell.
        pairs = spearman_pairs(
            np.array([list(found["shares"].values()) for found in kept.values()])
        )
        add("spearman_mean", family, float(np.mean(pairs)) if len(pairs) else math.nan)
        orders = collections.Counter(_order(found["shares"]) for found in kept.values())
        for written, count in orders.most_common():
            add("group_order", family, count, subject=written)
        by_seed = stabilities[family]
        for name in first["shares"]:
            deviations = [found[name][0] for found in by_seed.values()]
            consensus = float(np.mean([found[name][1] for found in by_seed.values()]))
            present_deviations = [one for one in deviations if not np.isnan(one)]
            # Un grup que cap model no llegeix, com un que l'elastic net deixa a zero a
            # tot arreu, no té cap importància per la qual dividir.
            index = (
                float(np.mean(present_deviations)) / consensus
                if present_deviations and consensus
                else math.nan
            )
            add("stability_index", family, index, subject=name)
            add("consensus_importance", family, consensus, unit, subject=name)
        # Caraker et al. (2026a): el signe de la diferència de magnitud de cada model,
        # contra el de la mitjana.
        table = np.array(
            [list(found["magnitudes"].values()) for found in kept.values()]
        )
        gaps = table[:, :, None] - table[:, None, :]
        flips = (np.sign(gaps) != np.sign(gaps.mean(axis=0))).mean(axis=0)
        names = list(first["magnitudes"])
        for i, j in itertools.combinations(range(len(names)), 2):
            add(
                "flip_rate",
                family,
                float(flips[i, j]),
                subject=names[i],
                other_subject=names[j],
            )
        seeds = [seed for seed, _ in kept]
        for kind, measure in (
            ("shares", "between_seeds_share"),
            ("slopes", "between_seeds_slope"),
        ):
            for name in first[kind]:
                values = [found[kind][name] for found in kept.values()]
                add(measure, family, _between_seeds(values, seeds), subject=name)
        means[family] = {
            seed: {
                kind: {
                    name: float(
                        np.mean(
                            [
                                found[kind][name]
                                for (one, _), found in kept.items()
                                if one == seed
                            ]
                        )
                    )
                    for name in first[kind]
                }
                for kind in ("shares", "slopes")
            }
            for seed in dict.fromkeys(seeds)
        }
        if "own_hour" in first:
            by_hour = {
                kind: {
                    seed: np.mean(
                        [
                            found[kind]
                            for (one, _), found in kept.items()
                            if one == seed
                        ],
                        axis=0,
                    )
                    for seed in dict.fromkeys(seeds)
                }
                for kind in ("own_hour", "late_evening")
            }
            for kind, found in by_hour.items():
                for seed, values in found.items():
                    for hour, value in enumerate(values):
                        add(kind, family, float(value), unit, seed=seed, hour=hour)
                for hour, value in enumerate(np.mean(list(found.values()), axis=0)):
                    add(kind, family, float(value), unit, hour=hour)
    for family, other in itertools.combinations(means, 2):
        for seed in means[family].keys() & means[other].keys():
            # Per nom, en l'ordre de `family`: cada família posa els grups en l'ordre
            # de la seva matriu.
            names = {
                kind: list(means[family][seed][kind]) for kind in means[family][seed]
            }
            found = _agreements(
                *(
                    tuple(
                        np.array([means[one][seed][kind][name] for name in names[kind]])
                        for kind in ("shares", "slopes")
                    )
                    for one in (family, other)
                )
            )
            for name, value in found.items():
                add(name, family, value, other_family=other, seed=seed)
    for family, shares in counters.items():
        for (seed, rank), value in shares.items():
            add("counter_share", family, value, seed=seed, rank=rank)
    return rows


def _order(shares):
    """Torna l'ordre dels grups per la seva part, `a > b`, i `a = b` si són iguals."""
    names = sorted(shares, key=lambda name: -shares[name])
    written = names[0]
    for before, name in itertools.pairwise(names):
        written += f" {'=' if shares[before] == shares[name] else '>'} {name}"
    return written


def _between_seeds(values, seeds):
    """Torna la part de la suma de quadrats d'uns valors que és entre seeds.

    La resta és dins de cada seed, entre les seves configuracions. Uns valors tots
    iguals tornen NaN.
    """
    values, seeds = np.asarray(values, dtype=np.float64), np.asarray(seeds)
    centre = values.mean()
    between = sum(
        (seeds == seed).sum() * (values[seeds == seed].mean() - centre) ** 2
        for seed in np.unique(seeds)
    )
    total = ((values - centre) ** 2).sum()
    # Uns valors tots iguals, com el pendent d'una sèrie que cap model no llegeix, no
    # tenen cap dispersió que es pugui partir.
    return float(between / total) if total else math.nan


def _agreements(first, second):
    """Torna els cinc acords de Krishna et al. (2024) entre dues famílies a una seed.

    Cada una és `(parts, pendents)`, les mitjanes de la seed en el mateix ordre de
    grups i de sèries: la correlació dels rànquings i l'acord dels parells sobre les
    parts, el dels `_TOP` primers i el dels seus llocs, i el del signe dels pendents.
    """
    from epf.outside import scipy

    (shares, slopes), (other_shares, other_slopes) = first, second
    order = np.argsort(-shares, kind="stable")
    other_order = np.argsort(-other_shares, kind="stable")
    pairs = list(itertools.combinations(range(len(shares)), 2))
    return {
        "rank_correlation": float(scipy.rank_correlation(shares, other_shares)),
        "pairwise_rank_agreement": float(
            np.mean(
                [
                    np.sign(shares[i] - shares[j])
                    == np.sign(other_shares[i] - other_shares[j])
                    for i, j in pairs
                ]
            )
        ),
        "feature_agreement": len(set(order[:_TOP]) & set(other_order[:_TOP])) / _TOP,
        "rank_agreement": float(np.mean(order[:_TOP] == other_order[:_TOP])),
        "sign_agreement": float(np.mean(np.sign(slopes) == np.sign(other_slopes))),
    }
