"""The main measures of Part II, from what each explained fitted model summarises.

Each seed counts once, by the mean of its configurations, all alike.
"""

import numpy as np


def part_ii_main(models, roles):
    """Torna les files de les mesures principals de la Part II.

    `models` dona, per família interpretada, en l'ordre de les famílies, i per `(seed,
    configuració)`, el que en torna `summarised`, o `None`; `roles`, el registre de cada
    família. El valor d'una seed és la mitjana dels seus models que tenen alguna
    contribució; una seed sense cap no en té, queda fora de les mitjanes i va contra
    cada troballa de la família, com una seed que no la mostra: un pendent de 0 o dos
    grups empatats.
    """
    import itertools

    from epf.shared.shared.interaction_partners import PARTNERS
    from epf.shared.tables.sample_spread import sample_spread
    from epf.shared.units import UNITLESS
    from epf.shared.calendar.hours_per_day import HOURS_PER_DAY

    rows = []

    def add(measure, family, value, unit=UNITLESS, **keys):
        rows.append(
            {"measure": measure, "family": family, **keys, "value": value, "unit": unit}
        )

    for family, fits in models.items():
        seeds = sorted({seed for seed, _ in fits})
        kept = {
            seed: [found for (one, _), found in fits.items() if one == seed and found]
            for seed in seeds
        }
        kept = {seed: found for seed, found in kept.items() if found}
        if kept:
            first = next(iter(kept.values()))[0]
            unit = first["unit"]
            shares = _by_seed(kept, "shares", first["shares"])
            slopes = _by_seed(kept, "slopes", first["slopes"])
            means = {"share": {}, "slope": {}}
            for measure, by_seed, names, measured_in in (
                ("share", shares, first["shares"], UNITLESS),
                ("slope", slopes, first["slopes"], f"{unit} per GW"),
            ):
                for name in names:
                    values = [by_seed[seed][name] for seed in kept]
                    means[measure][name] = float(np.mean(values))
                    for seed in kept:
                        add(
                            measure,
                            family,
                            by_seed[seed][name],
                            measured_in,
                            seed=seed,
                            subject=name,
                        )
                    add(
                        f"{measure}_mean",
                        family,
                        means[measure][name],
                        measured_in,
                        subject=name,
                    )
                    add(
                        f"{measure}_std",
                        family,
                        sample_spread(values),
                        measured_in,
                        subject=name,
                    )
            for name in first["slopes"]:
                sign = int(np.sign(means["slope"][name]))
                shown = sum(
                    sign != 0 and np.sign(slopes[seed][name]) == sign for seed in kept
                )
                add("sign", family, sign, subject=name)
                add("sign_against", family, len(seeds) - shown, subject=name)
            share = means["share"]
            for one, other in itertools.combinations(first["shares"], 2):
                higher, lower = (
                    (other, one) if share[other] > share[one] else (one, other)
                )
                shown = 0
                if share[one] != share[other]:
                    shown = sum(
                        shares[seed][higher] > shares[seed][lower] for seed in kept
                    )
                add(
                    "order_against",
                    family,
                    len(seeds) - shown,
                    subject=higher,
                    other_subject=lower,
                )
            strongest = {}
            for seed in kept:
                best = fits.get((seed, 0))
                if not best or "partners" not in best:
                    continue
                for name, by_group in best["partners"].items():
                    for group, value in by_group.items():
                        add(
                            "partner_strength",
                            family,
                            value,
                            unit,
                            seed=seed,
                            rank=0,
                            subject=name,
                            other_subject=group,
                        )
                    top = sorted(by_group, key=lambda group: -by_group[group])[
                        :PARTNERS
                    ]
                    strongest.setdefault(name, []).append((by_group, top))
            for name, found in strongest.items():
                for group in found[0][0]:
                    mean = float(np.mean([by_group[group] for by_group, _ in found]))
                    add(
                        "partner_strength_mean",
                        family,
                        mean,
                        unit,
                        rank=0,
                        subject=name,
                        other_subject=group,
                    )
                    count = sum(group in top for _, top in found)
                    add(
                        "partner_seeds",
                        family,
                        count,
                        rank=0,
                        subject=name,
                        other_subject=group,
                    )
            if roles[family].get("selection"):
                # Uniejewski et al. (2016): un coeficient zero, que la contribució de la
                # columna a l'hora sigui zero a totes les files.
                selected = np.mean(
                    [one["selected"] for models in kept.values() for one in models],
                    axis=0,
                )
                for number, column in enumerate(first["columns"]):
                    for hour in range(HOURS_PER_DAY):
                        add(
                            "selection",
                            family,
                            float(selected[hour, number]),
                            subject=column,
                            hour=hour,
                        )
                    add(
                        "selection",
                        family,
                        float(selected[:, number].mean()),
                        subject=column,
                    )
        for seed in seeds:
            count = sum(
                found is None for (one, _), found in fits.items() if one == seed
            )
            add("models_without_contribution", family, count, seed=seed)
    return rows


def _by_seed(kept, kind, names):
    """Torna el valor de cada seed, la mitjana dels seus models, de cada nom de `names`.

    `kept` dona els models de cada seed amb alguna contribució, i `kind` què se'n
    llegeix, `shares` o `slopes`.
    """
    return {
        seed: {
            name: float(np.mean([one[kind][name] for one in models])) for name in names
        }
        for seed, models in kept.items()
    }
