"""Final June, July and August settings and application. Only forecast inputs are read."""

from pathlib import Path

import numpy as np
from portable.winter.common import STORE, need, read
from selection import direct


def yearly(month, label, year):
    r = int(label)
    cfg = read(STORE / str(month) / f"R{r:02}" / "rule.json")
    common = {"rule": f"portable/winter/{month}/R{r:02}/rule.json"}
    if month == 6:
        from portable.winter.june import annual_percent

        return dict(**common, cap_percent=annual_percent(r, year))
    if month == 7:
        from portable.winter.july import budget

        return dict(**common, cap_percent=budget(r, year, 10000) / 100)
    if r == 14:
        return dict(**common, cap_percent=cfg["keep_percent"][str(year)])
    caps = {
        1: 30,
        5: 2,
        2: 10,
        3: 2,
        4: 2,
        6: 35,
        7: 4,
        8: 2,
        9: 20 if year == 2024 else 4,
        10: 2,
        11: 25,
        12: 1,
        13: 1,
        15: 2,
        16: 1,
        17: 0.5,
        18: 2,
        19: 5,
        20: 1,
        21: 1,
        22: 1,
        24: 1,
        27: 1,
        28: 1,
        29: 1,
    }
    if r in caps:
        common["cap_percent"] = caps[r]
    return common


def select(month, label, year, ranking, master, seasonal=None, settings=None):
    chosen = direct(month, label, year, ranking)
    if chosen is not None:
        return chosen
    if month == 6:
        from portable.winter import june

        return june.select(int(label), year, ranking, master, settings or {})
    if month == 7:
        from portable.winter import july

        return july.select(int(label), year, ranking, master)
    if month == 8:
        from portable.winter import august

        return august.select(int(label), year, ranking, master, settings or {})
    raise ValueError("Expected June to August")


def archived(month, label, year, ranking, release):
    """Replay the same final selectors from matching precomputed predictor matrices."""
    from portable.winter import august, july, june
    from scipy.sparse import csr_matrix

    r = int(label)
    chosen = direct(month, label, year, ranking)
    if chosen is not None:
        return chosen
    folder = Path(release) / "policies" / f"R{r:02}"
    cfg = read(STORE / str(month) / f"R{r:02}" / "rule.json")
    pool = ranking.candidates
    pos = ranking.order[: len(pool)]
    if month == 6:
        if r in (8, 12):
            return june.choose(pool, cfg["selection"])
        cap = int(len(pool) * june.annual_percent(r, year) // 100)
        if not cap and r != 1:
            return pool[:0]
        if 13 <= r <= 17:
            with np.load(folder / f"scores_{year}.npz", allow_pickle=False) as scores:
                need(np.array_equal(scores["ids"], pool), "Different June pool")
                signals = scores["signals"]
            with np.load(
                Path(release) / f"policy_models/R{r:02}/prior_{year}.npz",
                allow_pickle=False,
            ) as previous:
                need(np.array_equal(previous["pos"], pos), "Different June ordering")
                X = previous["paired"][:, :-2]
            ids = ranking.ids
            row, col = divmod(ids, 2250)
            row -= row.min()
            col -= col.min()
            shape = (row.max() + 1, col.max() + 1)

            def smooth(v, sigma, mask):
                from scipy.ndimage import gaussian_filter

                def grid(a):
                    img = np.zeros(shape)
                    img[row, col] = a
                    return gaussian_filter(img, sigma)

                return (grid(np.where(mask, v, 0)) / np.maximum(grid(mask), 1e-12))[
                    row, col
                ]

            from types import SimpleNamespace

            return june.bands(
                r, pool, X, cap, cfg, SimpleNamespace(dom=ids, smooth=smooth), signals
            )
    if month == 7:
        cap = july.budget(r, year, len(pool))
        if cap == 0:
            return pool[:0]
        if r in (3, 7, 8, 9):
            with np.load(
                folder / f"features/features_{year}.npz", allow_pickle=False
            ) as z:
                need(np.array_equal(z["ids"], pool), "Different July feature order")
                return july.ranks(pool, z["names"].tolist(), z["X"], cfg, cap)
        if r == 11:
            with np.load(
                folder / f"forecasts/inputs_{year}.npz", allow_pickle=False
            ) as z:
                rule = cfg["rule"]
                w = rule["weight"] / 100
                need(np.array_equal(z["ids"], pool), "Different July risk order")
                mass = z["risk_mass"] * rule["scale"]
                loss = np.rint(
                    1e6
                    * ((1 - w) * z["model_rank"] + w * (1 - z["soil_moisture_rank"]))
                ).astype("i8")
                g = csr_matrix(
                    (np.ones(len(z["indices"]), dtype=bool), z["indices"], z["indptr"]),
                    shape=(len(pool), len(mass)),
                )
                return pool[july.peel(g, loss, mass, cap)]
        if "parameters" in cfg:
            with np.load(
                folder / f"forecasts/forecast_{year}.npz", allow_pickle=False
            ) as z:
                need(
                    np.array_equal(z["ids"], pool) and np.array_equal(z["pos"], pos),
                    "Different July pool",
                )
                return july.apply_scores(
                    STORE / "7" / f"R{r:02}",
                    r,
                    ranking.ids,
                    pos,
                    cfg,
                    cap,
                    z["X"],
                    z["G"],
                )
    if month == 8:
        return august.select(r, year, ranking, None, {}, folder)
    raise FileNotFoundError(f"Supply original predictors for {month}/{label}/{year}")
