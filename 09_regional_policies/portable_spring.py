"""Apply April and May policies to Step 9 rankings and forecast-time regional inputs."""

import json
import math
from functools import lru_cache
from importlib import import_module
from pathlib import Path

import numpy as np

from selection import check_file

ROOT = Path(__file__).resolve().parent / "portable" / "spring"
DIGESTS = {
    "april": "aa8a5d4432cdda42b11cf4f79af00993f2780f1153651fe80ed1d48f0fa14ae2",
    "may": "272a4df523c66f81d276a9fa9b3ffa24a4dd4c199c75d18afe0b2a8b1f6dd6bd",
    "columns": "bc2921513ed4c4d33dc657522b7a4e0fb52eb64c70e858bee92f010ba17d37e7",
}
PORTFOLIOS = {18, 19, 21, 23, 25, 26, 27}
COVERAGE = {3, 4, 6, 7, 8, 9, 10, 11}
SCORE_ONLY = {5, 15, 16, 22, 24, 29}


@lru_cache(maxsize=3)
def _read(name):
    import hashlib

    values = json.loads((ROOT / (name + ".json")).read_bytes())
    canonical = json.dumps(
        values, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    if hashlib.sha256(canonical.encode()).hexdigest() != DIGESTS[name]:
        raise ValueError(f"Altered policy rules or schema in {name}.json")
    return values


def _rule(month, label):
    if month not in (4, 5):
        raise ValueError("Expected April or May")
    return _read("april" if month == 4 else "may")[str(label)]


def yearly(month, label, year):
    """Return the released candidate multiplier and annual stopping rule."""
    cfg = _rule(month, label)
    result = dict(rule=f"{month:02}-R{int(label):02}")
    if month == 4:
        result.update(
            multiplier=cfg["multiplier"], stop_percent=cfg["percent"], keep_all_below=50
        )
    else:
        budget = cfg.get("alert_budget", {})
        result.update(
            multiplier=cfg.get(
                "candidate_activity_multiplier", cfg.get("activity_multiplier")
            ),
            fraction=budget.get("year_overrides", {}).get(
                str(year), budget.get("default_fraction", [1, 1])
            ),
        )
        if str(label) == "2":
            result["budget_basis"] = "ceil(2 * activity mean), clipped to domain"
    return result


def _module(name):
    return import_module("portable.spring." + name)


def _april_apply(
    cfg, r, y, ranking, graph=None, features=None, climate=None, area=None
):
    pool = ranking.candidates
    if len(pool) < 50:
        return pool
    ix = ranking.order[: len(pool)]
    executor = _module(cfg["selector"])
    if r == 13:
        from portable.spring.neighbours import pool_distances

        return executor.select_alerts(pool, pool_distances(pool))
    if r in (14, 17):
        return executor.select_alerts(ranking.ids, ix, graph, area, cfg["weight"])
    if r == 3:
        steps = executor.select(pool, ix, features, graph, climate, ranking.mean)
    elif r <= 4:
        steps = executor.select(pool, ix, features, graph)
    else:
        steps = executor.select(
            y, pool, ix, features, cfg["columns"], graph, cfg["steps"], cfg["percent"]
        )
    pos = np.arange(len(pool))
    for pos in steps:
        pass
    return pool[pos]


def _april(cfg, r, y, ranking, master):
    from portable.spring.archive import identity
    from portable.spring.neighbours import graph

    n = len(ranking.candidates)
    if n < 50 or r == 13:
        return _april_apply(cfg, r, y, ranking)
    from portable.spring.april_inputs import climate3, generate, open_archive

    ids = ranking.ids
    ix = ranking.order[:n]
    fr = dict(source_identity=identity(master), year=y, region_id=r)
    if r in (14, 17):
        g = graph(ids, 4, ix)
        g.data = np.where(g.data <= 3, 5, np.where(g.data <= 5, 10, 15)).astype(
            np.uint8
        )
        path = open_archive(fr)
        area = np.load(path("RUNTIME_MMAP/area_km2.npy"), allow_pickle=False).sum(
            1, dtype=np.float64
        )
        return _april_apply(cfg, r, y, ranking, g, area=area)
    g = graph(ids, 4)
    v = generate(fr, ids, ix, ranking.logits, g)
    climate = climate3(fr, ids) if r == 3 else None
    return _april_apply(cfg, r, y, ranking, g, v, climate)


def _history(base):
    past = []
    for year in range(2004, 2021):
        with np.load(
            base.file(f"HISTORICAL_TARGET_STORE/monthly/{year}05.npz"),
            allow_pickle=False,
        ) as file:
            labels = file["strict_label"]
        if labels.shape != base.ids.shape or not np.isin(labels, [-1, 0, 1]).all():
            raise ValueError("Invalid historical May labels")
        past.append(labels)
    return np.stack(past)


def _summary(data, hist, g):
    fires, known = hist == 1, hist >= 0
    pos = fires.sum(0)
    valid = known.sum(0)
    data.update(
        support=np.all(known[:6], axis=0),
        history_count=pos,
        history_known=valid,
        history_rate=(pos + 0.5) / (valid + 1),
        last_fire=np.where(fires, np.arange(2004, 2021)[:, None], -1).max(0),
    )
    for decay in (0.5, 0.8, 0.95):
        weights = decay ** np.arange(16, -1, -1)[:, None]
        data[f"recent_{decay}"] = (0.25 + (fires * weights).sum(0)) / (
            2 + (known * weights).sum(0)
        )
    if g is not None:
        data["local_history"] = (g @ pos + 0.5) / (g @ valid + 1)


def _may_inputs(cfg, r, y, ranking, master):
    from scipy.stats import rankdata

    from portable.spring.archive import identity
    from portable.spring.climate import NAMES, Archive
    from portable.spring.may_inputs import (
        analog,
        environmental,
        propensity,
        region18_analogs,
        seasonal,
    )
    from portable.spring.neighbours import graph

    ids = ranking.ids
    pool = ranking.order[: len(ranking.candidates)].astype(np.int32)
    issue = {"years": (y,)}
    if r in SCORE_ONLY:
        return issue
    base = Archive(identity(master))
    if not np.array_equal(base.ids, ids):
        raise ValueError("May geography differs from forecast")
    g = None
    if r not in (12, 17, 20):
        g = graph(ids, 5)
        issue["geography10.npz"] = g
    data = {
        "ids": ids,
        "areas": base.area.sum(1, dtype=np.float64),
        f"pool_{y}": pool,
        f"scores_{y}": ranking.logits,
    }
    issue["forecast_inputs.npz"] = data
    if r not in (12, 13, 28):
        hist = _history(base)
        _summary(data, hist, g)
    if r in (17, 20):
        return issue
    if r != 1:
        w = base.weather(y)
        issue["weather_inputs.npz"] = {"names": np.asarray(NAMES), str(y): w}
    if r in (2, 14, 18, 25, 26, 27):
        climates = np.stack(
            [
                base.weather(t).astype(np.float32)
                for t in range(2005 if r == 2 else 2004, 2021)
            ]
        )
    if r == 2 or r in COVERAGE:
        num, den = [3, 25] if r == 11 else cfg["alert_budget"]["default_fraction"]
        count = min(len(ids), math.ceil(2 * ranking.mean)) if r == 2 else len(pool)
        data[f"cap_{y}"] = np.int64(count * num // den)
    if r in (1, 2):
        fields = _read("columns")
        cols = fields["names"][: 158 if r == 1 else 167]
        n = cols.index("model_C__full_G_percentile_rank")
        values = environmental(base, fields, y, pool, n)
        pos, known = data["history_count"], data["history_known"]
        rate = np.divide(pos, known, out=np.full(len(ids), np.nan), where=known > 0)
        percentile = (rankdata(ranking.logits) - 0.5) / len(ids)
        values = np.column_stack((values, percentile, pos, known, rate))
        if r == 2:
            values = np.column_stack(
                (values, seasonal(hist, climates, w.astype("f4"), g, ids, y, r))
            )
        if values.shape != (len(ids), len(cols)):
            raise ValueError("May input columns do not match their published order")
        data.update(names=np.asarray(cols))
        data[f"feature_{y}"] = values
    if r in PORTFOLIOS or r in (11, 14):
        issue["PROPENSITY_SCORES.npz"] = propensity(hist, w, y, ids, g, r)
    if r in (14, 25, 26, 27):
        issue["ANALOG_SCORES.npz"] = analog(hist, climates, w, y, NAMES)
    if r == 18:
        issue["analogue_scores.npz"] = region18_analogs(
            hist, climates, w, y, ids, pool, data["history_rate"], NAMES
        )
    return issue


def _may_11(model, issue, cfg, y, ids, raw, mean):
    from scipy.special import logit
    from scipy.stats import rankdata

    from portable.spring.may_11 import select

    geography = issue["geography10.npz"]
    basis = {k: logit(np.clip(v, 0.001, 0.999)) for k, v in model.features[y].items()}

    def ranked(a):
        return logit(np.clip((rankdata(a) - 0.5) / len(a), 0.001, 0.999))

    a = issue["PROPENSITY_SCORES.npz"]
    basis["learned1"] = logit(np.clip(a[f"model1_{y}"], 1e-6, 1 - 1e-6))
    basis["learned2_rank"] = ranked(a[f"model2_{y}"])
    inside = np.zeros(len(ids))
    inside[model.select(y, cfg["prior"])] = 1
    basis["previous_policy"] = inside
    degree = np.diff(geography.indptr)
    for k in ("forecast", "learned2_rank"):
        avg = geography @ basis[k] / degree
        basis[k + "_mean10"] = ranked(avg)
        basis[k + "_contrast10"] = ranked(basis[k] - avg)
    mask = np.zeros(len(ids))
    mask[model.pools[y]] = 1
    basis["nearby_candidate_density"] = ranked(geography @ mask / degree)
    return select(y, ids, raw, mean, basis, cfg)


def _may_apply(cfg, r, y, ranking, issue):
    ids, raw, mean = ranking.ids, ranking.logits, ranking.mean
    data = issue.get("forecast_inputs.npz")
    g = issue.get("geography10.npz")
    if r in (5, 24):
        return ranking.candidates
    if r == 1:
        return _module("may_01").Engine(issue).apply(cfg["steps"])
    if r == 2:
        m = _module("may_02")
        panel = m.Panel(y, data, g)
        pos = np.arange(len(ranking.candidates), dtype=np.int32)
        for step in cfg["serial"]:
            pos = m.serial(
                panel,
                pos,
                step["weights"],
                step["protected"],
                step["radius"],
                step["loss"],
                {10: g},
                gate=step.get("gate"),
            )
        return panel.ids[pos]
    if r in COVERAGE:
        from portable.spring.may_coverage import SelectorV2, SelectorV3

        model = (SelectorV2 if r == 3 else SelectorV3)(issue)
        if r == 11:
            return _may_11(model, issue, cfg, y, ids, raw, mean)
        return ids[model.select(y, cfg["selection_rule"])]
    if r in PORTFOLIOS:
        # R18 retains its original 1% portfolio as a separate input to the 3% decision.
        issue["base_fraction"] = (
            [1, 100] if r == 18 else cfg["alert_budget"]["default_fraction"]
        )
        return _module(f"may_{r:02}").apply(issue, cfg)
    apply = _module(f"may_{16 if r == 22 else r:02}").select
    if r in SCORE_ONLY:
        return apply(ids, raw, mean, cfg)
    if r == 17:
        return apply(ids, raw, mean, data["history_rate"], cfg)
    if r == 20:
        return apply(ids, raw, mean, cfg, data)
    a = issue["weather_inputs.npz"]
    weather = dict(zip(a["names"].tolist(), a[str(y)].T))
    if r == 28:
        return apply(ids, raw, mean, weather["awra_sd"], weather["kndvi"], cfg, g)
    if r == 12:
        return apply(ids, raw, mean, weather, cfg)
    if r == 14:
        weather["local_history"] = data["local_history"]
        for i in range(3):
            weather[f"propensity{i}"] = issue["PROPENSITY_SCORES.npz"][f"model{i}_{y}"]
        for name in (
            "climatology_awra_sd_change",
            "climatology_tmax",
            "climatology_awra_sd",
            "analog_water_2.0_1.0",
        ):
            weather[name] = issue["ANALOG_SCORES.npz"][f"{name}_{y}"]
    return apply(ids, raw, mean, weather, g, cfg)


def select(month, label, year, ranking, master, seasonal=None, settings=None):
    """Return only the ordered policy branch for one April or May region."""
    cfg = _rule(month, label)
    r = int(label)
    if not __debug__ or year < 2021:
        raise ValueError("Apply April and May from 2021 onward with assertions enabled")
    mult = yearly(month, label, year)["multiplier"]
    size = min(len(ranking.ids), math.ceil(mult * ranking.mean))
    if not np.array_equal(ranking.candidates, ranking.ids[ranking.order[:size]]):
        raise ValueError("Policy candidate ranking or multiplier mismatch")
    if not size:
        return ranking.candidates
    if month == 4:
        result = _april(cfg, r, year, ranking, master)
    else:
        issue = _may_inputs(cfg, r, year, ranking, master)
        result = _may_apply(cfg, r, year, ranking, issue)
    selected = np.asarray(result, dtype=np.int64)
    if (
        selected.ndim != 1
        or len(np.unique(selected)) != len(selected)
        or not np.isin(selected, ranking.candidates).all()
    ):
        raise ValueError("Invalid regional selection")
    return selected


def _archive_input(release, r, y, ranking):
    import hashlib
    import io

    source = json.loads(
        (release / "models" / f"R{r:02}" / str(y) / "FORECAST_SOURCE.json").read_bytes()
    )
    if (
        source["year"] != y
        or source["region_id"] != r
        or source["outcomes_joined"] is not False
        or source["activity_prediction"]["distribution"]["mean"] != ranking.mean
    ):
        raise ValueError("Historical activity forecast changed")
    files = {
        Path(row["path"]).name: row["sha256"] for row in source["prediction_files"]
    }
    for name, values in (
        ("global_block_ids.npy", ranking.ids),
        ("raw_logits.npy", ranking.logits),
    ):
        stream = io.BytesIO()
        np.save(stream, values, allow_pickle=False)
        if hashlib.sha256(stream.getvalue()).hexdigest() != files[name]:
            raise ValueError("Historical forecast grid or raw logits changed")
    return source


def _archived_april(cfg, release, folder, r, y, ranking, source):
    from scipy.sparse import load_npz

    if len(ranking.candidates) < 50 or r == 13:
        return _april_apply(cfg, r, y, ranking)
    if r in (14, 17):
        parts = Path(source["source_identity"]["path"]).parts
        master = release.parents[2].joinpath(*parts[-6:-1])
        return _april(cfg, r, y, ranking, master)
    pins = json.loads((folder / "INPUT_PINS.json").read_bytes())
    g = load_npz(check_file(folder / "geometry.npz", pins["graph_sha256"]))
    ix = ranking.order[: len(ranking.candidates)]
    with np.load(
        check_file(folder / "features.npz", pins["features_sha256"]), allow_pickle=False
    ) as z:
        if r == 1:
            same = np.array_equal(z[f"ids_{y}"], ranking.candidates)
            features = dict(zip(z["columns"], z[f"x_{y}"].T, strict=True))
        else:
            if r <= 4:
                same = np.array_equal(z["ids"], ranking.ids) and np.array_equal(
                    z[f"ix{y}"], ix
                )
            else:
                with np.load(
                    check_file(folder / "order.npz", pins["order_sha256"]),
                    allow_pickle=False,
                ) as order:
                    same = np.array_equal(order["ids"], ranking.ids) and np.array_equal(
                        order[f"ix{y}"], ix
                    )
            features = z[str(y)]
    if not same:
        raise ValueError("April features differ from the candidate order")
    climate = None
    if r == 3:
        # The reference feature bank contains integer weather costs on the original pool.
        ref = release / "policies" / "R03" / "evidence" / "CLIMATE_FREEZE.json"
        sha = json.loads(ref.read_bytes())["sha256"]
        priority_path = (
            release.parents[2]
            / "policy_calibrations"
            / Path(pins["original"]).parent.name
            / "climate_priorities.npz"
        )
        with np.load(check_file(priority_path, sha), allow_pickle=False) as data:
            climate = {"archived_cost": data[f"{y}_weatherboost_0"]}
    return _april_apply(cfg, r, y, ranking, g, features, climate)


def archived(month, label, year, ranking, release):
    """Reapply a historical rule using immutable pre-outcome predictors, then compare externally."""
    from contextlib import ExitStack

    from scipy.sparse import load_npz

    from portable.spring.neighbours import graph

    if year not in range(2021, 2026) or not __debug__:
        raise ValueError(
            "Use historical April or May issues from 2021 through 2025 with assertions enabled"
        )
    cfg = _rule(month, label)
    release = Path(release)
    r = int(label)
    src = _archive_input(release, r, year, ranking)
    if src["target_month"] != year * 100 + month:
        raise ValueError("Archived issue month differs")
    region = f"R{r:02}"
    folder = release / "policy_inputs" / region
    if month == 4:
        return _archived_april(cfg, release, folder, r, year, ranking, src)
    issue = {"years": (year,)}
    with ExitStack() as stack:

        def array(path):
            return stack.enter_context(np.load(path, allow_pickle=False))

        if r == 17:
            z = array(release / "policies" / region / "features" / "may_2004_2020.npz")
            if not np.array_equal(z["ids"], ranking.ids):
                raise ValueError("May historical grid differs")
            issue["forecast_inputs.npz"] = {
                "history_rate": (z["may_fire_count"] + 0.5) / (z["may_known_count"] + 1)
            }
        elif r == 20:
            issue["forecast_inputs.npz"] = array(
                release / "policies" / region / "REGIONAL_INPUTS.npz"
            )
        else:
            rows = json.loads((release / "POLICY_INPUT_INDEX.json").read_bytes())[
                region
            ]
            for name in (
                "forecast_inputs.npz",
                "weather_inputs.npz",
                "ANALOG_SCORES.npz",
                "analogue_scores.npz",
                "PROPENSITY_SCORES.npz",
                "geography10.npz",
            ):
                if name in rows:
                    p = check_file(folder / name, rows[name]["sha256"])
                    issue[name] = load_npz(p) if name == "geography10.npz" else array(p)
            if r == 28:
                issue["geography10.npz"] = graph(ranking.ids, 5)
            if "forecast_inputs.npz" in issue:
                z = issue["forecast_inputs.npz"]
                if not np.array_equal(z["ids"], ranking.ids) or not np.array_equal(
                    z[f"pool_{year}"], ranking.order[: len(ranking.candidates)]
                ):
                    raise ValueError("May candidate predictor order differs")
        return _may_apply(cfg, r, year, ranking, issue)
