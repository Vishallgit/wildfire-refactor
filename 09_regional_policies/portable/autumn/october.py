"""Apply October policies in region order using current-year neighbourhood context."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from . import features
from . import neighbours as ref
from .common import need


def sparse_graph(ids, pool):
    """Rebuild only the candidate rows used by the smaller regional selectors."""
    lat, lon = ref.coords(ids)
    xyz = ref.xyz(lat, lon)
    pairs = cKDTree(xyz[pool]).sparse_distance_matrix(
        cKDTree(xyz), 10000.00001, output_type="coo_matrix"
    )
    a, b = pool[pairs.row], pairs.col
    inside = ref.geo.geodesic_distance_m(lat[a], lon[a], lat[b], lon[b]) <= 10000.000001
    return csr_matrix(
        (np.ones(int(inside.sum()), bool), (a[inside], b[inside])), shape=(len(ids), len(ids))
    )


def choose(
    doc,
    year,
    ranking,
    master,
    pct,
    other,
    *,
    matrix=None,
    october_v2=False,
    october_matrices=None,
    historical_context=None,
):
    r, rule = doc["region"], doc["rule"]
    ids, score = ranking.ids, ranking.logits
    n = len(ranking.candidates)
    p = ranking.order[:n]
    k = n if n < 50 else n * pct // 100
    capture = r in (3, 4) and october_matrices is not None
    baseline = r == 3 and october_v2 and historical_context is not None and n >= 50
    if not capture and not baseline and k in (0, n):
        return ids[p[:k]]
    if r == 5:
        g = None
    elif r in (6, 18) or r >= 21:
        g = sparse_graph(ids, p)
    else:
        g = ref.geometry(ids)
    d = features.october(r, year, ranking, master, g) if matrix is None else dict(matrix)
    np.testing.assert_array_equal(d["pool"], p)
    np.testing.assert_array_equal(d["ids"], ids)
    if capture:
        october_matrices[r] = dict(
            ids=np.asarray(ids, dtype=np.int64),
            names=np.asarray(d["names"], dtype=str),
            X=np.asarray(d["X"], dtype=np.float32),
        )
    if not baseline and k in (0, n):
        return ids[p[:k]]
    dist = ref.nearest_within_15km(ids, other)
    d.update(
        y=min(year, 2025),
        issue_year=year,
        other=other,
        region=r,
        limit=k,
        fixed=dist <= 10000.000001,
        fixed15=dist <= 15000.000001,
        auxiliary=doc.get("auxiliary"),
        climate=doc.get("climate"),
    )
    if g is not None:
        d["g"] = g[p]
    if r >= 3 and r not in (5, 6):
        rr = np.repeat(np.arange(len(ids)), np.diff(g.indptr))
        cc = g.indices
        weights = (score[cc] < score[rr]) + 0.5 * (score[cc] == score[rr])
        local = np.bincount(rr, weights=weights, minlength=len(ids)) / np.maximum(
            1, np.diff(g.indptr)
        )
        d.update(
            local_rank10=local,
            names=d["names"] + ["local_rank10"],
            X=np.column_stack((d["X"], local)).astype("f4"),
        )
    recipe = rule.get("recipe")
    if r == 1:
        from . import oct_first

        ix = oct_first.apply(d, rule["parameters"])
    elif r == 2:
        from . import oct_second

        ix = np.sort(oct_second.apply(d, oct_second.scores(d), *recipe))
    elif r == 5:
        from . import oct_filters

        ix = oct_filters.direct(d, recipe)[-1]
    elif r == 6:
        from . import oct_filters

        result = oct_filters.region6(ids, score, p, d["fixed"], d["g"], recipe)
        need(len(result) <= k, "October region 6 requires review")
        return result
    elif r == 3 and october_v2:
        from . import region3_v2

        ix = region3_v2.apply(d, recipe, doc["caps"][str(min(year, 2025))], historical_context)
    elif r in (3, 4, 7):
        from . import oct_blend

        ix = oct_blend.apply(d, recipe)
    elif r in (8, 9):
        from . import oct_coverage

        sig = oct_coverage.signals(d)
        if r == 9:
            sig = oct_coverage.adapt(d, sig)
        gate = oct_coverage.gate(d, sig[0], recipe[-1])
        ix = np.sort(oct_coverage.path(sig, gate, recipe)[:k])
    elif r == 10:
        from . import oct_tenth

        ix = oct_tenth.execute(oct_tenth.build(d), rule["sequence"])[-1]
    else:
        from . import oct_sequence

        ix = oct_sequence.apply(d, g, recipe)
    need(len(ix) == len(np.unique(ix)) <= k, f"October region {r} requires review")
    return ids[p[ix]]
