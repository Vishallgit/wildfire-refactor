import numpy as np
from scipy.stats import rankdata


def bits(a):
    return int.from_bytes(np.packbits(a, bitorder="little").tobytes(), "little")


def unpack(m, n):
    return np.unpackbits(
        np.frombuffer(m.to_bytes((n + 7) // 8, "little"), np.uint8), bitorder="little"
    )[:n].astype(bool)


def percentile(x):
    finite = np.isfinite(x)
    ranks = np.full(len(x), np.nan)
    if finite.any():
        ranks[finite] = (rankdata(x[finite], method="average") - 0.5) / finite.sum()
    return ranks


def remove(rule, masks):
    removed = 0
    for terms in rule:
        group = masks[tuple(terms[0])]
        for term in terms[1:]:
            group &= masks[tuple(term)]
        removed |= group
    return removed


def values(p, k):
    if k == "original_rank_fraction":
        return (np.arange(p.n) + 0.5) / p.n
    return p.raw[k]


def interval_codes(p, axes):
    code = np.zeros(p.n, np.int64)
    valid = np.ones(p.n, bool)
    for feature, edges in axes:
        x = values(p, feature)
        valid &= np.isfinite(x)
        if feature in ("prior_august", "prior_smoothed"):
            valid &= p.raw["known"] >= 8
        code = code * (len(edges) + 1) + np.searchsorted(edges, x, side="right")
    return np.where(valid, code, -1)


def initial(p, rules):
    cur = p.full
    states = [cur]
    for rule in rules:
        masks = p.atom_masks(cur, {tuple(a) for group in rule for a in group})
        matched = remove(rule, masks)
        assert matched & cur == matched
        cur ^= matched
        states.append(cur)
    return states


def trajectory(p, plan):
    hist = initial(p, plan["prefix"])
    cur = hist[-1]
    if plan["cells"]:
        codes = interval_codes(p, plan["axes"])
        for c in plan["cells"]:
            cur &= ~bits(codes == c)
            hist.append(cur)
    return hist


class Panel:
    def features(self, current):
        active = unpack(current, self.n)
        return active, {k: v[active] for k, v in self.raw.items()}

    def atom_masks(self, current, atoms):
        mask, f = self.features(current)
        out = {}
        by_feature = {}
        for k, op, v in atoms:
            by_feature.setdefault(k, set()).add((op, v))
        for k, tests in by_feature.items():
            x = f[k]
            valid = np.isfinite(x)
            xf = x[valid]
            quantiles = sorted({v for op, v in tests if op in ("lo", "hi")})
            bounds = {}
            if len(xf) and np.min(xf) != np.max(xf) and quantiles:
                bounds = dict(
                    zip(
                        quantiles,
                        np.quantile(xf, np.array(quantiles) / 100, method="linear"),
                    )
                )
            for op, v in tests:
                if op in ("lo", "hi") and v not in bounds:
                    out[k, op, v] = 0
                    continue
                t = bounds[v] if op in ("lo", "hi") else v
                result = valid & (x <= t if op in ("lo", "le") else x >= t)
                full = np.zeros(self.n, bool)
                full[mask] = result
                out[k, op, v] = bits(full)
        return out
