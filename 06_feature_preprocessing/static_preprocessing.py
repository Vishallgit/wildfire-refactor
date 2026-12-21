"""Fit regional static inputs and apply the frozen spatial model encoding."""

import numpy as np


def _category_names(categories):
    names = tuple(categories)
    if (len(names) != 3 or any(not isinstance(k, str) or not k for k in names)
            or len(set(names)) != 3):
        raise ValueError("Expected three distinct categorical field names in register order")
    return names


def _inputs(batch, dtype):
    member = np.asarray(batch["member_mask"])
    if member.dtype != bool or member.ndim != 2 or member.shape[1] != 16:
        raise ValueError("Expected a boolean membership mask with 16 slots per block")

    def group(name, width):
        values = np.asarray(batch[name + "_static"])
        valid = np.asarray(batch[name + "_valid"])
        if (values.shape != member.shape + (width,) or valid.shape != values.shape
                or valid.dtype != bool):
            raise ValueError(f"Invalid {name} static shape or mask")
        return values, valid & member[..., None]

    x, valid = group("numeric", 9)
    codes, present = group("categorical", 3)
    if not np.can_cast(codes.dtype, np.int64, casting="safe"):
        raise ValueError("Expected integer category codes representable as int64")
    x = np.where(valid, x, 0).astype(dtype)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite valid numeric static value")

    # Keep the supplied sine and cosine columns. Encode the separate degree field too.
    angle = np.remainder(x[..., -1], 360) * np.pi / 180
    data = np.concatenate((x[..., :8], np.sin(angle)[..., None], np.cos(angle)[..., None]), axis=2)
    masks = np.concatenate((valid, valid[..., -1:]), axis=2)
    return data, masks, codes, present


class StaticFit:
    """Accumulate each regional fragment once, independently of the number of months."""

    def __init__(self, categories: list[str]):
        self._codes = {key: set() for key in _category_names(categories)}
        self._count = np.zeros(10, dtype=np.int64)
        self._mean = np.zeros(10, dtype=np.float64)
        self._m2 = np.zeros(10, dtype=np.float64)

    def add(self, batch: dict):
        data, valid, codes, present = _inputs(batch, np.float64)
        # Merge centred sums of squares to avoid cancellation for large offsets.
        for j in range(10):
            x = data[..., j][valid[..., j]]
            if not x.size:
                continue
            n = self._count[j]
            total = n + x.size
            mean = x.mean()
            delta = mean - self._mean[j]
            self._m2[j] += ((x - mean) ** 2).sum() + delta**2 * n * x.size / total
            self._mean[j] += delta * (x.size / total)
            self._count[j] = total
        for j, values in enumerate(self._codes.values()):
            values.update(np.unique(codes[..., j][present[..., j]]).tolist())

    def finish(self):
        """Return population means, protected scales and sorted category vocabularies."""
        missing = np.flatnonzero(self._count == 0)
        if missing.size:
            raise ValueError(f"No valid regional observations for static channels {missing.tolist()}")
        sd = np.sqrt(self._m2 / self._count)
        epsilon = 1e-6 * np.maximum(np.maximum(1.0, np.abs(self._mean)), sd)
        mean = self._mean.astype(np.float32)
        scale = np.maximum(sd, epsilon).astype(np.float32)
        if not np.isfinite(mean).all() or not np.isfinite(scale).all():
            raise ValueError("Nonfinite fitted static statistics")
        return mean, scale, {name: sorted(values) for name, values in self._codes.items()}


def transform_static(batch: dict, mean, scale, vocabularies: dict, categories: list[str]):
    """Apply the fitted spatial encoding to one Step 5 batch, preserving its slot order."""
    names = _category_names(categories)
    mean, scale = np.asarray(mean, np.float32), np.asarray(scale, np.float32)
    if (mean.shape != (10,) or scale.shape != (10,) or not np.isfinite(mean).all()
            or not np.isfinite(scale).all() or np.any(scale <= 0)):
        raise ValueError("Invalid numeric static statistics")
    if set(vocabularies) != set(names):
        raise ValueError("Categorical vocabularies differ from the registered fields")

    x, valid, codes, present = _inputs(batch, np.float32)
    numeric = np.where(valid, (x - mean) / scale, 0).astype(np.float32)
    if not np.isfinite(numeric).all():
        raise ValueError("Nonfinite transformed numeric static value")

    # Code 0 denotes missing, 1 unseen, and 2 onwards index the fitted vocabulary.
    encoded = np.zeros(codes.shape, dtype=np.int64)
    for j, name in enumerate(names):
        values = vocabularies[name]
        if not isinstance(values, list) or any(type(v) is not int for v in values):
            raise ValueError(f"Invalid category codes for {name}")
        known = np.asarray(values, dtype=np.int64)
        if np.any(known[1:] <= known[:-1]):
            raise ValueError(f"Expected sorted unique codes for {name}")
        mask = present[..., j]
        observed = codes[..., j][mask]
        idx = np.searchsorted(known, observed)
        matched = idx < len(known)
        matched[matched] = known[idx[matched]] == observed[matched]
        encoded[..., j][mask] = np.where(matched, idx + 2, 1)

    grid = np.stack(np.indices((4, 4)), axis=-1).reshape(16, 2).astype(np.float32)
    grid = (grid - 1.5) / 1.5
    positions = np.broadcast_to(grid, (len(x), 16, 2)).copy()
    return dict(numeric=numeric, numeric_valid=valid, categories=encoded, positions=positions)
