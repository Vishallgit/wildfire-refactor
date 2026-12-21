"""Fit one regional predictor from unique training dates and native cell slots."""

import numpy as np


class SeasonalFit:
    """Accumulate a single spatial field in independent block batches.

    The caller supplies the training calendar and masks out non-member cells.
    Observations are never repeated for overlapping target windows. Each call
    retains only local statistics and pooled sums for the individual dates.
    """

    def __init__(self, block_count: int, dates: list[int]):
        if (isinstance(block_count, bool) or not isinstance(block_count, (int, np.integer))
                or block_count <= 0):
            raise ValueError("Expected a positive number of regional blocks")
        dates = list(dates)
        if not dates or any(not isinstance(d, (int, np.integer)) or not 1 <= d // 100 <= 9999
                            or not 1 <= d % 100 <= 12 for d in dates):
            raise ValueError("Expected training dates in YYYYMM format")
        if any(b <= a for a, b in zip(dates, dates[1:])):
            raise ValueError("Training dates must be unique and increasing")
        self._calendar = np.asarray(dates, dtype=np.int32) % 100 - 1
        if np.bincount(self._calendar).max() > 255:
            raise ValueError("Support counts allow at most 255 years per calendar month")

        shape = (int(block_count), 12, 16)
        self._seen = np.zeros(shape[0], dtype=bool)
        self._monthly = np.zeros((len(dates), 3), dtype=np.float64)
        self._support = np.empty(shape, dtype=np.uint8)
        self._mean = np.empty(shape, dtype=np.float32)
        # Keep full precision until we know the field-wide stability threshold.
        self._sd = np.empty(shape, dtype=np.float64)

    def add(self, start: int, values: np.ndarray, valid: np.ndarray):
        """Add a disjoint range of [regional block, training month, native slot]."""
        if self._sd is None:
            raise ValueError("This seasonal fit has already finished")
        values, valid = np.asarray(values), np.asarray(valid)
        if (values.ndim != 3 or values.shape[1:] != (len(self._calendar), 16)
                or values.dtype.kind not in "fiu" or valid.shape != values.shape
                or valid.dtype != np.bool_):
            raise ValueError("Expected [B, T, 16] values and a matching boolean mask")
        if (isinstance(start, bool) or not isinstance(start, (int, np.integer))
                or not 0 <= start < int(start) + len(values) <= len(self._seen)):
            raise ValueError("Invalid regional block range")
        batch = slice(int(start), int(start) + len(values))
        if self._seen[batch].any():
            raise ValueError("Regional block counted twice")

        support = np.zeros((len(values), 12, 16), dtype=np.uint8)
        total = np.zeros(support.shape, dtype=np.float64)
        square = np.zeros_like(total)
        monthly = np.empty_like(self._monthly)
        for i, cm in enumerate(self._calendar):
            ok = valid[:, i]
            x = np.where(ok, values[:, i].astype(np.float64, copy=False), 0.0)
            if not np.isfinite(x).all():
                raise ValueError("Nonfinite predictor marked valid")
            xx = x * x
            support[:, cm] += ok
            total[:, cm] += x
            square[:, cm] += xx
            monthly[i] = ok.sum(), x.sum(), xx.sum()

        # The local scale uses sample variance. Cells with fewer than six
        # observations will receive regional values after all blocks arrive.
        mean = np.divide(total, support, out=np.zeros_like(total), where=support > 0)
        variance_sum = np.maximum(0.0, square - total * mean)
        self._sd[batch] = np.sqrt(variance_sum / np.maximum(support.astype(np.int16) - 1, 1))
        self._mean[batch] = mean
        self._support[batch] = support
        self._monthly += monthly
        self._seen[batch] = True

    def finish(self) -> dict:
        """Resolve regional fallback and scale floors once every block is present."""
        if self._sd is None:
            raise ValueError("This seasonal fit has already finished")
        if not self._seen.all():
            raise ValueError("Missing regional blocks in seasonal fit")
        count, sums, squares = self._monthly.T
        n = count.sum()
        if n == 0:
            raise ValueError("No observed training values for this regional predictor")
        mu = float(sums.sum() / n)
        sd = np.sqrt(max(0.0, squares.sum() / n - mu * mu))
        eps = 1e-6 * max(1.0, abs(mu), sd)
        regional = np.empty((12, 3), dtype=np.float64)
        for cm in range(12):
            take = (self._calendar == cm) & (count > 0)
            if not take.any():
                raise ValueError(f"No regional observations for calendar month {cm + 1}")
            # Each observed year has equal influence even when its coverage differs.
            rm = np.mean(sums[take] / count[take])
            second = np.mean(squares[take] / count[take])
            rs = max(np.sqrt(max(0.0, second - rm * rm)), eps)
            regional[cm] = rm, rs, eps
        if not np.isfinite(regional).all():
            raise ValueError("Nonfinite regional statistics")

        scales = np.empty_like(self._mean)
        flags = np.empty_like(self._support)
        for cm, (rm, rs, _) in enumerate(regional):
            local = self._support[:, cm] >= 6
            raw = self._sd[:, cm]
            stable = local & np.isfinite(raw) & (raw > eps)
            selected = np.where(stable, raw, rs)
            floor = 0.1 * rs + eps
            self._mean[:, cm][~local] = rm
            scales[:, cm] = np.maximum(selected, floor)
            # Bits 0, 1 and 2 indicate a regional mean, regional scale and scale floor.
            flags[:, cm] = ((~local).astype(np.uint8) | ((~stable).astype(np.uint8) << 1)
                            | ((selected < floor).astype(np.uint8) << 2))
            if not np.isfinite(self._mean[:, cm]).all() or not np.isfinite(scales[:, cm]).all():
                raise ValueError("Seasonal parameters exceed float32 range")
        self._sd = None
        return dict(absolute_mean=mu, absolute_scale=float(max(sd, eps)),
                    seasonal_mean=self._mean, seasonal_scale=scales,
                    support_years=self._support, fallback_flags=flags, regional=regional)
