"""Regional block tiles and two-hop graph contexts from national grid IDs."""

import numpy as np


DIRECTIONS = [(0, 0)] + [(r, c) for r in (-1, 0, 1) for c in (-1, 0, 1) if (r, c) != (0, 0)]


class BlockGraph:
    """Build graph topology solely from geography, preserving the supplied block order."""

    def __init__(self, global_block_ids, *, block_width=2250, lat0=-44., lon0=110.,
                 spacing=0.005, core=16, origin=(0, 0)):
        ids = np.asarray(global_block_ids)
        if (ids.ndim != 1 or not len(ids) or ids.dtype.kind not in "iu" or np.any(ids < 0)
                or len(np.unique(ids)) != len(ids) or np.any(ids > np.iinfo(np.int64).max)):
            raise ValueError("Invalid block IDs")
        if block_width <= 0 or core <= 0:
            raise ValueError("Grid and tile widths must be positive")
        self.ids = ids.astype(np.int64, copy=False)
        self.N = len(ids)
        self.rows = self.ids // block_width
        self.cols = self.ids % block_width
        lookup = {(int(r), int(c)): i for i, (r, c) in enumerate(zip(self.rows, self.cols))}
        self.neighbours = np.full((self.N, 9), -1, np.int64)
        self.edges = np.zeros((self.N, 9, 5), np.float32)

        # Centres of 4 x 4 cells. Use local WGS84 radii for the metric offsets.
        lat = lat0 + (self.rows * 4 + 1.5) * spacing
        lon = lon0 + (self.cols * 4 + 1.5) * spacing
        a0, f0 = 6378137., 1 / 298.257223563
        e2 = f0 * (2 - f0)
        for d, (dr, dc) in enumerate(DIRECTIONS):
            ix = np.array([lookup.get((int(r + dr), int(c + dc)), -1)
                           for r, c in zip(self.rows, self.cols)], dtype=np.int64)
            self.neighbours[:, d] = ix
            ok = ix >= 0
            phi = np.deg2rad((lat[ok] + lat[ix[ok]]) / 2)
            den = 1 - e2 * np.sin(phi) ** 2
            radius_e = a0 / np.sqrt(den)
            radius_n = a0 * (1 - e2) / den ** 1.5
            east = radius_e * np.cos(phi) * np.deg2rad(lon[ix[ok]] - lon[ok])
            north = radius_n * np.deg2rad(lat[ix[ok]] - lat[ok])
            self.edges[ok, d] = np.stack(
                [east / 3000, north / 3000, np.hypot(east, north) / 3000,
                 np.full(ok.sum(), dr), np.full(ok.sum(), dc)], -1,
            )

        # A stable grouped ordering keeps members of each tile in regional index order.
        keys = np.stack([(self.rows - origin[0]) // core, (self.cols - origin[1]) // core], -1)
        self.keys, owner = np.unique(keys, axis=0, return_inverse=True)
        self.owner = owner.reshape(-1)
        order = np.argsort(self.owner, kind="stable")
        self.cores = np.split(order, np.cumsum(np.bincount(self.owner))[:-1])

    def context(self, core_indices, hops=2):
        """Add graph neighbours for message passing. Only the requested core is scored."""
        core_indices = np.asarray(core_indices)
        if (core_indices.ndim != 1 or not len(core_indices) or core_indices.dtype.kind not in "iu"
                or np.any(core_indices < 0) or np.any(core_indices >= self.N)):
            raise ValueError("Expected compact graph indices")
        if hops < 0:
            raise ValueError("Hops must be nonnegative")
        ix = np.unique(core_indices.astype(np.int64, copy=False))
        for _ in range(hops):
            nb = self.neighbours[ix].ravel()
            ix = np.unique(np.r_[ix, nb[nb >= 0]])

        # The halo may omit neighbours outside its outer edge. Mark these -1 locally.
        raw = self.neighbours[ix]
        local = np.searchsorted(ix, raw).clip(max=len(ix) - 1)
        return dict(indices=ix, core_local=np.searchsorted(ix, core_indices),
                    neighbours=np.where(ix[local] == raw, local, -1), edges=self.edges[ix])
