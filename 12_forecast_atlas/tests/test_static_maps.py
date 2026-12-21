"""Print-map geometry and forecast-only metadata checks."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import static_maps as maps

GEOGRAPHY = {
    "states": [
        {
            "code": "NT",
            "name": "Northern Territory",
            "rings": [[[129, -14], [138, -14], [138, -26], [129, -26], [129, -14]]],
        }
    ],
    "cities": [{"name": "Darwin", "lon": 130.8, "lat": -12.5}],
}


class PrintMapTests(unittest.TestCase):
    def test_land_membership_and_native_centres(self):
        rows = maps._members("blocks", [0, 2251, 3824999], [1, 1 << 6, 1 << 15])
        cells = [
            (int(r), int(c)) for rr, cc in rows for r, c in zip(rr, cc, strict=True)
        ]
        self.assertEqual(cells, [(0, 0), (5, 6), (6799, 8999)])
        self.assertEqual(
            sum(len(r) for r, _ in maps._members("blocks", [0], [65535])), 16
        )
        row, col = next(maps._members("cells", [0, 8999, 9000, 61199999], None))
        np.testing.assert_array_equal(row, [0, 0, 1, 6799])
        np.testing.assert_array_equal(col, [0, 8999, 0, 8999])

    def test_rejects_invalid_geometries(self):
        for values in (
            ("cells", [2, 2], None),
            ("cells", [-1], None),
            ("cells", [61200000], None),
            ("cells", [3], [1]),
            ("blocks", [0], None),
            ("blocks", [0], [0]),
            ("blocks", [0], [65536]),
            ("blocks", [0, 1], [1]),
            ("other", [0], None),
        ):
            with self.subTest(values=values), self.assertRaises(ValueError):
                list(maps._members(*values))

    def test_render_both_scales_and_empty_forecast(self):
        with TemporaryDirectory() as tmp:
            for scale, ids, bits in (
                ("blocks", np.array([1000 * 2250 + 1100]), np.array([1], np.uint16)),
                ("cells", np.array([4000 * 9000 + 4400]), None),
                ("cells", np.array([], np.int64), None),
            ):
                out = Path(tmp) / f"{scale}_{len(ids)}.png"
                maps.render(out, 202512, scale, ids, bits, GEOGRAPHY)
                with Image.open(out) as image:
                    self.assertEqual(image.size, (maps.WIDTH, maps.HEIGHT))
                    self.assertAlmostEqual(image.info["dpi"][0], 300, places=1)
                    self.assertEqual(image.info["ForecastDate"], "202512")
                    self.assertEqual(image.info["AlertCount"], str(len(ids)))
                    self.assertEqual(image.info["Scale"], scale)
                    self.assertIn("ABS", image.info["Source"])
                    self.assertIn("CC BY 4.0", image.info["Source"])
                    x, y = maps._xy(132, -24)
                    self.assertEqual(
                        image.getpixel((int(x), int(y))) == (20, 124, 240),
                        bool(len(ids)),
                    )


if __name__ == "__main__":
    unittest.main()
