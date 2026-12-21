"""Print maps of the frozen national forecast, without any observed fire data."""

import calendar
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, PngImagePlugin

WIDTH, HEIGHT = 3060, 2700
TOP, BOTTOM = 300, 2460
INK, GOLD, BLUE = "#092F3D", "#FFB842", "#147CF0"
PAPER, SEA, LAND = "#FCFEFC", "#E7F1F2", "#FFFDF6"
SOURCE = (
    "Adapted from © Commonwealth of Australia (ABS), ASGS Edition 3, 2021 · CC BY 4.0"
)
# Plate carrée scaled to true length at the national grid's mid-latitude.
DY = (BOTTOM - TOP) / 38
DX = DY * math.cos(math.radians(27))
STATE_LABELS = {
    "WA": (122, -24.5),
    "NT": (133, -18.4),
    "SA": (135, -29.2),
    "QLD": (145, -22.6),
    "NSW": (146.5, -32.2),
    "VIC": (143, -36.4),
    "TAS": (146.4, -41.5),
}
# Label the eight capitals. Keep the names of the eastern cities offshore.
CITY_OFFSETS = {
    "Perth": (-20, 0),
    "Darwin": (-20, -10),
    "Brisbane": (20, 0),
    "Adelaide": (-20, -15),
    "Canberra": (-20, 10),
    "Sydney": (20, 0),
    "Melbourne": (-20, 25),
    "Hobart": (20, 8),
}


@lru_cache(maxsize=24)
def _font(size, style="sans"):
    names = {
        "sans": (
            "DejaVuSans.ttf",
            "arial.ttf",
            "Arial.ttf",
            "LiberationSans-Regular.ttf",
        ),
        "bold": (
            "DejaVuSans-Bold.ttf",
            "arialbd.ttf",
            "Arial Bold.ttf",
            "LiberationSans-Bold.ttf",
        ),
        "serif": (
            "DejaVuSerif.ttf",
            "georgia.ttf",
            "Georgia.ttf",
            "LiberationSerif-Regular.ttf",
        ),
    }
    for face in names[style]:
        try:
            return ImageFont.truetype(face, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _xy(lon, lat):
    return WIDTH / 2 + (lon - 133) * DX, (TOP + BOTTOM) / 2 - (lat + 27) * DY


def _basemap(draw, geography):
    draw.rectangle((0, TOP, WIDTH, BOTTOM), fill=SEA)
    for lon in range(110, 160, 10):
        x, _ = _xy(lon, 0)
        draw.line((x, TOP, x, BOTTOM), fill="#C7DBDD", width=2)
        draw.text(
            (x, BOTTOM - 50), f"{lon}°E", fill="#507781", font=_font(32), anchor="mm"
        )
    for lat in range(-10, -50, -10):
        _, y = _xy(0, lat)
        draw.line((0, y, WIDTH, y), fill="#C7DBDD", width=2)
        draw.text(
            (39, y - 28), f"{-lat}°S", fill="#507781", font=_font(32), anchor="lm"
        )

    for state in geography["states"]:
        for ring in state["rings"]:
            if len(ring) >= 3:
                points = [_xy(*p) for p in ring]
                draw.polygon(points, fill=LAND)
                draw.line([*points, points[0]], fill="#91AFB2", width=3)

    # The scale is local to 27 degrees south. No distance calculations for
    # verification use the graphic projection.
    x, y = 104, BOTTOM - 190
    length = round(500 / 111.32 * DY)
    draw.text((x, y - 47), "500 km at 27°S", fill=INK, font=_font(31), anchor="lm")
    draw.line((x, y, x + length, y), fill=INK, width=6)
    for stop in (0, length // 2, length):
        draw.line((x + stop, y - 15, x + stop, y + 2), fill=INK, width=5)


def _labels(draw, geography):
    for state in geography["states"]:
        code = state["code"]
        if code in STATE_LABELS:
            draw.text(
                _xy(*STATE_LABELS[code]),
                code,
                font=_font(36, "bold"),
                fill="#657F85",
                stroke_width=4,
                stroke_fill=LAND,
                anchor="mm",
            )
    for city in geography["cities"]:
        name = city["name"]
        if name not in CITY_OFFSETS:
            continue
        x, y = _xy(city["lon"], city["lat"])
        dx, dy = CITY_OFFSETS[name]
        draw.ellipse((x - 10, y - 10, x + 10, y + 10), fill=INK, outline=PAPER, width=3)
        draw.text(
            (x + dx, y + dy),
            name,
            anchor="lm" if dx > 0 else "rm",
            fill=INK,
            font=_font(38, "bold"),
            stroke_width=5,
            stroke_fill=PAPER,
        )


def _members(scale, ids, bits):
    """Yield native rows and columns, keeping block membership in slot order."""
    blocks = scale == "blocks"
    if scale not in ("blocks", "cells"):
        raise ValueError("Unknown forecast map scale")
    size = 1700 * 2250 if blocks else 6800 * 9000
    ids = np.asarray(ids)
    if (
        ids.ndim != 1
        or ids.dtype.kind not in "iu"
        or (ids.size and (ids[0] < 0 or ids[-1] >= size or np.any(ids[1:] <= ids[:-1])))
    ):
        raise ValueError("Expected sorted unique forecast IDs within the grid")
    ids = ids.astype(np.int64, copy=False)
    if not blocks:
        if bits is not None:
            raise ValueError("Unexpected land masks for selected cells")
        yield np.divmod(ids, 9000)
        return
    masks = np.asarray(bits)
    if (
        masks.shape != ids.shape
        or masks.dtype.kind not in "iu"
        or np.any(masks < 1)
        or np.any(masks > 65535)
    ):
        raise ValueError("Expected one nonempty 16-bit land mask per block")
    masks = masks.astype(np.uint16, copy=False)
    r, c = np.divmod(ids, 2250)
    for slot in range(16):
        keep = (masks & (1 << slot)) != 0
        yield r[keep] * 4 + slot // 4, c[keep] * 4 + slot % 4


def _alerts(image, scale, ids, bits):
    # A 0.005 degree cell is narrower than a pixel on a national print.
    # Rasterise the intersections of retained slots only, including the
    # partial pixels at their edges. Never fill the bounding box of a block.
    pixels = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    for r, c in _members(scale, ids, bits):
        x, y = _xy(110 + c * 0.005, -44 + r * 0.005)
        if scale == "blocks":
            for dx in (-DX * 0.0025, DX * 0.0025):
                for dy in (-DY * 0.0025, DY * 0.0025):
                    pixels[(y + dy).astype(int), (x + dx).astype(int)] = 255
        else:
            # Three-pixel symbols remain visible at print resolution.
            ix, iy = x.astype(int), y.astype(int)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    pixels[iy + dy, ix + dx] = 255
    layer = Image.fromarray(pixels)
    image.paste(BLUE, (0, 0, WIDTH, HEIGHT), layer)


def render(path, date, scale, ids, bits, geography):
    """Create a 300 dpi national alert PNG for a YYYYMM issue and one scale."""
    year, month = divmod(int(date), 100)
    if not 1 <= month <= 12 or not 2021 <= year <= 9999:
        raise ValueError("Expected a forecast date in YYYYMM form")
    title = f"{calendar.month_name[month]} {year}"
    if scale == "blocks":
        noun = "alert block"
        legend = "Alert blocks"
        detail = "Each block shows the footprint of up to 16 eligible 500 m land cells."
    else:
        noun = "representative alert cell"
        legend = "500 m alert cells"
        detail = "Marks are enlarged to show selected cell locations at this scale."
    image = Image.new("RGB", (WIDTH, HEIGHT), PAPER)
    draw = ImageDraw.Draw(image)
    _basemap(draw, geography)
    _alerts(image, scale, ids, bits)
    _labels(draw, geography)

    draw.rectangle((0, 0, WIDTH, TOP - 1), fill=INK)
    draw.rectangle((106, 65, 186, 74), fill=GOLD)
    draw.text(
        (216, 71),
        "AUSTRALIAN FIRE FORECAST",
        font=_font(39, "bold"),
        fill=GOLD,
        anchor="lm",
    )
    draw.text((96, 182), title, fill=PAPER, font=_font(112, "serif"), anchor="lm")
    draw.text(
        (WIDTH - 106, 112),
        f"{len(ids):,}",
        font=_font(99, "bold"),
        fill=PAPER,
        anchor="rm",
    )
    unit = noun if len(ids) == 1 else noun + "s"
    draw.text((WIDTH - 106, 217), unit, font=_font(47), fill="#D1E8E6", anchor="rm")

    draw.rectangle((106, BOTTOM + 48, 152, BOTTOM + 94), fill=BLUE)
    draw.text((181, BOTTOM + 70), legend, font=_font(45, "bold"), anchor="lm", fill=INK)
    draw.text((714, BOTTOM + 70), detail, font=_font(42), fill=INK, anchor="lm")
    draw.line((106, BOTTOM + 132, WIDTH - 106, BOTTOM + 132), fill="#C5DADC", width=2)
    draw.text((106, BOTTOM + 182), SOURCE, fill="#466572", anchor="lm", font=_font(32))
    draw.text(
        (WIDTH - 106, BOTTOM + 182),
        "WGS84   /   0.005° grid",
        fill="#466572",
        anchor="rm",
        font=_font(32),
    )

    info = PngImagePlugin.PngInfo()
    info.add_text("Title", f"Australian fire forecast · {title} · {legend}")
    info.add_text("Source", SOURCE)
    info.add_text("License", "https://creativecommons.org/licenses/by/4.0/")
    info.add_text("Cities", "Natural Earth, public domain")
    info.add_text("AlertCount", str(len(ids)))
    info.add_text("Scale", scale)
    info.add_text("ForecastDate", str(date))
    with Path(path).open("xb") as destination:
        image.save(
            destination, format="PNG", dpi=(300, 300), pnginfo=info, compress_level=4
        )
