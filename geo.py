"""Terrain, road and file-format calculations used by app.py. No user interface here.

Distances and areas are true ground values on the WGS84 ellipsoid. Terrain work is done on a
metric UTM grid. A "raster" is the dictionary returned by read_raster().
"""
import csv
import heapq
import html
import io
import json
import math
import os
import tempfile
import zipfile
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.features import geometry_mask, shapes as raster_shapes
from rasterio.io import MemoryFile
from rasterio.transform import from_bounds, from_origin
from rasterio.warp import Resampling, reproject, transform as warp_points, transform_bounds
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, mapping, shape
from shapely.ops import unary_union

WGS = "EPSG:4326"


# ---------------------------------------------------------------- basics
def read_raster(data):
    with MemoryFile(data) as mem, mem.open() as src:
        scale = float(src.scales[0]) if src.scales else 1.0
        offset = float(src.offsets[0]) if src.offsets else 0.0
        small = src.dtypes[0] in ("float32", "int16", "uint16", "uint8", "int8") and scale == 1 and offset == 0
        z = np.ma.filled(src.read(1, masked=True).astype(np.float32 if small else np.float64), np.nan)
        if src.nodata is None:      # common "no data" markers that some exports forget to declare
            z[np.isin(z, [-9999.0, -32767.0, -32768.0]) | (np.abs(z) > 1e30)] = np.nan
        z = z * scale + offset if not small else z
        return {"data": z, "scale": scale, "offset": offset, "transform": src.transform,
                "crs": src.crs.to_string() if src.crs else None, "bounds": tuple(src.bounds),
                "width": src.width, "height": src.height, "count": src.count, "dtype": str(src.dtypes[0]),
                "nodata": src.nodata, "resolution": tuple(src.res), "driver": src.driver,
                "units": getattr(src, "units", None), "tags": src.tags()}


def to_lonlat(x, y, crs):
    lon, lat = warp_points(crs, WGS, np.ravel(x), np.ravel(y))[:2]
    return np.asarray(lon, float), np.asarray(lat, float)


def from_lonlat(lon, lat, crs):
    x, y = warp_points(WGS, crs, np.ravel(lon), np.ravel(lat))[:2]
    return np.asarray(x, float), np.asarray(y, float)


def utm_epsg(lon, lat):
    return (32600 if lat >= 0 else 32700) + int(min(60, max(1, math.floor((lon + 180) / 6) + 1)))


def ground_distance(lon1, lat1, lon2, lat2):
    """Metres between points on the WGS84 ellipsoid (Andoyer-Lambert); works on arrays."""
    lon1, lat1, lon2, lat2 = (np.radians(np.asarray(v, float)) for v in (lon1, lat1, lon2, lat2))
    f, g, h = (lat1 + lat2) / 2, (lat1 - lat2) / 2, (lon1 - lon2) / 2
    sf, sg, sh = np.sin(f) ** 2, np.sin(g) ** 2, np.sin(h) ** 2
    s = sg * (1 - sh) + (1 - sf) * sh
    c = (1 - sg) * (1 - sh) + sf * sh
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.arctan(np.sqrt(s / c))
        r = np.sqrt(s * c) / w
        d = 2 * w * 6378137 * (1 + ((3 * r - 1) / (2 * c) * sf * (1 - sg) - (3 * r + 1) / (2 * s) * (1 - sf) * sg) / 298.257223563)
    return np.where(s <= 0, 0.0, d)


def utm_scale(lon, lat, epsg):
    """UTM metres per true ground metre at a place."""
    x, y = from_lonlat([lon], [lat], epsg_crs(epsg))
    a, b = to_lonlat([x[0] - 50, x[0] + 50], [y[0], y[0]], epsg_crs(epsg))
    return 100.0 / float(ground_distance(a[0], b[0], a[1], b[1]))


def epsg_crs(epsg):
    return f"EPSG:{int(epsg)}"


def raster_info(r):
    """(west, south, east, north) in degrees and the pixel size in ground metres."""
    box = transform_bounds(r["crs"], WGS, *r["bounds"], densify_pts=21)
    c, w = r["width"] / 2, r["height"] / 2
    xs, ys = zip(*[r["transform"] @ q for q in [(c, w), (c + 1, w), (c, w + 1)]])
    lon, lat = to_lonlat(xs, ys, r["crs"])
    d = ground_distance(lon[0], lat[0], lon[1:], lat[1:])
    return box, (float(d[0]), float(d[1]))


def sample(r, lon, lat):
    """Elevation at points: bilinear, or the nearest pixel beside an edge or gap. NaN outside."""
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    out = np.full(lon.shape, np.nan)
    ok = np.isfinite(lon) & np.isfinite(lat) & (np.abs(lat) <= 90) & (np.abs(lon) <= 180)
    if not ok.any():
        return out
    x, y = from_lonlat(lon[ok], lat[ok], r["crs"])
    col, row = ~r["transform"] @ (x, y)
    z, (h, w) = r["data"], r["data"].shape
    inside = (col >= 0) & (col < w) & (row >= 0) & (row < h)
    col, row = np.where(inside, col, 0) - 0.5, np.where(inside, row, 0) - 0.5
    near = z[np.clip(np.floor(row + 0.5).astype(int), 0, h - 1), np.clip(np.floor(col + 0.5).astype(int), 0, w - 1)].astype(float)
    r0, c0 = np.floor(row).astype(int), np.floor(col).astype(int)
    full = (r0 >= 0) & (c0 >= 0) & (r0 < h - 1) & (c0 < w - 1)
    a, b = np.clip(r0, 0, max(h - 2, 0)), np.clip(c0, 0, max(w - 2, 0))
    fr, fc = row - r0, col - c0
    a1, b1 = np.minimum(a + 1, h - 1), np.minimum(b + 1, w - 1)
    bil = (z[a, b].astype(float) * (1 - fr) * (1 - fc) + z[a, b1].astype(float) * (1 - fr) * fc
           + z[a1, b].astype(float) * fr * (1 - fc) + z[a1, b1].astype(float) * fr * fc)
    out[ok] = np.where(inside, np.where(full & np.isfinite(bil), bil, near), np.nan)
    return out


# ---------------------------------------------------------------- metric grid
@dataclass
class Grid:
    z: np.ndarray
    x0: float           # left edge
    y0: float           # top edge
    res: float          # UTM metres
    epsg: int
    cell_area: float    # true ground m2 of one cell
    cell: float         # true ground metres of one cell side

    @property
    def transform(self):
        return from_origin(self.x0, self.y0, self.res, self.res)

    def xy(self, row, col):
        return self.x0 + (np.asarray(col) + 0.5) * self.res, self.y0 - (np.asarray(row) + 0.5) * self.res

    def lonlat(self, row, col):
        return to_lonlat(*self.xy(row, col), epsg_crs(self.epsg))


def polygon_to(poly, epsg, src=WGS):
    """Reproject a shapely polygon."""
    def ring(c):
        x, y = warp_points(src, epsg_crs(epsg) if isinstance(epsg, int) else epsg, *zip(*[q[:2] for q in c]))[:2]
        return list(zip(x, y))
    parts = poly.geoms if isinstance(poly, MultiPolygon) else [poly]
    return unary_union([Polygon(ring(p.exterior.coords), [ring(i.coords) for i in p.interiors]).buffer(0) for p in parts])


def make_grid(r, box=None, max_cells=1_000_000, res=None, epsg=None):
    """The raster (or a lon/lat box of it) on a north-up UTM grid with square cells."""
    tif_box, pixel = raster_info(r)
    box = tif_box if box is None else (max(box[0], tif_box[0]), max(box[1], tif_box[1]), min(box[2], tif_box[2]), min(box[3], tif_box[3]))
    if box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError("This area is outside the TIFF.")
    lon, lat = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    epsg = epsg or utm_epsg(lon, lat)
    k = utm_scale(lon, lat, epsg)
    left, bottom, right, top = transform_bounds(WGS, epsg_crs(epsg), *box, densify_pts=21)
    t = r["transform"]
    same = CRS.from_user_input(r["crs"]) == CRS.from_epsg(epsg) and t.b == 0 and t.d == 0 and t.e < 0 and abs(t.a + t.e) < 1e-9 * t.a
    native = t.a if same else min(pixel) * k
    size = max(res or native, math.sqrt((right - left) * (top - bottom) / max_cells))
    if same and size <= native * 1.001 and not (res and res < native * 0.999):   # the TIFF's own pixels, untouched
        c0, c1 = max(0, math.floor((left - t.c) / t.a)), min(r["width"], math.ceil((right - t.c) / t.a))
        r0, r1 = max(0, math.floor((top - t.f) / t.e)), min(r["height"], math.ceil((bottom - t.f) / t.e))
        z = r["data"][r0:r1, c0:c1].astype(np.float64)
        return Grid(z, t.c + c0 * t.a, t.f + r0 * t.e, t.a, epsg, (t.a / k) ** 2, t.a / k)
    w, h = max(2, math.ceil((right - left) / size)), max(2, math.ceil((top - bottom) / size))
    z = np.full((h, w), np.nan, np.float64)
    reproject(r["data"], z, src_transform=t, src_crs=r["crs"], src_nodata=np.nan, dst_transform=from_origin(left, top, size, size),
              dst_crs=epsg_crs(epsg), dst_nodata=np.nan, resampling=Resampling.average if size > native * 1.5 else Resampling.bilinear)
    return Grid(z, left, top, size, epsg, (size / k) ** 2, size / k)


def clip_grid(g, poly):
    if poly is not None:
        outside = geometry_mask([mapping(polygon_to(poly, g.epsg))], g.z.shape, g.transform)
        g.z = np.where(outside, np.nan, g.z)
    if not np.isfinite(g.z).any():
        raise ValueError("The TIFF has no elevation data in this area.")
    return g


def smooth(z, sigma):
    """Gaussian smoothing that ignores gaps."""
    if not sigma:
        return z
    from scipy.ndimage import gaussian_filter
    ok = np.isfinite(z)
    total, weight = gaussian_filter(np.where(ok, z, 0), sigma), gaussian_filter(ok.astype(float), sigma)
    return np.where(ok, total / np.maximum(weight, 1e-9), np.nan)


def write_tif(g, values, tags=None):
    with MemoryFile() as mem:
        with mem.open(driver="GTiff", width=g.z.shape[1], height=g.z.shape[0], count=1, dtype="float32", crs=epsg_crs(g.epsg),
                      transform=g.transform, nodata=-9999, compress="deflate", tiled=True) as d:
            d.write(np.where(np.isfinite(values), values, -9999).astype("float32"), 1)
            d.update_tags(**(tags or {}))
        return mem.read()


def lonlat_image(g, values, max_dim=1100):
    """Values on a lat/long image for web maps and Google Earth: (array, (west, south, east, north))."""
    h, w = values.shape
    box = transform_bounds(epsg_crs(g.epsg), WGS, g.x0, g.y0 - h * g.res, g.x0 + w * g.res, g.y0, densify_pts=21)
    f = min(1, max_dim / max(h, w))
    out = np.full((max(1, round(h * f)), max(1, round(w * f))), np.nan, np.float32)
    reproject(values.astype(np.float32), out, src_transform=g.transform, src_crs=epsg_crs(g.epsg), src_nodata=np.nan,
              dst_transform=from_bounds(*box, out.shape[1], out.shape[0]), dst_crs=WGS, dst_nodata=np.nan, resampling=Resampling.nearest)
    return out, box


def colour(values, stops, colours, alpha=200):
    """RGBA picture; colours blend between the stops."""
    c = np.array([[int(h[i:i + 2], 16) for i in (1, 3, 5)] for h in colours], float)
    v = np.nan_to_num(values, nan=stops[0])
    rgb = np.stack([np.interp(v, stops, c[:, i]) for i in range(3)], -1)
    return np.concatenate([rgb, np.where(np.isfinite(values), alpha, 0)[..., None]], -1).astype(np.uint8)


def write_kmz_image(rgba, box, name):
    from PIL import Image
    png = io.BytesIO()
    Image.fromarray(rgba).save(png, "PNG")
    w, s, e, n = box
    kml = (f'<?xml version="1.0" encoding="UTF-8"?>\n<kml xmlns="http://www.opengis.net/kml/2.2"><GroundOverlay><name>{html.escape(name)}</name>'
           f'<Icon><href>image.png</href></Icon><LatLonBox><north>{n}</north><south>{s}</south><east>{e}</east><west>{w}</west></LatLonBox></GroundOverlay></kml>')
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("doc.kml", kml)
        z.writestr("image.png", png.getvalue())
    return out.getvalue()


# ---------------------------------------------------------------- contours
def nice_interval(span):
    return next((v for v in (0.5, 1, 2, 5, 10, 20, 50, 100, 200) if span / v <= 25), 500)


def contours(g, interval, smoothing=0, min_length=None, major_every=5):
    """Contour lines as features with heights."""
    from contourpy import contour_generator
    z = smooth(g.z, smoothing)
    lo, hi = np.nanmin(z), np.nanmax(z)
    levels = np.arange(math.ceil(lo / interval), math.floor(hi / interval) + 1)
    if len(levels) > 600:
        raise ValueError(f"That would make {len(levels):,} contour levels. Choose a larger spacing.")
    h, w = z.shape
    xs, ys = g.xy(np.arange(h), np.zeros(h))[1], None
    xs, ys = g.xy(np.zeros(w), np.arange(w))[0], xs
    gen = contour_generator(xs, ys, np.ma.masked_invalid(z))
    min_length = 8 * g.res if min_length is None else min_length
    out, points = [], 0
    for n in levels:
        level = round(float(n * interval), 6)
        for line in gen.lines(level):
            if len(line) < 2:
                continue
            ls = LineString(line)
            if ls.length < min_length:
                continue
            c = np.array(ls.simplify(g.res * 0.2, preserve_topology=False).coords)
            points += len(c)
            if points > 1_500_000:
                raise ValueError("Too many contour lines. Choose a larger spacing, more smoothing or a smaller area.")
            out.append((level, n % major_every == 0, c))
    if not out:
        return []
    lon, lat = to_lonlat(*np.concatenate([c for _, _, c in out]).T, epsg_crs(g.epsg))
    feats, i = [], 0
    for level, major, c in out:
        j = i + len(c)
        feats.append(feature("line", f"{level:g} m", "Major contours" if major else "Minor contours",
                             [[round(a, 7), round(b, 7), level] for a, b in zip(lon[i:j], lat[i:j])],
                             colour="#ff8c00" if major else "#ffd75e", width=3 if major else 1.5, elevation=level))
        i = j
    return feats


# ---------------------------------------------------------------- lines and roads
class Line:
    """A lon/lat line with the true distance s (metres) along it."""
    def __init__(self, coords):
        c = np.array([q[:2] for q in coords], float)
        c = c[np.r_[True, np.any(np.diff(c, axis=0) != 0, axis=1)]]
        if len(c) < 2:
            raise ValueError("The line needs at least two different points.")
        self.c = c
        self.s = np.r_[0, np.cumsum(ground_distance(c[:-1, 0], c[:-1, 1], c[1:, 0], c[1:, 1]))]
        self.length = float(self.s[-1])

    def at(self, s):
        return np.interp(s, self.s, self.c[:, 0]), np.interp(s, self.s, self.c[:, 1])

    def reverse(self):
        return Line(self.c[::-1])


def join_parts(parts):
    """Join pieces of one shape whose ends meet (up to 1 m): closest end first, straight on at a junction."""
    parts = [np.array([q[:2] for q in p], float) for p in parts if len(p) > 1]
    if not parts:
        return []
    o = parts[0][0]
    f = np.array([111320 * math.cos(math.radians(o[1])), 110800])
    seen, unique = set(), []
    for p in parts:
        key = (*sorted([tuple(p[0]), tuple(p[-1])]), len(p))
        if key not in seen:
            seen.add(key)
            unique.append(p)
    parts, xy = unique, [(p - o) * f for p in unique]
    ends, used = defaultdict(list), set()
    for i, q in enumerate(xy):
        for e in (0, -1):
            ends[tuple(np.floor(q[e]).astype(int))].append((i, e, q[e]))

    def grow(chain):
        while True:
            u, v = (chain[-2] - o) * f, (chain[-1] - o) * f
            a, b = np.floor(v).astype(int)
            near = [(math.dist(q, v), i, e) for da in (-1, 0, 1) for db in (-1, 0, 1)
                    for i, e, q in ends.get((a + da, b + db), ()) if i not in used]
            near = [n for n in near if n[0] <= 1]
            if not near:
                return chain
            closest = min(near)[0] + 0.03
            near = [n for n in near if n[0] <= closest]
            best, best_cos = None, -0.9 if len(near) > 1 else -2
            for _, i, e in near:
                q = xy[i][::-1] if e else xy[i]
                d, t = v - u, q[1] - q[0]
                m = math.hypot(*d) * math.hypot(*t)
                cos = float(d @ t) / m if m else 1
                if cos > best_cos:
                    best, best_cos = (i, e), cos
            if best is None:
                return chain
            used.add(best[0])
            chain.extend(parts[best[0]][::-1] if best[1] else parts[best[0]])
    out = []
    for i, p in enumerate(parts):
        if i not in used:
            used.add(i)
            out.append(grow(grow(list(p))[::-1]))
    return out


def lines_in(features, limit=60):
    """Joined lines of a file, longest first: [(label, Line)]."""
    groups = defaultdict(list)
    for i, f in enumerate(features):
        if f["kind"] == "line":
            groups[f.get("group", i), f["name"], f["folder"]].append(f["coords"])
    out = []
    for (_, name, folder), parts in groups.items():
        for c in join_parts(parts):
            try:
                line = Line(c)
            except ValueError:
                continue
            if line.length > 1:
                label = " / ".join(dict.fromkeys(x for x in (name, folder.split(" / ")[-1]) if x)) or "Line"
                out.append((f"{label} ({distance_text(line.length)})", line))
    return sorted(out, key=lambda q: -q[1].length)[:limit]


def distance_text(m):
    return f"{m / 1000:.3f}".rstrip("0").rstrip(".") + " km" if m >= 1000 else f"{m:.1f} m"


def chainage_name(m, style="0+100"):
    if style == "0+100":
        a = round(abs(m), 3)
        rest = a - 1000 * int(a // 1000)
        text = f"{rest:07.3f}".rstrip("0").rstrip(".")
        whole, _, dec = text.partition(".")
        return f"{'-' if m < 0 else ''}{int(a // 1000)}+{whole.zfill(3)}{'.' + dec if dec else ''}"
    return f"{m:.3f}"


def stations(line, every, start=0.0, include_end=True):
    """Distances along the line of round chainages (multiples of `every`), plus both ends."""
    if every <= 0:
        raise ValueError("The spacing must be more than 0.")
    if line.length / every > 200_000:
        raise ValueError("Too many points. Choose a larger spacing.")
    first = math.ceil(start / every - 1e-9) * every
    marks = np.arange(first, start + line.length + 1e-6, every) - start
    marks = marks[(marks >= -1e-6) & (marks <= line.length + 1e-6)].clip(0, line.length)
    if include_end:
        marks = np.r_[0.0, marks, line.length]
        marks = marks[np.r_[True, np.diff(marks) > 0.005]]
    return marks


def profile(r, line, every, start=0.0):
    """Elevation along a line: dict of arrays (chainage, lon, lat, elevation, grade %)."""
    s = stations(line, every, start)
    lon, lat = line.at(s)
    z = sample(r, lon, lat)
    with np.errstate(divide="ignore", invalid="ignore"):
        grade = np.r_[np.nan, np.diff(z) / np.diff(s) * 100]
    return {"chainage": s + start, "lon": lon, "lat": lat, "elevation": z, "grade": grade}


def profile_summary(p):
    z = p["elevation"]
    dz = np.diff(z)
    dz = dz[np.isfinite(dz)]
    return {"rise": float(dz[dz > 0].sum()), "fall": float(-dz[dz < 0].sum()),
            "max_grade": float(np.nanmax(np.abs(p["grade"]))) if np.isfinite(p["grade"]).any() else float("nan"),
            "missing": int((~np.isfinite(z)).sum())}


def cross_sections(r, line, every, half_width, step, start=0.0):
    """Heights across the line. Offsets are negative on the left and positive on the right of increasing chainage."""
    s = stations(line, every, start)
    n = int(round(half_width / step))
    if n < 1:
        raise ValueError("The point spacing must be smaller than the width.")
    if len(s) * (2 * n + 1) > 2_000_000:
        raise ValueError("Too many points. Use fewer sections or a larger point spacing.")
    off = np.linspace(-half_width, half_width, 2 * n + 1)
    lon, lat = line.at(s)
    epsg = utm_epsg(lon.mean(), lat.mean())
    k = utm_scale(lon.mean(), lat.mean(), epsg)
    x, y = from_lonlat(lon, lat, epsg_crs(epsg))
    reach = min(5.0, line.length / 2)           # direction measured over 10 m, so tiny kinks do not turn a section
    xa, ya = from_lonlat(*line.at(np.maximum(s - reach, 0)), epsg_crs(epsg))
    xb, yb = from_lonlat(*line.at(np.minimum(s + reach, line.length)), epsg_crs(epsg))
    dx, dy = xb - xa, yb - ya
    m = np.hypot(dx, dy)
    flat = m < 1e-6
    dx, dy = np.where(flat, 1, dx / np.where(flat, 1, m)), np.where(flat, 0, dy / np.where(flat, 1, m))
    px, py = x[:, None] + off * dy[:, None] * k, y[:, None] - off * dx[:, None] * k
    plon, plat = to_lonlat(px, py, epsg_crs(epsg))
    shape_ = (len(s), len(off))
    return {"chainage": s + start, "offset": off, "lon": plon.reshape(shape_), "lat": plat.reshape(shape_),
            "elevation": sample(r, plon, plat).reshape(shape_)}


# ---------------------------------------------------------------- areas and volumes
def ground_area(poly):
    """(m2, perimeter m) of a lon/lat polygon. Equal-area projection, true edge lengths."""
    c = poly.centroid
    area = polygon_to(poly, f"+proj=laea +lat_0={c.y} +lon_0={c.x} +ellps=WGS84 +units=m").area
    parts = poly.geoms if isinstance(poly, MultiPolygon) else [poly]
    edge = 0.0
    for p in parts:
        for ring in (p.exterior, *p.interiors):
            q = np.array(ring.coords)[:, :2]
            edge += float(ground_distance(q[:-1, 0], q[:-1, 1], q[1:, 0], q[1:, 1]).sum())
    return float(area), edge


def fine_grid(r, poly):
    """A grid with enough cells inside a small polygon for a reliable volume."""
    area, _ = ground_area(poly)
    _, pixel = raster_info(r)
    return clip_grid(make_grid(r, poly.bounds, 2_000_000, res=min(min(pixel), math.sqrt(area / 20_000)) if area < 20_000 * min(pixel) ** 2 else None), poly)


def cut_fill(r, poly, level=None):
    """Earthwork to make an area level. level None = the level where cut equals fill."""
    area, _ = ground_area(poly)
    g = fine_grid(r, poly)
    inside = ~geometry_mask([mapping(polygon_to(poly, g.epsg))], g.z.shape, g.transform)
    z = g.z[np.isfinite(g.z)]
    covered = z.size / max(1, inside.sum())
    level = float(z.mean()) if level is None else float(level)
    d = z - level
    return {"level": level, "area": area, "covered": min(1.0, covered), "cut": float(np.maximum(d, 0).mean() * area * min(1, covered)),
            "fill": float(np.maximum(-d, 0).mean() * area * min(1, covered)), "low": float(z.min()), "high": float(z.max()),
            "grid": g, "difference": g.z - level}


def compare(old, new, poly=None, ignore=0.0):
    """Change in height, new minus old, where both TIFFs have data."""
    (a, pa), (b, pb) = raster_info(old), raster_info(new)
    box = (max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]))
    if box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError("The two TIFFs do not cover the same place.")
    if poly is not None:
        q = poly.bounds
        box = (max(box[0], q[0]), max(box[1], q[1]), min(box[2], q[2]), min(box[3], q[3]))
        if box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError("This area is outside the part both TIFFs cover.")
    g = make_grid(old, box, 2_000_000, res=max(min(pa), min(pb)))
    other = np.full(g.z.shape, np.nan)
    reproject(new["data"], other, src_transform=new["transform"], src_crs=new["crs"], src_nodata=np.nan, dst_transform=g.transform,
              dst_crs=epsg_crs(g.epsg), dst_nodata=np.nan, resampling=Resampling.average if g.cell > 1.5 * min(pb) else Resampling.bilinear)
    g.z = other - g.z
    g = clip_grid(g, poly)
    d = g.z[np.isfinite(g.z)]
    big = np.abs(d) > ignore
    return {"grid": g, "raised": float(d[big & (d > 0)].sum() * g.cell_area), "lowered": float(-d[big & (d < 0)].sum() * g.cell_area),
            "mean": float(d.mean()), "low": float(d.min()), "high": float(d.max()), "area": d.size * g.cell_area,
            "changed": float(big.mean())}


# ---------------------------------------------------------------- slope
def slope_degrees(g):
    gy, gx = np.gradient(g.z, g.cell)
    return np.degrees(np.arctan(np.hypot(gx, gy)))


def hillshade(g, azimuth=315, altitude=45, lift=1.0):
    gy, gx = np.gradient(g.z * lift, g.cell)
    az, al = math.radians(azimuth), math.radians(altitude)
    # surface normal is (-dz/dEast, -dz/dNorth, 1); rows run south, so dz/dNorth = -gy
    up = np.sqrt(gx ** 2 + gy ** 2 + 1)
    light = (-gx * math.sin(az) * math.cos(al) + gy * math.cos(az) * math.cos(al) + math.sin(al)) / up
    return np.where(np.isfinite(g.z), np.clip(light, 0, 1) * 255, np.nan)


SLOPE_CLASSES = [(0, 5, "#2f8f4e"), (5, 15, "#9ccc65"), (15, 25, "#ffe14d"), (25, 35, "#ff9a3c"), (35, 45, "#e5482f"), (45, 91, "#7b1e6a")]


def slope_picture(values):
    out = np.zeros((*values.shape, 4), np.uint8)
    for lo, hi, c in SLOPE_CLASSES:
        out[(values >= lo) & (values < hi)] = [int(c[i:i + 2], 16) for i in (1, 3, 5)] + [190]
    return out


# ---------------------------------------------------------------- water
class Water:
    """Drainage of a grid: hollows filled, each cell drains to its steepest lower neighbour."""
    def __init__(self, g):
        self.g = g
        h, w = g.z.shape
        H, W = h + 2, w + 2
        z = np.full((H, W), np.nan)
        z[1:-1, 1:-1] = g.z
        flat = z.ravel().tolist()
        near = (1, -1, W, -W, W + 1, W - 1, -W + 1, -W - 1)
        valid = np.isfinite(z)
        edge = np.zeros_like(valid)
        for a in (-1, 0, 1):
            for b in (-1, 0, 1):
                edge |= ~np.roll(np.roll(valid, a, 0), b, 1)
        edge &= valid
        done = (~valid).ravel().tolist()
        heap = []
        for i in np.flatnonzero(edge.ravel()).tolist():
            heap.append((flat[i], i))
            done[i] = True
        heapq.heapify(heap)
        pop, push = heapq.heappop, heapq.heappush
        while heap:
            level, i = pop(heap)
            for d in near:
                j = i + d
                if not done[j]:
                    done[j] = True
                    v = flat[j]
                    if v <= level:
                        v = flat[j] = level + 1e-5
                    push(heap, (v, j))
        filled = np.array(flat).reshape(H, W)
        best, to = np.zeros((H, W)), np.full(H * W, -1)
        index = np.arange(H * W).reshape(H, W)
        for d in near:
            dist = math.sqrt(2) if abs(d) not in (1, W) else 1
            drop = (filled - np.roll(filled.ravel(), -d).reshape(H, W)) / dist
            better = np.nan_to_num(drop, nan=-1) > best
            best = np.where(better, drop, best)
            to[better.ravel()] = (index + d)[better]
        self.W, self.to = W, to
        cells = np.flatnonzero(valid.ravel())
        self.order = cells[np.argsort(-filled.ravel()[cells], kind="stable")]      # high to low
        acc, t = [0] * (H * W), to.tolist()
        for i in self.order.tolist():
            acc[i] += 1
            if t[i] >= 0:
                acc[t[i]] += acc[i]
        self.acc = np.array(acc)
        self.edge = edge.ravel()

    def rc(self, i):
        i = np.asarray(i)
        return i // self.W - 1, i % self.W - 1

    def area(self, i):
        return float(self.acc[i] * self.g.cell_area)

    def streams(self, min_area):
        """Stream lines: [(cell list, upstream area m2 at the lower end)]."""
        on = self.acc * self.g.cell_area >= min_area
        cells = np.flatnonzero(on)
        ups = np.bincount(self.to[cells][self.to[cells] >= 0], minlength=on.size)
        out = []
        for i in cells[ups[cells] != 1].tolist():
            path = [i]
            while self.to[path[-1]] >= 0:
                path.append(int(self.to[path[-1]]))
                if ups[path[-1]] != 1:
                    break
            if len(path) > 1:
                out.append((path, self.area(path[-2])))
        return out

    def stream_features(self, min_area):
        out = []
        for path, area in self.streams(min_area):
            lon, lat = self.g.lonlat(*self.rc(path))
            out.append(feature("line", f"Stream ({area / 1e4:.2f} ha upstream)", "Streams", [[round(a, 7), round(b, 7)] for a, b in zip(lon, lat)],
                               colour="#35b6ff", width=1.5 + min(4, math.log10(max(1, area / min_area)) * 2), area_ha=round(area / 1e4, 3)))
        return out

    def catchment(self, lon, lat, snap_cells=4):
        """Land draining to a point, moved to the strongest flow close by: dict with polygon and area."""
        x, y = from_lonlat([lon], [lat], epsg_crs(self.g.epsg))
        col, row = int((x[0] - self.g.x0) / self.g.res), int((self.g.y0 - y[0]) / self.g.res)
        h, w = self.g.z.shape
        near = [((a + 1) * self.W + b + 1) for a in range(max(0, row - snap_cells), min(h, row + snap_cells + 1))
                for b in range(max(0, col - snap_cells), min(w, col + snap_cells + 1))]
        near = [i for i in near if self.acc[i]]
        if not near:
            raise ValueError("That point is outside the TIFF.")
        outlet = max(near, key=lambda i: self.acc[i])
        mark = np.zeros(self.acc.size, bool)
        mark[outlet] = True
        m, t = mark.tolist(), self.to.tolist()
        for i in self.order[::-1].tolist():
            if t[i] >= 0 and m[t[i]]:
                m[i] = True
        mark = np.array(m)
        picture = mark.reshape(-1, self.W)[1:-1, 1:-1].astype("uint8")
        poly = unary_union([shape(s) for s, v in raster_shapes(picture, picture == 1, transform=self.g.transform)])
        poly = polygon_to(poly.simplify(self.g.res * 0.7), WGS, src=epsg_crs(self.g.epsg))
        olon, olat = self.g.lonlat(*self.rc([outlet]))
        return {"polygon": poly, "area": float(mark.sum() * self.g.cell_area), "lon": float(olon[0]), "lat": float(olat[0]),
                "cut_off": bool((mark & self.edge).sum() > (1 if self.edge[outlet] else 0))}

    def crossings(self, line, min_area):
        """Places where a road crosses streams: [(chainage m, lon, lat, upstream area m2)]."""
        x, y = from_lonlat(line.c[:, 0], line.c[:, 1], epsg_crs(self.g.epsg))
        road = LineString(np.c_[x, y])
        found = []
        for path, _ in self.streams(min_area):
            sx, sy = self.g.xy(*self.rc(path))
            hit = road.intersection(LineString(np.c_[sx, sy]))
            for p in getattr(hit, "geoms", [hit]):
                if p.is_empty:
                    continue
                p = p if isinstance(p, Point) else p.interpolate(0.5, normalized=True)
                i = path[int(np.argmin(np.hypot(sx - p.x, sy - p.y)))]
                found.append((self.area(i), road.project(p), p.x, p.y))
        kept = []
        for f in sorted(found, reverse=True):       # one culvert per place: keep the largest flow
            if all(abs(f[1] - q[1]) > 6 * self.g.res for q in kept):
                kept.append(f)
        out = []
        planar = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
        for area, s, px, py in sorted(kept, key=lambda q: q[1]):
            lon, lat = to_lonlat([px], [py], epsg_crs(self.g.epsg))
            out.append((float(np.interp(s, planar, line.s)), float(lon[0]), float(lat[0]), area))
        return out


# ---------------------------------------------------------------- cutting a TIFF
def cut_tif(data, poly, keep_shape=True):
    """A smaller TIFF with the original pixels, type and tags. Outside the shape is set to no data."""
    with MemoryFile(data) as mem, mem.open() as src:
        p = polygon_to(poly, src.crs.to_string())
        left, bottom, right, top = p.bounds
        q = [~src.transform @ c for c in ((left, top), (right, top), (left, bottom), (right, bottom))]
        c0, c1 = max(0, math.floor(min(a for a, _ in q) + 1e-6)), min(src.width, math.ceil(max(a for a, _ in q) - 1e-6))
        r0, r1 = max(0, math.floor(min(b for _, b in q) + 1e-6)), min(src.height, math.ceil(max(b for _, b in q) - 1e-6))
        if c1 <= c0 or r1 <= r0:
            raise ValueError("This area is outside the TIFF.")
        window = rasterio.windows.Window(c0, r0, c1 - c0, r1 - r0)
        z, t = src.read(window=window), src.window_transform(window)
        meta = {"driver": "GTiff", "width": c1 - c0, "height": r1 - r0, "count": src.count, "dtype": src.dtypes[0], "crs": src.crs,
                "transform": t, "nodata": src.nodata, "compress": "deflate", "tiled": True, "BIGTIFF": "IF_SAFER"}
        if keep_shape:
            outside = geometry_mask([mapping(p)], z.shape[1:], t)
            if outside.any():
                if meta["nodata"] is None:
                    meta["nodata"] = -9999
                    if not np.issubdtype(z.dtype, np.floating):
                        z = z.astype("float32" if z.dtype.itemsize < 4 else "float64")
                        meta["dtype"] = str(z.dtype)
                z[:, outside] = meta["nodata"]
        with MemoryFile() as out:
            with out.open(**meta) as d:
                d.write(z)
                d.update_tags(**{k: v for k, v in src.tags().items() if k != "AREA_OR_POINT"})
                d.scales, d.offsets = src.scales, src.offsets
            return out.read(), (c1 - c0, r1 - r0)


# ---------------------------------------------------------------- files: reading
def feature(kind, name, folder, coords, colour="#c8281e", width=2, **props):
    """kind point: coords [lon, lat(, z)]; line: list of them; poly: list of rings."""
    return {"kind": kind, "name": str(name or ""), "folder": str(folder or ""), "coords": coords, "colour": colour, "width": width, "props": props}


def from_geojson(obj, folder=""):
    out = []
    items = obj.get("features", [obj]) if obj.get("type") in ("FeatureCollection", "Feature") else [{"geometry": obj}]
    for n, f in enumerate(items):
        g, p = f.get("geometry"), dict(f.get("properties") or {})
        name = next((p[k] for k in ("name", "Name", "NAME", "id", "ID") if p.get(k) not in (None, "")), "")
        stack = [g] if g else []
        keep = {k: v for k, v in p.items() if isinstance(v, (str, int, float, bool)) and k not in ("name", "folder", "kind", "line", "fill", "width", "fillOpacity", "description")}
        colour_ = p.get("line") or p.get("stroke")
        colour_ = colour_ if isinstance(colour_, str) and len(colour_) == 7 and colour_[0] == "#" else "#c8281e"
        while stack:
            g = stack.pop(0)
            t = g["type"]
            if t == "GeometryCollection":
                stack.extend(g["geometries"])
                continue
            c = g["coordinates"]
            kind = {"Point": "point", "LineString": "line", "Polygon": "poly"}[t.replace("Multi", "")]
            for q in (c if t.startswith("Multi") else [c]):
                if q:
                    out.append(feature(kind, name, p.get("folder", folder), q, colour_) | {"group": n, "props": keep})
    return out


def find_column(columns, names):
    low = {str(c).strip().lower(): c for c in columns}
    return next((low[n] for n in names if n in low), None) or next((c for k, c in low.items() if any(k.startswith(n) for n in names if len(n) > 2)), None)


LAT_NAMES = ["latitude_deg", "latitude", "lat", "y_lat"]
LON_NAMES = ["longitude_deg", "longitude", "lon", "long", "lng", "x_lon"]


def read_shapes(name, data, epsg=None):
    """Any supported file as a list of features in lat/long."""
    ext = name.lower().rsplit(".", 1)[-1]
    if ext == "zip" and any(n.lower().endswith(".kml") for n in zipfile.ZipFile(io.BytesIO(data)).namelist()):
        ext = "kmz"
    if ext in ("kml", "kmz"):
        from view_kml import kml_to_geojson
        out = from_geojson(kml_to_geojson(data, keep_z=True))
    elif ext in ("geojson", "json"):
        out = from_geojson(json.loads(data.decode("utf-8-sig")))
    elif ext == "zip":
        out = _read_shp(data, epsg)
    elif ext == "dxf":
        out = _read_dxf(data, epsg)
    elif ext == "csv":
        out = _read_csv(data)
    else:
        raise ValueError("This file type is not supported.")
    if not out:
        raise ValueError("No points, lines or areas were found in this file.")
    lon, lat = np.array([q[:2] for f in out for q in flat_coords(f)], float).T
    if np.abs(lon).max() > 180 or np.abs(lat).max() > 90:
        raise ValueError("The coordinates in this file are not latitude/longitude. Choose the UTM zone it uses.")
    return out


def flat_coords(f):
    return [f["coords"]] if f["kind"] == "point" else f["coords"] if f["kind"] == "line" else [q for ring in f["coords"] for q in ring]


def map_coords(f, fn):
    c = f["coords"]
    return fn([c])[0] if f["kind"] == "point" else fn(c) if f["kind"] == "line" else [fn(ring) for ring in c]


def _project(features, src):
    def fn(c):
        lon, lat = to_lonlat([q[0] for q in c], [q[1] for q in c], src)
        return [[round(a, 8), round(b, 8), *q[2:3]] for a, b, q in zip(lon, lat, c)]
    return [{**f, "coords": map_coords(f, fn)} for f in features]


def _read_csv(data):
    text = data.decode("utf-8-sig", "replace")
    first = text.lstrip().split("\n", 1)[0]
    rows = list(csv.DictReader(io.StringIO(text), delimiter=max([",", ";", "\t"], key=first.count)))
    cols = list(rows[0]) if rows else []
    la, lo = find_column(cols, LAT_NAMES), find_column(cols, LON_NAMES)
    if not la or not lo:
        raise ValueError("The CSV needs a latitude column and a longitude column.")
    nm = find_column(cols, ["name", "point", "station", "chainage", "electrode", "id"])
    el = find_column(cols, ["elevation", "elev", "altitude", "height", "z"])
    out = []
    for i, row in enumerate(rows):
        try:
            c = [float(row[lo]), float(row[la])]
        except (TypeError, ValueError):
            continue
        try:
            c.append(float(row[el]))
        except (TypeError, ValueError, KeyError):
            pass
        out.append(feature("point", row[nm] if nm else f"Point {i + 1}", "Points", c)
                   | {"props": {k: v for k, v in row.items() if k and k not in (la, lo) and v is not None}})
    return out


def _read_shp(data, epsg):
    import shapefile
    z = zipfile.ZipFile(io.BytesIO(data))
    names = {n.lower(): n for n in z.namelist()}
    out = []
    for low, n in names.items():
        if not low.endswith(".shp"):
            continue
        base = low[:-4]
        part = {e: io.BytesIO(z.read(names[base + "." + e])) for e in ("shp", "shx", "dbf") if base + "." + e in names}
        enc = z.read(names[base + ".cpg"]).decode("ascii", "ignore").strip() if base + ".cpg" in names else "utf-8"
        rd = shapefile.Reader(**part, encoding=enc or "utf-8", encodingErrors="replace")
        feats = []
        for i, sr in enumerate(rd.iterShapeRecords()):
            if sr.shape.shapeType == 0:
                continue
            geo = json.loads(json.dumps(sr.shape.__geo_interface__))
            hs = list(getattr(sr.shape, "z", []) or [])
            fs = from_geojson({"type": "Feature", "geometry": geo, "properties": {k: v for k, v in sr.record.as_dict().items() if isinstance(v, (str, int, float))}}, os.path.basename(n)[:-4])
            if hs and sum(len(flat_coords(f)) for f in fs) == len(hs) and not any(len(flat_coords(f)[0]) > 2 for f in fs):
                it = iter(hs)
                fs = [{**f, "coords": map_coords(f, lambda c: [[*q[:2], next(it)] for q in c])} for f in fs]
            feats += [f | {"group": (n, i)} for f in fs]
        crs = epsg_crs(epsg) if epsg else None
        if base + ".prj" in names:
            try:
                crs = CRS.from_wkt(z.read(names[base + ".prj"]).decode("utf-8", "ignore")).to_wkt()
            except Exception:
                pass
        out += _project(feats, crs) if crs and not CRS.from_user_input(crs) == CRS.from_epsg(4326) else feats
    if not out:
        raise ValueError("The ZIP must contain a shapefile (.shp, .shx and .dbf).")
    return out


def _read_dxf(data, epsg):
    from ezdxf import path as dxf_path, recover
    doc, _ = recover.read(io.BytesIO(data))
    out = []
    for e in doc.modelspace():
        kind, layer = e.dxftype(), e.dxf.layer
        if kind == "POINT":
            out.append(feature("point", "", layer, list(e.dxf.location)))
        elif kind in ("TEXT", "MTEXT"):
            text = e.dxf.text if kind == "TEXT" else e.plain_text()
            out.append(feature("point", text, layer, list(e.dxf.insert)))
        elif kind in ("LINE", "LWPOLYLINE", "POLYLINE", "ARC", "CIRCLE", "ELLIPSE", "SPLINE"):
            try:
                pts = [list(v) for v in dxf_path.make_path(e).flattening(0.05)]
            except Exception:
                continue
            closed = kind in ("CIRCLE",) or getattr(e, "is_closed", False) or getattr(e, "closed", False)
            if len(pts) > 1:
                out.append(feature("poly", "", layer, [pts]) if closed is True and len(pts) > 3 else feature("line", "", layer, pts))
    return _project(out, epsg_crs(epsg)) if epsg else out


# ---------------------------------------------------------------- files: writing
DOT = ('<IconStyle><color>ff00ffff</color><scale>0.35</scale><Icon><href>https://maps.google.com/mapfiles/kml/shapes/shaded_dot.png</href></Icon>'
       '<hotSpot x="0.5" y="0.5" xunits="fraction" yunits="fraction"/></IconStyle><LabelStyle><color>ffffffff</color><scale>0.9</scale></LabelStyle>')


def write_kml(features, title="Map"):
    def esc(s):
        return html.escape("".join(ch for ch in str(s) if ch >= " " or ch in "\n\t"))

    def cs(c):
        return "<coordinates>" + " ".join(f"{q[0]:.8f},{q[1]:.8f},{q[2] if len(q) > 2 else 0:g}" for q in c) + "</coordinates>"
    styles, folders = {}, defaultdict(list)
    for f in features:
        key = (f["colour"], f["width"], f["kind"])
        sid = styles.setdefault(key, f"s{len(styles)}")
        if f["kind"] == "point":
            g = f"<Point>{cs([f['coords']])}</Point>"
        elif f["kind"] == "line":
            g = f"<LineString><tessellate>1</tessellate>{cs(f['coords'])}</LineString>"
        else:
            rings = [f"<LinearRing>{cs(r)}</LinearRing>" for r in f["coords"]]
            g = f"<Polygon><outerBoundaryIs>{rings[0]}</outerBoundaryIs>" + "".join(f"<innerBoundaryIs>{r}</innerBoundaryIs>" for r in rings[1:]) + "</Polygon>"
        extra = "".join(f'<Data name="{esc(k)}"><value>{esc(v)}</value></Data>' for k, v in f["props"].items())
        folders[f["folder"] or title].append(f"<Placemark><name>{esc(f['name'])}</name><styleUrl>#{sid}</styleUrl>"
                                             + (f"<ExtendedData>{extra}</ExtendedData>" if extra else "") + g + "</Placemark>")
    out = [f'<?xml version="1.0" encoding="UTF-8"?>\n<kml xmlns="http://www.opengis.net/kml/2.2"><Document><name>{esc(title)}</name>\n']
    for (c, w, kind), sid in styles.items():
        k = c[5:7] + c[3:5] + c[1:3]
        out.append(f'<Style id="{sid}">{DOT if kind == "point" else ""}<LineStyle><color>ff{k}</color><width>{w:g}</width></LineStyle><PolyStyle><color>55{k}</color></PolyStyle></Style>\n')
    for name, items in folders.items():
        out.append(f"<Folder><name>{esc(name)}</name>\n" + "\n".join(items) + "\n</Folder>\n")
    return "".join(out + ["</Document></kml>"]).encode("utf-8")


def write_geojson(features):
    kinds = {"point": "Point", "line": "LineString", "poly": "Polygon"}
    return json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"name": f["name"], "folder": f["folder"], **f["props"]},
         "geometry": {"type": kinds[f["kind"]], "coordinates": f["coords"]}} for f in features]}, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def write_csv(features):
    points = all(f["kind"] == "point" for f in features)
    keys = list(dict.fromkeys(k for f in features for k in f["props"]))
    keys = [k for k in keys if k.lower() not in ("name", "layer", "latitude", "longitude", "height", "shape", "type", "vertex")]
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow((["name", "layer"] if points else ["shape", "name", "layer", "type", "ring", "vertex"]) + ["latitude", "longitude", "height"] + keys)
    for n, f in enumerate(features, 1):
        rings = [[f["coords"]]] if f["kind"] == "point" else [f["coords"]] if f["kind"] == "line" else f["coords"]
        for a, ring in enumerate(rings, 1):
            for b, q in enumerate(ring, 1):
                w.writerow(([f["name"], f["folder"]] if points else [n, f["name"], f["folder"], {"poly": "area"}.get(f["kind"], f["kind"]), a, b])
                           + [f"{q[1]:.8f}", f"{q[0]:.8f}", q[2] if len(q) > 2 else ""] + [f["props"].get(k, "") for k in keys])
    return buf.getvalue().encode("utf-8-sig")


def write_shp(features, base="shapes"):
    import shapefile
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for kind, label in (("point", "points"), ("line", "lines"), ("poly", "areas")):
            fs = [f for f in features if f["kind"] == kind]
            if not fs:
                continue
            has_z = all(len(q) > 2 for f in fs for q in flat_coords(f))
            code = {"point": shapefile.POINT, "line": shapefile.POLYLINE, "poly": shapefile.POLYGON}[kind] + (10 if has_z else 0)
            files = {e: io.BytesIO() for e in ("shp", "shx", "dbf")}
            w = shapefile.Writer(**files, shapeType=code, encoding="utf-8", encodingErrors="replace")
            w.field("name", "C", 120)
            w.field("layer", "C", 120)
            keys, taken = {}, {"NAME", "LAYER"}
            for k in dict.fromkeys(k for f in fs for k in f["props"]):
                short, n = k[:10], 1
                while short.upper() in taken:
                    short, n = f"{k[:8]}{n}", n + 1
                taken.add(short.upper())
                number = all(isinstance(f["props"].get(k), (int, float)) and not isinstance(f["props"].get(k), bool) for f in fs)
                keys[k] = number
                w.field(short, "N", 20, 6) if number else w.field(short, "C", 120)
            for f in fs:
                c = f["coords"]
                if kind == "point":
                    (w.pointz if has_z else w.point)(*c[:3 if has_z else 2])
                elif kind == "line":
                    (w.linez if has_z else w.line)([[q[:3 if has_z else 2] for q in c]])
                else:       # outer ring clockwise, holes anticlockwise
                    rings = []
                    for n, ring in enumerate(c):
                        q = np.array([v[:2] for v in ring])
                        turn = float(np.sum(q[:-1, 0] * q[1:, 1] - q[1:, 0] * q[:-1, 1]))
                        ring = [v[:3 if has_z else 2] for v in ring]
                        rings.append(ring[::-1] if (turn > 0) == (n == 0) else ring)
                    (w.polyz if has_z else w.poly)(rings)
                w.record(f["name"][:120], f["folder"][:120], *[f["props"].get(k) if num else str(f["props"].get(k, ""))[:120] for k, num in keys.items()])
            w.close()
            for e, b in files.items():
                z.writestr(f"{base}_{label}.{e}", b.getvalue())
            z.writestr(f"{base}_{label}.prj", CRS.from_epsg(4326).to_wkt(version="WKT1_ESRI"))
            z.writestr(f"{base}_{label}.cpg", "UTF-8")
    return out.getvalue()


def write_dxf(features, epsg=None):
    """DXF in UTM metres. Returns (bytes, epsg)."""
    import ezdxf
    lon, lat = np.array([q[:2] for f in features for q in flat_coords(f)], float).T
    epsg = epsg or utm_epsg(float(lon.mean()), float(lat.mean()))
    doc = ezdxf.new("R2010", setup=True)
    doc.units = ezdxf.units.M
    ms = doc.modelspace()

    def fn(c):
        x, y = from_lonlat([q[0] for q in c], [q[1] for q in c], epsg_crs(epsg))
        return [(a, b, float(q[2]) if len(q) > 2 else 0.0) for a, b, q in zip(x, y, c)]
    for f in features:
        layer = "".join("_" if ch in '<>/\\":;?*|=`,' or ch < " " else ch for ch in (f["folder"] or "Shapes"))[:200] or "Shapes"
        if layer not in doc.layers:
            doc.layers.add(layer).rgb = tuple(int(f["colour"][i:i + 2], 16) for i in (1, 3, 5))
        at = {"layer": layer}
        if f["kind"] == "point":
            p = fn([f["coords"]])[0]
            ms.add_point(p, dxfattribs=at)
            if f["name"]:
                ms.add_text(f["name"], height=2, dxfattribs=at).set_placement((p[0] + 1, p[1] + 1, p[2]))
            continue
        for ring in ([f["coords"]] if f["kind"] == "line" else f["coords"]):
            p = fn(ring)
            if len({q[2] for q in p}) == 1:
                ms.add_lwpolyline([q[:2] for q in p], close=f["kind"] == "poly", dxfattribs=at | {"elevation": p[0][2]})
            else:
                ms.add_polyline3d(p, close=f["kind"] == "poly", dxfattribs=at)
    buf = io.StringIO()
    doc.write(buf)
    return buf.getvalue().encode("utf-8"), epsg


def write_shapes(features, kind, base):
    """(bytes, file name, mime) for 'KML', 'CSV', 'GeoJSON', 'Shapefile' or 'DXF'."""
    if kind == "KML":
        return write_kml(features, base), f"{base}.kml", "application/vnd.google-earth.kml+xml"
    if kind == "CSV":
        return write_csv(features), f"{base}.csv", "text/csv"
    if kind == "GeoJSON":
        return write_geojson(features), f"{base}.geojson", "application/geo+json"
    if kind == "Shapefile":
        return write_shp(features, base), f"{base}_shapefile.zip", "application/zip"
    data, epsg = write_dxf(features)
    return data, f"{base}_utm{epsg % 100}{'N' if epsg < 32700 else 'S'}.dxf", "application/dxf"


def polygons_in(features):
    """[(label, shapely polygon)]; closed lines count as areas."""
    out = []
    for i, f in enumerate(features, 1):
        rings = f["coords"] if f["kind"] == "poly" else [f["coords"]] if f["kind"] == "line" and len(f["coords"]) > 3 and f["coords"][0][:2] == f["coords"][-1][:2] else None
        if rings and len(rings[0]) > 2:
            p = Polygon([q[:2] for q in rings[0]], [[q[:2] for q in r] for r in rings[1:] if len(r) > 2]).buffer(0)
            if p.area:
                out.append((f["name"] or f"Shape {i}", p))
    return out


# ---------------------------------------------------------------- made-up files to try the tools
def sample_files():
    """A small invented hill area: two TIFFs, a road and survey points."""
    n, px, x0, y0 = 360, 5.0, 707000.0, 3443000.0
    c, r = np.meshgrid(np.arange(n), np.arange(n))
    u, v = c / n, r / n
    z = 1300 + 260 * (1 - v) + 70 * np.sin(u * 7 + 0.8) * (0.4 + v) + 35 * np.cos(v * 9 + u * 4) + 8 * np.sin(u * 31) * np.cos(v * 27)
    new = z - 12 * np.exp(-(((c - 220) / 18) ** 2 + ((r - 150) / 12) ** 2)) + 6 * np.exp(-(((c - 130) / 15) ** 2 + ((r - 230) / 15) ** 2))
    files = {}
    for name, a in (("sample_terrain.tif", z), ("sample_terrain_new.tif", new)):
        with MemoryFile() as mem:
            with mem.open(driver="GTiff", width=n, height=n, count=1, dtype="float32", crs="EPSG:32643", transform=from_origin(x0, y0, px, px),
                          nodata=-9999, compress="deflate") as d:
                d.write(a.astype("float32"), 1)
            files[name] = mem.read()
    t = np.linspace(0, 1, 160)
    x, y = x0 + 120 + t * 1560, y0 - 950 - 190 * np.sin(t * 9) - 120 * t
    lon, lat = to_lonlat(x, y, "EPSG:32643")
    road = [feature("line", "Sample road", "Road", [[round(a, 7), round(b, 7)] for a, b in zip(lon, lat)])]
    plon, plat = to_lonlat([x0 + 900, x0 + 1060, x0 + 1040, x0 + 890, x0 + 900], [y0 - 700, y0 - 710, y0 - 830, y0 - 820, y0 - 700], "EPSG:32643")
    site = [feature("poly", "Sample site", "Site", [[[round(a, 7), round(b, 7)] for a, b in zip(plon, plat)]], colour="#1f5c3d")]
    ends = []
    for name, a, b in (("Survey line A", (500, 400), (1300, 620)), ("Survey line B", (400, 1500), (1250, 1380))):
        elon, elat = to_lonlat([x0 + a[0], x0 + b[0]], [y0 - a[1], y0 - b[1]], "EPSG:32643")
        ends += [feature("point", w, name, [round(p, 7), round(q, 7)], "#ffeb3b") for w, p, q in zip(("Start", "End"), elon, elat)]
    files["sample_road.kml"] = write_kml(road + site + ends, "Sample road and site")
    pick = np.linspace(5, 154, 24).astype(int)
    files["sample_points.csv"] = ("point,latitude,longitude\n" + "".join(f"S{i + 1},{lat[j]:.8f},{lon[j]:.8f}\n" for i, j in enumerate(pick))).encode()
    return files


# ---------------------------------------------------------------- survey helpers
def match_chainage(line, points):
    """Read chainage labels beside a line: (labels used, line runs backwards?, chainage at its start) or None.
    points: [(name, lon, lat)]."""
    import re
    found = []
    for name, lon, lat in points:
        m = re.search(r"(\d+)\s*\+\s*(\d{1,3}(?:\.\d+)?)", name)
        value = int(m[1]) * 1000 + float(m[2]) if m else None
        if value is None:
            m = re.fullmatch(r"\s*(?:CH|KM|STA)?[\s.:]*(\d+(?:\.\d+)?)\s*(?:M|m)?\s*", name)
            value = float(m[1]) if m else None
        if value is not None:
            found.append((value, lon, lat))
    if len(found) < 3:
        return None
    v, lon, lat = np.array(found).T
    epsg = epsg_crs(utm_epsg(line.c[:, 0].mean(), line.c[:, 1].mean()))
    x, y = from_lonlat(line.c[:, 0], line.c[:, 1], epsg)
    px, py = from_lonlat(lon, lat, epsg)
    road, planar = LineString(np.c_[x, y]), np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    pts = [Point(a, b) for a, b in zip(px, py)]
    near = np.array([road.distance(p) <= 50 for p in pts])
    if near.sum() < 3:
        return None
    s = np.interp([road.project(p) for p, n in zip(pts, near) if n], planar, line.s)
    v = v[near]
    if np.ptp(v) == 0 or np.ptp(s) == 0:
        return None
    r = np.corrcoef(s, v)[0, 1]
    if not abs(r) > 0.99:
        return None
    start = float(np.median(v - (s if r > 0 else line.length - s)))
    return int(near.sum()), bool(r < 0), round(start, 1)


def near_count(line, points, metres=50):
    """How many points lie close to a line; used to offer the right line first."""
    if not points:
        return 0
    epsg = epsg_crs(utm_epsg(line.c[:, 0].mean(), line.c[:, 1].mean()))
    road = LineString(np.c_[from_lonlat(line.c[:, 0], line.c[:, 1], epsg)])
    px, py = from_lonlat([p[1] for p in points], [p[2] for p in points], epsg)
    return sum(road.distance(Point(a, b)) <= metres for a, b in zip(px, py))


def survey_pairs(features):
    """Straight survey lines from Start and End points in the same folder: [(name, Line)]."""
    groups, out = defaultdict(dict), []
    for f in features:
        if f["kind"] == "point":
            word = f["name"].strip().lower().rstrip(".").split(" ")[-1]
            if word in ("start", "end"):
                groups[f["folder"] or "Survey"].setdefault(word, f["coords"])
    for name, g in groups.items():
        if len(g) == 2 and g["start"][:2] != g["end"][:2]:
            out.append((name.split(" / ")[-1], Line([g["start"], g["end"]])))
    return out


def area_points(r, poly, step):
    """Latitude, longitude and elevation of every step-th TIFF pixel centre inside a shape."""
    p = polygon_to(poly, r["crs"])
    left, bottom, right, top = p.bounds
    q = [~r["transform"] @ c for c in ((left, top), (right, top), (left, bottom), (right, bottom))]
    c0, c1 = max(0, math.floor(min(a for a, _ in q))), min(r["width"], math.ceil(max(a for a, _ in q)))
    r0, r1 = max(0, math.floor(min(b for _, b in q))), min(r["height"], math.ceil(max(b for _, b in q)))
    if c1 <= c0 or r1 <= r0:
        raise ValueError("This area is outside the TIFF.")
    z = r["data"][r0:r1:step, c0:c1:step].astype(float)
    t = r["transform"] @ rasterio.Affine.translation(c0 + 0.5 - 0.5 * step, r0 + 0.5 - 0.5 * step) @ rasterio.Affine.scale(step)
    keep = np.isfinite(z) & ~geometry_mask([mapping(p)], z.shape, t)
    row, col = np.nonzero(keep)
    if not row.size:
        raise ValueError("The TIFF has no elevation data in this area.")
    x, y = r["transform"] @ (c0 + col * step + 0.5, r0 + row * step + 0.5)
    lon, lat = to_lonlat(x, y, r["crs"])
    return lon.round(8), lat.round(8), z[keep].round(3)


def pixel_count(r, poly):
    a = polygon_to(poly, r["crs"]).intersection(Polygon([(r["bounds"][i], r["bounds"][j]) for i, j in ((0, 1), (2, 1), (2, 3), (0, 3))])).area
    return int(a / abs(r["transform"].determinant))
