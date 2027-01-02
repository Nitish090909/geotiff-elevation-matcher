"""Every check compares against an answer known in advance. Run: python -m pytest tests"""
import io
import math
import os
import sys
import zipfile

import numpy as np
import pytest
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from shapely.geometry import LineString, Polygon

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import geo

E0, N0, PX, N = 707000.0, 3443000.0, 2.0, 500
UTM = "EPSG:32643"


def tif(fn, nodata=-9999, crs=UTM, n=N, px=PX, e=E0, north=N0, dtype="float32"):
    c, r = np.meshgrid(np.arange(n), np.arange(n))
    z = np.asarray(fn(e + (c + .5) * px, north - (r + .5) * px), dtype) * np.ones((n, n), dtype)
    with MemoryFile() as m:
        with m.open(driver="GTiff", width=n, height=n, count=1, dtype=dtype, crs=crs, transform=from_origin(e, north, px, px), nodata=nodata) as d:
            d.write(z.astype(dtype), 1)
        return m.read()


def ras(fn, **k):
    return geo.read_raster(tif(fn, **k))


def box(x0, y0, x1, y1):
    return geo.polygon_to(Polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)]), geo.WGS, src=UTM)


def line(*pts):
    return geo.Line(np.c_[geo.to_lonlat(*zip(*pts), UTM)])


K = geo.utm_scale(77.17, 31.11, 32643)
plane = lambda x, y: 1000 + (x - E0) * .1 + (y - N0) * .05


def test_sample_plane_and_outside():
    r = ras(plane)
    x, y = np.array([E0 + 123.4, E0 + 777.7, E0 - 50]), np.array([N0 - 55.5, N0 - 901.2, N0 - 50])
    z = geo.sample(r, *geo.to_lonlat(x, y, UTM))
    assert np.allclose(z[:2], plane(x[:2], y[:2]), atol=1e-3) and np.isnan(z[2])


def test_undeclared_nodata():
    r = ras(lambda x, y: np.where(x < E0 + 100, -9999, 5), nodata=None)
    assert np.nanmin(r["data"]) == 5


def test_contours_follow_plane_and_interval():
    g = geo.make_grid(ras(plane))
    fs = geo.contours(g, 5)
    for f in fs:
        x, y = geo.from_lonlat([q[0] for q in f["coords"]], [q[1] for q in f["coords"]], UTM)
        assert np.abs(plane(x, y) - f["props"]["elevation"]).max() < 0.02
    levels = sorted({f["props"]["elevation"] for f in fs})
    assert levels[0] == 955 and levels[-1] == 1095 and np.allclose(np.diff(levels), 5)
    assert {f["props"]["elevation"] % 25 == 0 for f in fs if f["folder"] == "Major contours"} == {True}


def test_contour_of_cone_is_circle():
    cx, cy = E0 + 500, N0 - 500
    g = geo.make_grid(ras(lambda x, y: 500 - np.hypot(x - cx, y - cy)))
    f = [q for q in geo.contours(g, 100) if q["props"]["elevation"] == 200][0]
    x, y = geo.from_lonlat([q[0] for q in f["coords"]], [q[1] for q in f["coords"]], UTM)
    assert np.abs(np.hypot(x - cx, y - cy) - 300).max() < 0.5


def test_profile_grade_and_distance():
    p = geo.profile(ras(plane), line((E0 + 100, N0 - 500), (E0 + 900, N0 - 500)), 20, start=1000)
    assert p["chainage"][0] == 1000 and abs(p["chainage"][-1] - 1000 - 800 / K) < 0.05
    assert np.allclose(p["grade"][1:-1], 10 * K, atol=0.05)
    s = geo.profile_summary(p)
    assert abs(s["rise"] - 80) < 0.01 and s["fall"] == 0 and s["missing"] == 0


def test_stations_are_round_numbers():
    l = line((E0, N0 - 100), (E0 + 505, N0 - 100))
    s = geo.stations(l, 100, start=30)
    assert np.allclose(s[1:-1] + 30, [100, 200, 300, 400, 500]) and s[0] == 0 and s[-1] == pytest.approx(l.length)
    assert [geo.chainage_name(v) for v in (0, 50, 1100, 12345.5, 999.9999)] == ["0+000", "0+050", "1+100", "12+345.5", "1+000"]
    assert geo.chainage_name(10700, "plain") == "10700.000"


def test_cross_section_sides_and_width():
    # road runs north; ground falls to the east, so the right side (east) must be lower
    c = geo.cross_sections(ras(lambda x, y: 100 - (x - E0) * .2), line((E0 + 500, N0 - 900), (E0 + 500, N0 - 100)), 100, 25, 5)
    assert c["offset"].tolist() == list(range(-25, 26, 5))
    z = c["elevation"][3]
    assert z[0] > z[-1] and abs((z[0] - z[-1]) - 50 * .2 * K) < 0.01
    assert abs(geo.ground_distance(c["lon"][3][0], c["lat"][3][0], c["lon"][3][-1], c["lat"][3][-1]) - 50) < 0.02


def test_area_and_perimeter():
    a, p = geo.ground_area(box(E0 + 100, N0 - 400, E0 + 300, N0 - 100))
    assert abs(a - 60000 / K ** 2) < 1 and abs(p - 1000 / K) < 0.05


def test_cut_fill_known_volumes():
    flat = ras(lambda x, y: 110)
    v = geo.cut_fill(flat, box(E0 + 100, N0 - 200, E0 + 200, N0 - 100), 105)
    assert v["cut"] == pytest.approx(50000 / K ** 2, rel=1e-4) and v["fill"] == 0
    slope = ras(lambda x, y: 100 + (x - E0) * .1)          # across 100 m: 110 to 120, mean 115
    v = geo.cut_fill(slope, box(E0 + 100, N0 - 200, E0 + 200, N0 - 100))
    assert v["level"] == pytest.approx(115, abs=0.02) and v["cut"] == pytest.approx(v["fill"], rel=1e-6)
    assert v["cut"] == pytest.approx(12500 / K ** 2, rel=5e-3)
    small = geo.cut_fill(slope, box(E0 + 101.3, N0 - 109.1, E0 + 108.7, N0 - 103.2), 100)   # smaller than a few pixels
    assert small["cut"] == pytest.approx(7.4 * 5.9 * 10.5 / K ** 2, rel=5e-3)


def test_compare():
    old = ras(lambda x, y: 50)
    new = ras(lambda x, y: np.where((x > E0 + 200) & (x < E0 + 300) & (y > N0 - 300) & (y < N0 - 200), 47, 50.05))
    c = geo.compare(old, new, ignore=0.1)
    assert c["lowered"] == pytest.approx(30000 / K ** 2, rel=2e-3) and c["raised"] == 0
    far = ras(lambda x, y: 50, e=E0 + 50000)
    with pytest.raises(ValueError):
        geo.compare(old, far)


def test_slope_and_hillshade():
    g = geo.make_grid(ras(lambda x, y: (x - E0) * 1.0))
    assert np.nanmedian(geo.slope_degrees(g)) == pytest.approx(45, abs=0.02)
    west, east = geo.make_grid(ras(lambda x, y: (x - E0) * .5)), geo.make_grid(ras(lambda x, y: -(x - E0) * .5))
    assert np.nanmean(geo.hillshade(west, 270)) > np.nanmean(geo.hillshade(east, 270))      # lit from the west
    south, north = geo.make_grid(ras(lambda x, y: (y - N0) * .5)), geo.make_grid(ras(lambda x, y: -(y - N0) * .5))
    assert np.nanmean(geo.hillshade(north, 0)) > np.nanmean(geo.hillshade(south, 0))        # lit from the north


def valley():
    # V-shaped valley draining south along x = 250, closed by nothing at the south edge
    return ras(lambda x, y: 100 + np.abs(x - (E0 + 251)) * .3 + (y - N0) * .05 + 50, n=250)


def test_water_valley():
    w = geo.Water(geo.make_grid(valley()))
    total = 500 * 500 / K ** 2
    i = int(np.argmax(w.acc))
    row, col = w.rc(i)
    assert row >= 247 and abs(col - 125) <= 1 and w.area(i) > 0.95 * total
    lon, lat = geo.to_lonlat([E0 + 251], [N0 - 250], UTM)
    c = w.catchment(lon[0], lat[0], 1)                     # halfway down: about half the land
    assert 0.44 < c["area"] / total < 0.54
    assert geo.ground_area(c["polygon"])[0] == pytest.approx(c["area"], rel=0.02)
    x = w.crossings(line((E0 + 20, N0 - 300), (E0 + 480, N0 - 300)), total / 10)
    assert len(x) == 1 and abs(x[0][0] - 231 / K) < 4 and 0.5 < x[0][3] / total < 0.65


def test_water_fills_hollows():
    w = geo.Water(geo.make_grid(ras(lambda x, y: 50 + (x - E0) * .1 - 20 * np.exp(-((x - E0 - 250) ** 2 + (y - N0 + 250) ** 2) / 800), n=250)))
    ends = w.to[w.order] < 0
    assert set(w.order[ends]) <= set(np.flatnonzero(w.edge))      # every drop reaches the edge
    assert w.acc[w.order[ends]].sum() == len(w.order)


def test_cut_tif_keeps_pixels():
    data = tif(plane, nodata=None)
    out, size = geo.cut_tif(data, box(E0 + 100, N0 - 300, E0 + 200, N0 - 200))
    r = geo.read_raster(out)
    assert size[0] in (50, 51) and r["dtype"] == "float32"
    lon, lat = geo.to_lonlat([E0 + 151], [N0 - 251], UTM)
    assert geo.sample(r, lon, lat)[0] == geo.sample(geo.read_raster(data), lon, lat)[0]
    tri = geo.polygon_to(Polygon([(E0 + 100, N0 - 300), (E0 + 200, N0 - 300), (E0 + 100, N0 - 200)]), geo.WGS, src=UTM)
    r = geo.read_raster(geo.cut_tif(tif(lambda x, y: 7, nodata=None, dtype="uint8"), tri)[0])
    assert 0.45 < np.isfinite(r["data"]).mean() < 0.55 and np.nanmax(r["data"]) == 7


FEATURES = [geo.feature("point", "A & <B>", "Pts", [77.1, 31.1, 12.5], code=7),
            geo.feature("line", "Road", "Lines", [[77.1, 31.1, 1.0], [77.11, 31.11, 2.0], [77.12, 31.1, 3.0]]),
            geo.feature("poly", "Plot", "Areas", [[[77.1, 31.1, 5.0], [77.12, 31.1, 5.0], [77.12, 31.12, 5.0], [77.1, 31.12, 5.0], [77.1, 31.1, 5.0]],
                                                  [[77.105, 31.105, 5.0], [77.105, 31.11, 5.0], [77.11, 31.11, 5.0], [77.105, 31.105, 5.0]]])]


@pytest.mark.parametrize("kind", ["KML", "GeoJSON", "Shapefile", "DXF"])
def test_file_round_trip(kind):
    data, name, _ = geo.write_shapes(FEATURES, kind, "test")
    back = geo.read_shapes(name, data, 32643 if kind == "DXF" else None)
    for f in FEATURES:
        if kind == "DXF" and f["kind"] == "poly":
            rings = [q for q in back if q["kind"] == "poly"]
            assert len(rings) == 2
            continue
        b = [q for q in back if q["kind"] == f["kind"]][0]
        a1, a2 = np.array(geo.flat_coords(f)), np.array(geo.flat_coords(b))
        assert sorted(map(tuple, a1.round(6))) == sorted(map(tuple, a2.round(6)))
        if kind != "DXF":
            assert b["name"] == f["name"]
    if kind != "DXF":
        area = lambda fs: geo.ground_area(geo.polygons_in(fs)[0][1])[0]
        assert area(back) == pytest.approx(area(FEATURES), rel=1e-6)


def test_csv_points_round_trip():
    pts = [f for f in FEATURES if f["kind"] == "point"]
    back = geo.read_shapes("p.csv", geo.write_csv(pts))
    assert back[0]["coords"] == [77.1, 31.1, 12.5] and back[0]["name"] == "A & <B>"


def test_join_parts():
    pts = [(E0 + i * 10, N0 - 500 + 30 * math.sin(i / 3)) for i in range(61)]
    ll = np.c_[geo.to_lonlat(*zip(*pts), UTM)]
    parts = [ll[i:i + 3][::(-1 if i % 4 else 1)] for i in range(0, 60, 2)]
    parts = parts[::2] + parts[1::2] + [parts[0]]          # shuffled, some reversed, one repeated
    out = geo.join_parts(parts)
    assert len(out) == 1 and geo.Line(out[0]).length == pytest.approx(geo.Line(ll).length)


def test_other_projection_and_feet_free_grid():
    # the same plane stored in lat/long must give the same slope and volume
    lon, lat = geo.to_lonlat([E0 + 100], [N0 - 100], UTM)
    def z(x, y):
        e, n = geo.from_lonlat(x, y, UTM)
        return plane(e, n).reshape(np.shape(x))
    r = geo.read_raster(tif(z, crs="EPSG:4326", px=0.00002, e=lon[0], north=lat[0], n=400))
    g = geo.make_grid(r)
    assert np.nanmedian(geo.slope_degrees(g)) == pytest.approx(math.degrees(math.atan(math.hypot(.1, .05))), abs=0.05)


def test_sample_files_work():
    s = geo.sample_files()
    r = geo.read_raster(s["sample_terrain.tif"])
    fs = geo.read_shapes("sample_road.kml", s["sample_road.kml"])
    label, road = geo.lines_in(fs)[0]
    p = geo.profile(r, road, 20)
    assert np.isfinite(p["elevation"]).all() and road.length > 1500
    w = geo.Water(geo.make_grid(r, max_cells=150_000))
    assert w.crossings(road, 20_000)
    assert geo.cut_fill(r, geo.polygons_in(fs)[0][1])["cut"] > 0
    assert geo.compare(r, geo.read_raster(s["sample_terrain_new.tif"]), ignore=0.2)["lowered"] > 1000
