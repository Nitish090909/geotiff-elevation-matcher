"""Look and shared building blocks of the app."""
import hashlib
import html
import math

import folium
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from folium.plugins import Draw
from shapely.geometry import Polygon, box as shapely_box, shape
from streamlit_folium import st_folium

import geo

TERRAIN = ["#236441", "#78914b", "#beaa73", "#cdcdb9", "#fafaf5"]      # low to high ground
INDIA = (68.0, 8.0, 97.5, 35.5)                                      # west, south, east, north
GREEN, YELLOW, INK, BROWN, WATER, RED = "#0b5d3b", "#ffc400", "#16261d", "#8a4b1f", "#1f6fa8", "#c8281e"

# The look comes from the Indian highway: sign green, kilometre stones, a road-sign typeface.
# One text size (17 px) and bold everywhere; only the page title is larger.
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Overpass:wght@600;700;800&display=swap');
.stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea, .stApp button, .stApp small, .stApp td, .stApp th,
.stApp [data-baseweb] , .stApp [data-testid="stCaptionContainer"] p, .stApp h3, .stApp h4, .stApp summary, .stApp .fact {
  font-family: 'Overpass', 'Segoe UI', sans-serif; font-size: 17px; font-weight: 700; letter-spacing: 0; }
.stApp p, .stApp li { line-height: 1.5; max-width: 76ch; }
.stApp span[data-testid="stIconMaterial"] { font-family: 'Material Symbols Rounded'; font-weight: 400; font-size: 22px; }
.stApp [data-testid="stCaptionContainer"], .stApp [data-testid="stCaptionContainer"] p { color: #3f5347; opacity: 1; }
.stMainBlockContainer { max-width: 1240px; padding: 4.4rem 2rem 5rem; }
[data-testid="stHeader"] { background: #fff; }

/* page title */
.title { display: flex; gap: 18px; align-items: center; margin-bottom: 4px; }
.title h1 { font: 800 34px/1.15 'Overpass', 'Segoe UI', sans-serif; padding: 0; margin: 0; color: #16261d; letter-spacing: -.01em; }
.stone { flex: none; display: grid; place-items: end center; width: 46px; height: 56px; border: 2px solid #16261d;
  border-radius: 23px 23px 4px 4px; background: linear-gradient(#ffc400 0 38%, #fff 38%); font: 800 22px/30px 'Overpass', 'Segoe UI', sans-serif; color: #16261d; }
.stApp h3 { border-top: 2px solid #16261d; padding: 14px 0 4px; margin-top: 18px; }

/* buttons: one height, one size */
.stMain .stButton button, .stMain .stDownloadButton button, .stMain [data-testid="stFileUploaderDropzone"] button {
  min-height: 48px; border-radius: 6px; border: 2px solid #0b5d3b; color: #0b5d3b; background: #fff; padding: 8px 18px; }
.stMain .stButton button[kind="primary"], .stMain .stDownloadButton button[kind="primary"] { background: #0b5d3b; color: #fff; }
.stMain .stButton button:hover, .stMain .stDownloadButton button:hover { background: #e3f0e8; color: #0b5d3b; border-color: #0b5d3b; }
.stMain .stButton button[kind="primary"]:hover, .stMain .stDownloadButton button[kind="primary"]:hover { background: #08472d; color: #fff; }
.stApp button:focus-visible { outline: 3px solid #ffc400; outline-offset: 2px; }
.stApp [data-baseweb="select"] > div, .stApp [data-testid="stSelectbox"] [role="group"], .stApp [data-testid="stSelectbox"] div:has(> input), .stApp [data-testid="stNumberInputContainer"], .stApp [data-baseweb="input"] { min-height: 48px; }

.stApp [data-testid="stRadio"] label > div:first-child { box-shadow: 0 0 0 1.5px #6b7f73; border-radius: 50%; }

/* green road-sign menu */
[data-testid="stSidebar"] { background: #0b5d3b; }
[data-testid="stSidebar"] * { color: #fff; }
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 2px; }
[data-testid="stSidebar"] .stElementContainer, [data-testid="stSidebar"] .stButton { width: 100% !important; }
[data-testid="stSidebar"] .brand { font-size: 22px; font-weight: 800; line-height: 1.2; padding: 0 0 8px 8px; }
[data-testid="stSidebar"] .group { color: #ffdf70; padding: 16px 0 4px 8px; }
[data-testid="stSidebar"] .stButton button { justify-content: flex-start; width: 100%; min-height: 46px; padding: 3px 8px; gap: 12px;
  border: 2px solid transparent; border-radius: 6px; background: transparent; text-align: left; }
[data-testid="stSidebar"] .stButton button > div { justify-content: flex-start; }
[data-testid="stSidebar"] .stButton button:hover { border-color: #fff; }
[data-testid="stSidebar"] .stButton button[kind="primary"] { background: #fff; }
[data-testid="stSidebar"] .stButton button[kind="primary"] * { color: #0b5d3b; }
[data-testid="stSidebar"] .stButton button::before { flex: none; width: 30px; height: 36px; border-radius: 15px 15px 3px 3px; color: #16261d;
  background: linear-gradient(#ffc400 0 36%, #fff 36%); font: 800 17px/23px 'Overpass', 'Segoe UI', sans-serif; display: grid; place-items: end center; }
[data-testid="stSidebar"] .stButton button[kind="primary"]::before { box-shadow: 0 0 0 2px #16261d; }

/* result numbers and loaded files */
.facts { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); border: 2px solid #16261d; border-radius: 6px; overflow: hidden; margin: 4px 0 10px; }
.facts .fact { padding: 12px 16px; box-shadow: 0 0 0 1px #c5d3ca; background: #fff; }
.facts .fact span { display: block; color: #4c6155; }
.facts .fact b { font-weight: 800; color: #0b5d3b; }
.loaded { display: flex; align-items: center; gap: 12px; min-height: 48px; padding: 8px 16px; border-radius: 6px; background: #e3f0e8; overflow-wrap: anywhere; }
.loaded b { flex: none; display: grid; place-items: center; width: 24px; height: 24px; border-radius: 50%; background: #0b5d3b; color: #fff; }
.key { display: flex; flex-wrap: wrap; gap: 6px 20px; margin: 4px 0 8px; } .key i { display: inline-block; width: 18px; height: 18px; border-radius: 3px; margin-right: 8px; vertical-align: -3px; border: 1px solid #16261d; }
@media (max-width: 640px) { .stMainBlockContainer { padding: 4.4rem 1rem 4rem; } .title h1 { font-size: 27px; } }
"""


def style(numbers):
    stones = "".join(f'.st-key-nav_{n} button::before{{content:"{n}"}}' for n in numbers)
    st.html(f"<style>{CSS}{stones}.st-key-nav_0 button::before{{display:none!important}}</style>")


def open_at_top(number):
    """After a tool is chosen: start at the top of the page, and close the menu on a phone."""
    components.html(f"""<script>/* page {number} */
const d = window.parent.document, main = d.querySelector('[data-testid="stMain"]');
if (main) main.scrollTo(0, 0);
if (window.parent.innerWidth < 768) {{ const s = d.querySelector('[data-testid="stSidebar"]'), b = s && s.querySelector('[data-testid="stSidebarCollapseButton"] button');
  if (b && s.getBoundingClientRect().right > 50) b.click(); }}
</script>""", height=1)


def title(number, name, text):
    stone = f'<div class="stone" aria-hidden="true">{number}</div>' if number else ""
    st.html(f'<div class="title">{stone}<h1>{html.escape(name)}</h1></div>')
    st.write(text)


def step(n, text):
    st.subheader(f"Step {n}: {text}", anchor=False)


def facts(items):
    """Row of results, all in one size: [(label, value)]."""
    st.html('<div class="facts">' + "".join(f'<div class="fact"><span>{html.escape(a)}</span><b>{html.escape(str(b))}</b></div>' for a, b in items) + "</div>")


def key(items):
    st.html('<div class="key">' + "".join(f'<div class="fact"><i style="background:{c}"></i>{html.escape(t)}</div>' for c, t in items) + "</div>")


# ---------------------------------------------------------------- files: added once, used by every tool
KINDS = {"tif": ("Elevation TIFF", ["tif", "tiff"]), "tif2": ("Newer TIFF", ["tif", "tiff"]),
         "shapes": ("KML with your road, points or areas", ["kml", "kmz", "geojson", "json", "zip", "dxf"]),
         "csv": ("Survey points CSV", ["csv"])}


def files():
    return st.session_state.setdefault("files", {})


def keep_file(kind, name, data):
    files()[kind] = {"name": name, "data": data, "hash": hashlib.sha256(data).hexdigest()[:20]}


def need(kind, label=None, types=None, compact=False):
    """Upload box, or the file already added with a Change button. Returns the file or None."""
    default, allowed = KINDS.get(kind, (label, types))
    have = files().get(kind)
    if have:
        a, b = (st.container(), st.container()) if compact else st.columns([5, 1], vertical_alignment="center")
        size = len(have["data"])
        a.html(f'<div class="loaded fact"><b>✓</b>{html.escape(have["name"])} ({size / 1e6:.1f} MB)</div>' if size > 1e5 else
               f'<div class="loaded fact"><b>✓</b>{html.escape(have["name"])} ({max(1, round(size / 1e3))} KB)</div>')
        if b.button("Change", key=f"change_{kind}", width="stretch"):
            del files()[kind]
            st.session_state[f"up_{kind}"] = st.session_state.get(f"up_{kind}", 0) + 1
            st.rerun()
        return have
    up = st.file_uploader(label or default, type=types or allowed, key=f"upload_{kind}_{st.session_state.get(f'up_{kind}', 0)}",
                          label_visibility="collapsed" if compact else "visible")
    if up is not None:
        keep_file(kind, up.name, up.getvalue())
        st.rerun()
    return None


@st.cache_resource(show_spinner="Reading the TIFF…", max_entries=2)
def _raster(digest, _data):
    return geo.read_raster(_data)


def need_raster(kind="tif", label=None):
    """The TIFF ready to use: (raster, file) or stops the page with a clear message."""
    f = need(kind, label)
    if not f:
        st.stop()
    try:
        r = _raster(f["hash"], f["data"])
    except Exception as exc:
        st.error("This file could not be read as a TIFF. It may be damaged or another type of file. Press Change and add it again.")
        st.stop()
    if r["crs"] is None:
        st.error("This TIFF does not say where it is on Earth (no coordinate system). Export it again with its projection, then add it here.")
        st.stop()
    if not np.isfinite(r["data"]).any():
        st.error("This TIFF has no elevation values in its first band.")
        st.stop()
    return r, f


def plain(exc):
    """Our own messages are shown as they are; technical ones are replaced."""
    return str(exc) if type(exc) is ValueError and "codec" not in str(exc) else "It may be damaged, empty or another type of file. Press Change and add it again."


@st.cache_resource(show_spinner="Reading the file…", max_entries=3)
def _shapes(digest, name, epsg, _data):
    return geo.read_shapes(name, _data, epsg)


def read_shapes(f, epsg=None):
    return _shapes(f["hash"], f["name"], epsg, f["data"])


def need_shapes(kind="shapes", label=None, types=None, optional=False):
    f = need(kind, label, types)
    if not f:
        if optional:
            return None
        st.stop()
    return need_shapes_from(f, kind, optional)


def need_shapes_from(f, kind, optional=False):
    epsg = utm_choice(f"zone_{kind}") if f["name"].lower().endswith(".dxf") else None
    try:
        return read_shapes(f, epsg)
    except Exception as exc:
        if "latitude/longitude" in str(exc) and epsg is None:
            epsg = utm_choice(f"zone_{kind}")
            try:
                return read_shapes(f, epsg)
            except Exception as again:
                exc = again
        st.error(f"This file could not be used. {plain(exc)}")
        if optional:
            return None
        st.stop()


def likely_zone():
    """UTM zone of the files already added, or 46."""
    f = files().get("tif")
    try:
        box = geo.raster_info(_raster(f["hash"], f["data"]))[0] if f else known_place()
    except Exception:
        box = known_place()
    return 46 if box == INDIA else geo.utm_epsg((box[0] + box[2]) / 2, (box[1] + box[3]) / 2) % 100


def utm_choice(k):
    """UTM zone picker; returns an EPSG code."""
    a, b = st.columns(2)
    zone = a.number_input("UTM zone", 1, 60, likely_zone(), key=f"{k}_n", help="India uses zones 42 to 47. Check this number: a wrong zone puts the points in the wrong place.")
    south = b.selectbox("Half of the Earth", ["North", "South"], key=f"{k}_h") == "South"
    return (32700 if south else 32600) + int(zone)


# ---------------------------------------------------------------- maps
def base_map(view, street=False):
    w, s, e, n = view
    m = folium.Map([(s + n) / 2, (w + e) / 2], zoom_start=14, tiles=None, control_scale=True, prefer_canvas=True)
    if street:
        folium.TileLayer("OpenStreetMap", control=False, max_zoom=22, max_native_zoom=19).add_to(m)
    else:
        folium.TileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                         attr="Imagery © Esri, Maxar, Earthstar Geographics", control=False, max_zoom=22, max_native_zoom=18).add_to(m)
    m.fit_bounds([[s, w], [n, e]])
    return m


def add_picture(m, rgba, box):
    w, s, e, n = box
    folium.raster_layers.ImageOverlay(rgba, [[s, w], [n, e]], opacity=1).add_to(m)


def add_features(m, features, limit=70_000):
    """Draw shapes; returns False when some were left out to keep the map fast."""
    lines, used = [], 0
    for f in sorted((f for f in features if f["kind"] != "point"), key=lambda q: -q["width"]):
        used += len(geo.flat_coords(f))
        if used > limit:
            break
        kind = "LineString" if f["kind"] == "line" else "Polygon"
        lines.append({"type": "Feature", "properties": {"name": f["name"] or " ", "c": f["colour"], "w": f["width"], "o": 0 if f.get("hollow") else 0.2},
                      "geometry": {"type": kind, "coordinates": geo.map_coords(f, lambda c: [q[:2] for q in c])}})
    if lines:
        folium.GeoJson({"type": "FeatureCollection", "features": lines}, smooth_factor=0.5,
                       style_function=lambda f: {"color": f["properties"]["c"], "weight": f["properties"]["w"], "fillColor": f["properties"]["c"], "fillOpacity": f["properties"]["o"]},
                       tooltip=folium.GeoJsonTooltip(["name"], labels=False, style="font:700 15px Overpass,sans-serif")).add_to(m)
    points = [f for f in features if f["kind"] == "point"]
    for f in points[:: max(1, math.ceil(len(points) / 2500))]:
        folium.CircleMarker([f["coords"][1], f["coords"][0]], radius=5, color="#000", weight=1, fill=True, fill_opacity=1, fill_color=f["colour"],
                            tooltip=folium.Tooltip(html.escape(f["name"]), style="font:700 15px Overpass,sans-serif")).add_to(m)
    return used <= limit and len(points) <= 2500


def show_map(m, k, returned=(), height=540):
    return st_folium(m, width=None, height=height, returned_objects=list(returned), key=k) or {}


@st.cache_data(show_spinner=False, max_entries=4)
def height_picture(digest, _r, alpha=165):
    g = geo.make_grid(_r, max_cells=800_000)
    a, box = geo.lonlat_image(g, g.z, 900)
    lo, hi = np.nanpercentile(a, [2, 98])
    hi = hi if hi > lo else lo + 1
    return geo.colour(a, np.linspace(lo, hi, 5), TERRAIN, alpha), box


def _draw_map(k, view, tools, old, extra):
    m = base_map(view)
    for add in extra:
        add(m)
    if old:
        folium.GeoJson(old, style_function=lambda f: {"color": "#ffc400", "weight": 4, "fillOpacity": 0.12}).add_to(m)
    options = {t: False for t in ("polyline", "rectangle", "polygon", "circle", "marker", "circlemarker")} | {t: True for t in tools}
    Draw(export=False, draw_options=options, edit_options={"edit": False, "remove": False}).add_to(m)
    new = show_map(m, f"draw_{k}", ["last_active_drawing"]).get("last_active_drawing")
    if new and new != st.session_state.get(f"raw_{k}"):
        st.session_state[f"raw_{k}"] = new
        st.session_state[f"shape_{k}"] = new
        st.rerun()
    return st.session_state.get(f"shape_{k}")


def pick_area(k, raster=None, file=None, whole=True):
    """Let the user choose an area. Returns (polygon or None for the whole TIFF, signature); stops the page until chosen."""
    options = (["Whole TIFF"] if whole else []) + ["Draw on the map", "Use a shape from my KML"]
    how = st.radio("Area", options, horizontal=True, key=f"how_{k}")
    if how == "Whole TIFF":
        return None, "whole"
    if how == "Draw on the map":
        st.write("Press the square or the polygon button on the map, then draw your area.")
        extra = []
        if raster is not None:
            picture, box = height_picture(file["hash"], raster)
            extra = [lambda m: add_picture(m, picture, box)]
        else:
            box = known_place()
        drawn = _draw_map(k + (file or {}).get("hash", ""), box, ("rectangle", "polygon"), st.session_state.get(f"shape_{k}{(file or {}).get('hash', '')}"), extra)
        if not drawn or drawn["geometry"]["type"] != "Polygon":
            st.info("Draw an area to continue.")
            st.stop()
        poly = shape(drawn["geometry"]).buffer(0)
    else:
        areas = geo.polygons_in(need_shapes())
        if not areas:
            st.warning("This file has no closed shapes. Draw the area on the map instead.")
            st.stop()
        i = st.selectbox("Shape", range(len(areas)), format_func=lambda q: areas[q][0], key=f"poly_{k}")
        poly = areas[i][1]
    if poly.is_empty:
        st.warning("This shape has no area. Draw it again.")
        st.stop()
    return poly, poly.wkb_hex[:4000]


def pick_area_draw(k):
    """Draw an area without needing a TIFF."""
    f = files().get("tif")
    raster = _raster(f["hash"], f["data"]) if f else None
    raster = raster if raster and raster["crs"] else None
    st.write("Press the square or the polygon button on the map, then draw your area.")
    extra, box = [], known_place()
    if raster:
        picture, box = height_picture(f["hash"], raster)
        extra = [lambda m: add_picture(m, picture, box)]
    drawn = _draw_map(k, box, ("rectangle", "polygon"), st.session_state.get(f"shape_{k}"), extra)
    if not drawn:
        st.info("Draw an area to continue.")
        st.stop()
    return shape(drawn["geometry"]).buffer(0), str(drawn)


def known_place():
    """Where to open an empty map: the files already added, or India."""
    for kind in ("shapes", "csv"):
        f = files().get(kind)
        try:
            c = np.array([q[:2] for s in read_shapes(f) for q in geo.flat_coords(s)]) if f else []
        except Exception:
            continue
        if len(c):
            return float(c[:, 0].min()), float(c[:, 1].min()), float(c[:, 0].max()), float(c[:, 1].max())
    return INDIA


def pick_line(k, raster=None, file=None):
    """Let the user choose a road or line. Returns (Line, start chainage, signature, all shapes of the file); stops until chosen."""
    how = st.radio("Road or line", ["From my KML", "Draw on the map"], horizontal=True, key=f"how_{k}")
    start, shapes, back = 0.0, [], False
    if how == "From my KML":
        shapes = need_shapes()
        found = _ranked_lines(files()["shapes"]["hash"], shapes)
        if not found:
            st.warning("This file has no lines. Draw the road on the map instead.")
            st.stop()
        i = st.selectbox("Line", range(len(found)), format_func=lambda q: found[q][0], key=f"line_{k}_{files()['shapes']['hash']}")
        line, hint = found[i][1], found[i][2]
        tag = f"{k}_{files()['shapes']['hash']}_{i}"
        a, b = st.columns(2, vertical_alignment="bottom")
        start = a.number_input("Chainage at the start of the line (metres)", value=hint[2] if hint else 0.0, step=10.0, format="%.1f", key=f"start_{tag}")
        back = b.toggle("Start from the other end", value=bool(hint and hint[1]), key=f"back_{tag}")
        if hint:
            st.caption(f"Direction and start were read from {hint[0]} chainage labels beside this line. Change them if they are wrong.")
        if back:
            line = line.reverse()
    else:
        st.write("Press the line button on the map and click along the road. Click the last point twice to finish.")
        extra = []
        if raster is not None:
            picture, box = height_picture(file["hash"], raster)
            extra = [lambda m: add_picture(m, picture, box)]
        else:
            box = known_place()
        tag = k + (file or {}).get("hash", "")
        drawn = _draw_map(tag, box, ("polyline",), st.session_state.get(f"shape_{tag}"), extra)
        if not drawn or drawn["geometry"]["type"] != "LineString":
            st.info("Draw a line to continue.")
            st.stop()
        line = geo.Line(drawn["geometry"]["coordinates"])
        start = st.number_input("Chainage at the start of the line (metres)", value=0.0, step=10.0, format="%.1f", key=f"start_{k}")
    c = line.c
    return line, float(start), (round(line.length, 3), tuple(c[0]), tuple(c[-1]), len(c), start), shapes


@st.cache_resource(show_spinner="Finding the lines…", max_entries=3)
def _ranked_lines(digest, _shapes):
    """Lines of a file; the one with the most points beside it comes first."""
    points = [(f["name"], *f["coords"][:2]) for f in _shapes if f["kind"] == "point"]
    some = points[:: max(1, len(points) // 400)]
    found = [(label, line, geo.near_count(line, some)) for label, line in geo.lines_in(_shapes)]
    found.sort(key=lambda q: (-q[2], -q[1].length))
    return [(label, line, geo.match_chainage(line, points) if n > 2 and i < 5 else None) for i, (label, line, n) in enumerate(found)]


# ---------------------------------------------------------------- running and saving
def run(k, label, signature, work):
    """Big button; the result stays until the settings change."""
    if st.button(label, type="primary", key=f"go_{k}"):
        with st.spinner("Working…"):
            try:
                st.session_state[f"result_{k}"] = (signature, work())
            except ValueError as exc:
                st.session_state.pop(f"result_{k}", None)
                st.error(str(exc))
                st.stop()
    got = st.session_state.get(f"result_{k}")
    if got and got[0] == signature:
        return got[1]
    if got:
        st.info(f"You changed something. Press {label} again.")
    st.stop()


def save(items):
    """Equal download buttons: [(label, data, file name, mime)]."""
    for start in range(0, len(items), 3):
        row = items[start:start + 3]
        for col, (label, data, name, mime) in zip(st.columns(3), row):
            col.download_button(label, data, name, mime, type="primary", width="stretch", key=f"save_{name}_{label}", icon=":material/download:", on_click="ignore")


def save_shapes(k, result, features, base, formats=("KML", "DXF", "Shapefile", "GeoJSON", "CSV")):
    """Pick a format, then one download button. Files are made only when asked for."""
    names = {"KML": "KML (Google Earth)", "DXF": "DXF (AutoCAD)", "Shapefile": "Shapefile (GIS)", "GeoJSON": "GeoJSON", "CSV": "CSV (Excel)"}
    kind = st.radio("File type", formats, horizontal=True, format_func=names.get, key=f"type_{k}")
    made = result.setdefault("files", {})
    if kind not in made:
        with st.spinner("Preparing the file…"):
            made[kind] = geo.write_shapes(features, kind, base)
    data, name, mime = made[kind]
    st.download_button(f"Download {names[kind]}", data, name, mime, type="primary", key=f"save_{k}", icon=":material/download:", on_click="ignore")


def table(df, height=None, **kw):
    kw.setdefault("column_config", {c: st.column_config.NumberColumn(format="%.8f") for c in ("latitude", "longitude") if c in df and df[c].dtype.kind == "f"})
    st.dataframe(df, width="stretch", hide_index=True, **({"height": height} if height else {}), **kw)


def excel(sheets):
    import io
    from openpyxl.styles import Font, PatternFill
    from openpyxl.utils import get_column_letter
    buf = io.BytesIO()
    with pd.ExcelWriter(buffer := buf, engine="openpyxl") as w:
        for name, df in sheets.items():
            df.to_excel(w, sheet_name=name[:31], index=False)
            ws = w.sheets[name[:31]]
            ws.freeze_panes = "A2"
            for i, c in enumerate(ws[1], 1):
                c.font, c.fill = Font(bold=True, color="FFFFFF"), PatternFill("solid", fgColor="0B5D3B")
                ws.column_dimensions[get_column_letter(i)].width = min(40, max(12, len(str(c.value)) + 3))
    return buf.getvalue()


def chart(fig, height=420):
    fig.update_layout(height=height, margin=dict(l=90, r=20, t=40, b=70), font=dict(family="Overpass, Segoe UI, sans-serif", size=16, color=INK, weight=700),
                      plot_bgcolor="#fff", paper_bgcolor="#fff", legend=dict(orientation="h", y=1.08, x=0), hoverlabel=dict(font_size=16))
    if fig.data and fig.data[0].type == "surface":
        fig.update_layout(margin=dict(l=0, r=0, t=0, b=0))
    else:
        fig.update_xaxes(showgrid=True, gridcolor="#dde6e0", linecolor=INK, linewidth=2, ticks="outside", ticklen=6, automargin=True, title_standoff=14)
        fig.update_yaxes(showgrid=True, gridcolor="#dde6e0", linecolor=INK, linewidth=2, ticks="outside", ticklen=6, automargin=True, title_standoff=14, tickformat=",")
    st.plotly_chart(fig, width="stretch", theme=None, config={"displaylogo": False})
