"""The pages of the app. Every page has the same steps: add files, choose settings, get the result."""
import io
import json
import math
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from shapely.geometry import Polygon, box as shapely_box

import geo
import ui
import view_kml
from geo import feature
from ui import BROWN, GREEN, INK, RED, WATER, YELLOW, facts, run, save, save_shapes, step, table

_kml_map = components.declare_component("kml_map", path=os.path.join(os.path.dirname(os.path.abspath(__file__)), "kml_component"))
TIF, CSV, XLSX = "image/tiff", "text/csv", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


def num(v, digits=2, unit=""):
    return "no data" if v is None or not np.isfinite(v) else f"{round(v, digits) + 0.0:,.{digits}f}{' ' + unit if unit else ''}"


def csv_bytes(df):
    return df.to_csv(index=False).encode("utf-8-sig")


def stem(f):
    return f["name"].rsplit(".", 1)[0]


def ring_features(poly, name, folder, colour=GREEN, **props):
    parts = getattr(poly, "geoms", [poly])
    return [feature("poly", name, folder, [[list(q[:2]) for q in r.coords] for r in (p.exterior, *p.interiors)], colour, 2.5, **props) for p in parts]


def area_size(text, m2):
    return [(text, f"{m2:,.1f} m²"), ("In hectares", f"{m2 / 1e4:,.4f} ha"), ("In acres", f"{m2 / 4046.8564224:,.4f} acres")]


# ================================================================ maps
@st.cache_data(show_spinner=False, max_entries=2)
def _viewer(digest, _data, name):
    if name.lower().rsplit(".", 1)[-1] not in ("kml", "kmz"):
        _data = geo.write_kml(geo.read_shapes(name, _data), name)
    shapes = view_kml.kml_to_geojson(_data)
    lon, lat = view_kml.get_lookat(_data)
    return view_kml.build_html(shapes, name, lon, lat), view_kml.summarize(shapes)


def kml_viewer():
    step(1, "Add your KML")
    f = ui.need("shapes")
    if not f:
        st.stop()
    with st.spinner("Opening the map. Large files can take a minute…"):
        try:
            page, n = _viewer(f["hash"], f["data"], f["name"])
        except Exception as exc:
            st.error(f"This file could not be opened. {ui.plain(exc)}")
            st.stop()
    step(2, "Use the map")
    st.write("Everything is in the panel on the left of the map: find points by distance, measure, contour lines, layers and downloads.")
    _kml_map(html=page, height=780, key=f"kml_map_{f['hash']}", default=None)
    facts([("Areas", f"{n['polygons']:,}"), ("Lines", f"{n['linestrings']:,}"), ("Points", f"{n['point']:,}")])
    save([("Download as web page", page.encode("utf-8"), f"{stem(f)}_map.html", "text/html")])


def tiff_viewer():
    step(1, "Add your TIFF")
    r, f = ui.need_raster()
    box, pixel = geo.raster_info(r)
    z = r["data"]
    step(2, "Look at it")
    facts([("Lowest", num(np.nanmin(z), 2, "m")), ("Highest", num(np.nanmax(z), 2, "m")), ("Pixel size", f"{pixel[0]:.2f} × {pixel[1]:.2f} m"),
           ("Latitude", f"{box[1]:.5f} to {box[3]:.5f}"), ("Longitude", f"{box[0]:.5f} to {box[2]:.5f}"), ("Pixels", f"{r['width']:,} × {r['height']:,}")])
    view = st.radio("View", ["On the map", "Heights", "3D", "Globe", "TIFF details"], horizontal=True, key="tiff_view")
    points = []
    if view in ("On the map", "3D", "Globe"):
        if st.toggle("Show my KML or survey points", key="tiff_points"):
            which = st.radio("File", ["KML", "CSV"], horizontal=True, key="tiff_points_kind")
            points = ui.need_shapes("shapes" if which == "KML" else "csv", optional=True) or []
    if view == "On the map":
        a, b = st.columns(2)
        street = a.radio("Background", ["Satellite", "Street map"], horizontal=True) == "Street map"
        see = b.slider("How strong the TIFF colours are", 0, 100, 65, 5, format="%d%%")
        m = ui.base_map(box, street)
        if see:
            ui.add_picture(m, *ui.height_picture(f["hash"], r, int(see * 2.55)))
        ui.add_features(m, points)
        ui.show_map(m, "tiff_map")
    elif view == "Heights":
        s = max(1, math.ceil(max(z.shape) / 1000))
        fig = go.Figure(go.Heatmap(z=z[::s, ::s], x=np.arange(0, z.shape[1], s), y=np.arange(0, z.shape[0], s), colorscale=ui.TERRAIN, colorbar=dict(title="Height (m)"),
                                   hovertemplate="Column %{x}<br>Row %{y}<br>Height %{z:.2f} m<extra></extra>"))
        fig.update_yaxes(autorange="reversed", title="Row", scaleanchor="x")
        fig.update_xaxes(title="Column", constrain="domain")
        ui.chart(fig, 640)
    elif view == "3D":
        lift = st.slider("Make hills look taller", 1.0, 5.0, 1.0, 0.5, format="%.1f×")
        g = geo.make_grid(r, max_cells=60_000)
        x, y = g.xy(np.arange(g.z.shape[0]), 0)[1], None
        cols, rows = g.xy(0, np.arange(g.z.shape[1]))[0], x
        fig = go.Figure(go.Surface(x=cols - cols[0], y=rows - rows[-1], z=g.z, colorscale=ui.TERRAIN, colorbar=dict(title="Height (m)"),
                                   hovertemplate="East %{x:.0f} m<br>North %{y:.0f} m<br>Height %{z:.2f} m<extra></extra>"))
        for q in [p for p in points if p["kind"] != "poly"][:300]:
            c = np.array([v[:2] for v in geo.flat_coords(q)])
            h = geo.sample(r, c[:, 0], c[:, 1])
            px, py = geo.from_lonlat(c[:, 0], c[:, 1], geo.epsg_crs(g.epsg))
            fig.add_trace(go.Scatter3d(x=px - cols[0], y=py - rows[-1], z=h + 1, mode="markers" if q["kind"] == "point" else "lines", name=q["name"] or "Line",
                                       marker=dict(size=4, color=YELLOW, line=dict(width=1, color="#000")), line=dict(width=6, color=RED), showlegend=False))
        east, north, tall = np.ptp(cols), np.ptp(rows), float(np.nanmax(g.z) - np.nanmin(g.z)) or 1
        big = max(east, north)
        fig.update_layout(scene=dict(xaxis_title="East (m)", yaxis_title="North (m)", zaxis_title="Height (m)", aspectmode="manual",
                                     aspectratio=dict(x=1.6 * east / big, y=1.6 * north / big, z=max(0.02, 1.6 * tall / big * lift)), camera=dict(eye=dict(x=1.35, y=-1.6, z=1.0))))
        ui.chart(fig, 680)
        st.caption("Drag to turn, scroll to zoom. At 1.0× the hills have their true shape.")
    elif view == "Globe":
        _globe(box, points)
    else:
        info = {"File": f["name"], "Coordinate system": r["crs"], "Bands": r["count"], "Number type": r["dtype"], "No-data value": r["nodata"],
                "Resolution in the file": r["resolution"], "Edges in the file": r["bounds"], "Unit written in the file": (r["units"] or ["not given"])[0] or "not given",
                "Scale": r["scale"], "Offset": r["offset"], "Pixels with a height": f"{int(np.isfinite(z).sum()):,}",
                "Average height": num(float(np.nanmean(z)), 3), "Middle height": num(float(np.nanmedian(z)), 3), **r["tags"]}
        table(pd.DataFrame([{"Property": k, "Value": str(v)} for k, v in info.items()]))


def _globe(box, shapes):
    fs = [{"type": "Feature", "properties": {"t": q["name"], "c": q["colour"]}, "geometry": {"type": "Point", "coordinates": q["coords"][:2]}} for q in shapes if q["kind"] == "point"][:1500]
    fs += [{"type": "Feature", "properties": {"t": "", "c": q["colour"]}, "geometry": {"type": "LineString", "coordinates": [v[:2] for v in q["coords"]]}} for q in shapes if q["kind"] == "line"][:500]
    js = json.dumps({"box": box, "shapes": {"type": "FeatureCollection", "features": fs}}).replace("</", "<\\/")
    page = """<!DOCTYPE html><html><head><meta charset="utf-8"><link href="https://unpkg.com/maplibre-gl@5.24.2/dist/maplibre-gl.css" rel="stylesheet">
<style>html,body,#map{margin:0;height:100%;background:#0b1a2b}</style><script src="https://unpkg.com/maplibre-gl@5.24.2/dist/maplibre-gl.js"></script></head><body><div id="map"></div><script>
const D=""" + js + """,[w,s,e,n]=D.box,ring=[[w,s],[e,s],[e,n],[w,n],[w,s]];
const map=new maplibregl.Map({container:'map',center:[(w+e)/2,15],zoom:1.6,maxPitch:80,style:{version:8,projection:{type:'globe'},glyphs:'https://protomaps.github.io/basemaps-assets/fonts/{fontstack}/{range}.pbf',
 sources:{sat:{type:'raster',tileSize:256,maxzoom:18,attribution:'Imagery © Esri, Maxar, Earthstar Geographics',tiles:['https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}']},
  dem:{type:'raster-dem',encoding:'terrarium',tileSize:256,maxzoom:14,tiles:['https://elevation-tiles-prod.s3.amazonaws.com/terrarium/{z}/{x}/{y}.png']},
  box:{type:'geojson',data:{type:'Feature',properties:{},geometry:{type:'LineString',coordinates:ring}}},shapes:{type:'geojson',data:D.shapes}},
 layers:[{id:'sat',type:'raster',source:'sat'},{id:'box',type:'line',source:'box',paint:{'line-color':'#ffc400','line-width':4}},
  {id:'line',type:'line',source:'shapes',filter:['==',['geometry-type'],'LineString'],paint:{'line-color':['get','c'],'line-width':4}},
  {id:'pt',type:'circle',source:'shapes',filter:['==',['geometry-type'],'Point'],paint:{'circle-radius':5,'circle-color':'#ffeb3b','circle-stroke-color':'#000','circle-stroke-width':1}},
  {id:'txt',type:'symbol',source:'shapes',filter:['==',['geometry-type'],'Point'],layout:{'text-field':['get','t'],'text-font':['Noto Sans Medium'],'text-size':14,'text-offset':[0,1],'text-anchor':'top'},paint:{'text-color':'#fff','text-halo-color':'#000','text-halo-width':1.5}}]}});
map.addControl(new maplibregl.NavigationControl({visualizePitch:true}));map.addControl(new maplibregl.FullscreenControl());
map.once('load',()=>setTimeout(()=>{const c=map.cameraForBounds([[w,s],[e,n]],{padding:60});const view={center:c.center,zoom:c.zoom-.3,pitch:50,bearing:20};map.flyTo({...view,duration:4000});
 map.once('moveend',()=>{map.setTerrain({source:'dem',exaggeration:1});map.once('idle',()=>map.easeTo({...view,duration:800}))})},1200));
</script></body></html>"""
    _kml_map(html=page, height=680, key=f"globe_{hash(page)}", default=None)
    st.caption("The yellow frame is your TIFF. Scroll out to see the whole Earth. Hold the right mouse button and drag to tilt. The hills here come from public data, not from your TIFF.")


# ================================================================ survey
def read_points_csv(raw):
    """Read a CSV twice: with numbers for the calculation, and as plain text so the user's own values are saved unchanged."""
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError("Unknown text encoding. Save the file as CSV UTF-8.")
    first = text.lstrip().split("\n", 1)[0]
    sep = max([",", ";", "\t"], key=first.count)
    typed = pd.read_csv(io.StringIO(text), sep=sep, decimal="," if sep == ";" else ".")
    plain = pd.read_csv(io.StringIO(text), sep=sep, dtype=str, keep_default_na=False)
    if len(typed) != len(plain) or not isinstance(typed.index, pd.RangeIndex):
        raise ValueError("Some rows have more values than there are column names.")
    if typed.empty:
        raise ValueError("The CSV has no rows.")
    plain.columns = typed.columns
    return typed, plain


def free_name(name, columns):
    taken, out, n = {str(c).strip().lower() for c in columns}, name, 2
    while out.lower() in taken:
        out, n = f"{name}_{n}", n + 1
    return out


def need_csv(names_a, names_b, label_a, label_b):
    f = ui.need("csv")
    if not f:
        st.stop()
    try:
        typed, plain = read_points_csv(f["data"])
    except Exception as exc:
        st.error(f"This CSV could not be read. {ui.plain(exc)}")
        st.stop()
    cols = list(typed.columns)
    a, b = st.columns(2)
    at = lambda names, other: cols.index(geo.find_column(cols, names)) if geo.find_column(cols, names) in cols else min(other, len(cols) - 1)
    ca = a.selectbox(label_a, cols, index=at(names_a, 0), key=f"ca_{label_a}_{f['hash']}")
    cb = b.selectbox(label_b, cols, index=at(names_b, 1), key=f"cb_{label_b}_{f['hash']}")
    if ca == cb:
        st.warning(f"Choose two different columns for {label_a.lower()} and {label_b.lower()}.")
        st.stop()
    return f, typed, plain, pd.to_numeric(typed[ca], errors="coerce").to_numpy(float), pd.to_numeric(typed[cb], errors="coerce").to_numpy(float), (ca, cb)


def csv_elevation():
    step(1, "Add your files")
    r, f = ui.need_raster()
    c, typed, plain, lat, lon, cols = need_csv(geo.LAT_NAMES, geo.LON_NAMES, "Latitude column", "Longitude column")
    box, pixel = geo.raster_info(r)
    count = lambda x, y: int(((x >= box[0]) & (x <= box[2]) & (y >= box[1]) & (y <= box[3])).sum())
    if not count(lon, lat):
        if count(lat, lon):
            st.warning("Latitude and longitude look swapped. Exchange the two columns above.")
        elif np.isfinite(lat).any() and np.isfinite(lon).any():
            st.warning(f"None of your points are inside the TIFF. Your CSV covers latitude {np.nanmin(lat):.5f} to {np.nanmax(lat):.5f} and longitude {np.nanmin(lon):.5f} to "
                       f"{np.nanmax(lon):.5f}. The TIFF covers latitude {box[1]:.5f} to {box[3]:.5f} and longitude {box[0]:.5f} to {box[2]:.5f}.")
        else:
            st.warning("These columns do not hold decimal degrees such as 31.10480 and 77.17340.")
    step(2, "Get the elevations")

    def work():
        z = geo.sample(r, lon, lat)
        bad = ~(np.isfinite(lon) & np.isfinite(lat) & (np.abs(lat) <= 90) & (np.abs(lon) <= 180))
        x, y = np.full(lon.shape, np.nan), np.full(lon.shape, np.nan)
        if (~bad).any():
            x[~bad], y[~bad] = geo.from_lonlat(lon[~bad], lat[~bad], r["crs"])
        col, row = ~r["transform"] @ (x, y)
        inside = (col >= 0) & (col < r["width"]) & (row >= 0) & (row < r["height"])
        out = plain.copy()
        name = free_name("elevation_tiff" if any("elev" in str(q).lower() for q in cols_all) else "elevation", out.columns)
        out[name] = np.round(z, 3)
        status = free_name("elevation_status", out.columns)
        out[status] = np.select([bad, ~inside, np.isfinite(z)], ["bad or missing lat/long", "outside TIFF", "matched"], "no data in TIFF")
        old = geo.find_column(typed.columns, ["elevation_m", "elevation", "elev", "altitude", "height"])
        gap = np.abs(z - pd.to_numeric(typed[old], errors="coerce").to_numpy(float)) if old is not None else np.array([np.nan])
        return {"table": out, "z": z, "name": name, "status": status, "old": old, "gap": gap[np.isfinite(gap)]}
    cols_all = list(plain.columns)
    got = run("csv", "Get elevation for every point", (f["hash"], c["hash"], cols), work)
    out, good = got["table"], got["table"][got["status"]] == "matched"
    step(3, "Download your updated CSV")
    items = [("Points in your CSV", f"{len(out):,}"), ("Elevation found", f"{int(good.sum()):,}"), ("Not found", f"{int((~good).sum()):,}")]
    if len(got["gap"]):
        items += [(f"Average difference from {got['old']}", num(got["gap"].mean(), 3, "m")), ("Largest difference", num(got["gap"].max(), 3, "m"))]
    facts(items)
    st.write(f"Your own columns are unchanged. New columns: {got['name']} and {got['status']}. To save only some points, tick their rows first.")
    pick = st.dataframe(out, width="stretch", height=380, hide_index=True, on_select="rerun", selection_mode="multi-row", key=f"pick_{c['hash']}_{f['hash']}")
    rows = sorted(pick.selection.rows)
    part = out.iloc[rows] if rows else out
    st.download_button(f"Download updated CSV ({len(part):,} {'picked' if rows else 'points'})", csv_bytes(part), f"{stem(c)}_{'picked' if rows else 'with'}_elevation.csv",
                       CSV, type="primary", key="save_csv", icon=":material/download:", on_click="ignore")
    st.caption(f"Heights come from the TIFF ({pixel[0]:.2f} m pixels) and can only be as accurate as the TIFF.")
    shown = [i for i in (rows or range(len(out))) if np.isfinite(lat[i]) and np.isfinite(lon[i]) and abs(lat[i]) <= 90 and abs(lon[i]) <= 180]
    if shown:
        ui.key([("#ffeb3b", "Elevation found"), ("#e53935", "Outside the TIFF or no data")])
        fs = [feature("point", f"Row {i + 1}: " + (f"{got['z'][i]:.3f} m" if good.iloc[i] else out[got["status"]].iloc[i]), "", [lon[i], lat[i]], "#ffeb3b" if good.iloc[i] else "#e53935") for i in shown]
        near = [i for i in shown if good.iloc[i]] or shown
        pad = 0.0004
        m = ui.base_map((lon[near].min() - pad, lat[near].min() - pad, lon[near].max() + pad, lat[near].max() + pad))
        ui.add_picture(m, *ui.height_picture(f["hash"], r))
        ui.add_features(m, fs)
        ui.show_map(m, "csv_map")


def tiff_to_csv():
    step(1, "Add your TIFF")
    r, f = ui.need_raster()
    _, pixel = geo.raster_info(r)
    step(2, "Choose the area")
    how = st.radio("Where", ["Choose an area", "Around my survey points"], horizontal=True, key="t2c_where")
    if how == "Around my survey points":
        pts = [q["coords"] for q in ui.need_shapes("csv") if q["kind"] == "point"]
        pad = st.number_input("Extra space around the points (metres)", 0.0, 10_000.0, 10.0, 5.0)
        a = np.array([q[:2] for q in pts])
        dy = pad / 110800
        dx = dy / math.cos(math.radians(a[:, 1].mean()))
        poly = shapely_box(a[:, 0].min() - dx, a[:, 1].min() - dy, a[:, 0].max() + dx, a[:, 1].max() + dy)
    else:
        poly, _ = ui.pick_area("t2c", r, f)
        poly = poly or shapely_box(*geo.raster_info(r)[0])
    pixels = geo.pixel_count(r, poly)
    if not pixels:
        st.warning("This area is outside the TIFF.")
        st.stop()
    least = max(1, math.ceil(math.sqrt(pixels / 1_000_000)))
    every = int(st.number_input("Take one point every how many pixels?", least, None, max(least, math.ceil(math.sqrt(pixels / 200_000))), key=f"t2c_step_{pixels}"))
    st.caption(f"One point about every {pixel[0] * every:.2f} m, about {pixels / every ** 2:,.0f} rows. The limit is 1,000,000 rows, because Excel cannot open more.")
    lon, lat, z = run("t2c", "Make the CSV", (f["hash"], poly.wkb_hex[:4000], every), lambda: geo.area_points(r, poly, every))
    step(3, "Download")
    facts([("Points", f"{len(z):,}"), ("Lowest", num(z.min(), 2, "m")), ("Highest", num(z.max(), 2, "m"))])
    df = pd.DataFrame({"latitude": lat, "longitude": lon, "elevation": z})
    save([("Download CSV", csv_bytes(df), f"{stem(f)}_points.csv", CSV)])
    table(df.head(500), 320)


def survey_lines():
    step(1, "Add your files")
    r, f = ui.need_raster()
    shapes = ui.need_shapes()
    pairs = geo.survey_pairs(shapes)
    if not pairs:
        st.warning("No survey lines found. In the KML, each folder needs one point named Start and one point named End.")
        st.stop()
    step(2, "Choose the detail")
    n = int(st.number_input("Points along each line", 10, 2000, 150, 10))

    def work():
        out = {}
        for name, line in pairs:
            s = np.linspace(0, line.length, n)
            lon, lat = line.at(s)
            out[name if name not in out else f"{name} ({len(out) + 1})"] = pd.DataFrame({"distance_m": s.round(3), "latitude": lat.round(8), "longitude": lon.round(8), "elevation": geo.sample(r, lon, lat).round(3)})
        return out
    got = run("pairs", "Make the profiles", (f["hash"], ui.files()["shapes"]["hash"], n), work)
    step(3, "See and download")
    pick = st.selectbox("Survey line", list(got))
    d = got[pick]
    fig = go.Figure(go.Scatter(x=d["distance_m"], y=d["elevation"], mode="lines", line=dict(color=BROWN, width=3), hovertemplate="%{x:.1f} m<br>Height %{y:.2f} m<extra></extra>"))
    fig.update_layout(xaxis_title="Distance (m)", yaxis_title="Height (m)")
    ui.chart(fig)
    total = pd.DataFrame([{"survey": k, "length_m": round(v["distance_m"].iloc[-1], 2), "start_elevation": v["elevation"].iloc[0], "end_elevation": v["elevation"].iloc[-1],
                           "lowest": v["elevation"].min(), "highest": v["elevation"].max()} for k, v in got.items()])
    table(total)
    full = pd.concat([v.assign(survey=k) for k, v in got.items()])[["survey", "distance_m", "latitude", "longitude", "elevation"]]
    save([("Download CSV", csv_bytes(full), "survey_lines.csv", CSV), ("Download Excel", ui.excel({"Lines": total, "Points": full}), "survey_lines.xlsx", XLSX)])
    m = ui.base_map((full["longitude"].min() - .001, full["latitude"].min() - .001, full["longitude"].max() + .001, full["latitude"].max() + .001))
    ui.add_picture(m, *ui.height_picture(f["hash"], r))
    ui.add_features(m, [feature("line", k, "", v.iloc[[0, -1]][["longitude", "latitude"]].values.tolist(), RED, 4) for k, v in got.items()])
    ui.show_map(m, "pairs_map")


# ================================================================ road
def view_of(lon, lat, pad=0.0008):
    return float(np.min(lon)) - pad, float(np.min(lat)) - pad, float(np.max(lon)) + pad, float(np.max(lat)) + pad


def road_profile():
    step(1, "Add your TIFF")
    r, f = ui.need_raster()
    step(2, "Choose the road")
    line, start, sign, _ = ui.pick_line("profile", r, f)
    a, b = st.columns(2)
    every = a.number_input("Read the height every (metres)", 0.5, 1000.0, 10.0, 5.0)
    steep = b.number_input("Mark slopes steeper than (%)", 0.5, 100.0, 7.0, 0.5)
    p = run("profile", "Make the profile", (f["hash"], sign, every), lambda: geo.profile(r, line, every, start))
    step(3, "See and download")
    s = geo.profile_summary(p)
    facts([("Length", geo.distance_text(line.length)), ("Start height", num(p["elevation"][0], 2, "m")), ("End height", num(p["elevation"][-1], 2, "m")),
           ("Total climb", num(s["rise"], 1, "m")), ("Total fall", num(s["fall"], 1, "m")), ("Steepest slope", num(s["max_grade"], 1, "%"))])
    if s["missing"]:
        st.warning(f"{s['missing']:,} of {len(p['elevation']):,} points have no height because the road leaves the TIFF there.")
    names = [geo.chainage_name(round(v, 2)) for v in p["chainage"]]
    fig = go.Figure(go.Scatter(x=p["chainage"], y=p["elevation"], mode="lines", name="Ground", line=dict(color=BROWN, width=3), customdata=np.c_[names, np.round(np.nan_to_num(p["grade"]), 2)],
                               hovertemplate="Chainage %{customdata[0]}<br>Height %{y:.2f} m<br>Slope %{customdata[1]}%<extra></extra>"))
    hard = np.abs(np.nan_to_num(p["grade"])) > steep
    if hard.any():
        xs, ys = [], []
        for i in np.flatnonzero(hard):
            xs += [p["chainage"][i - 1], p["chainage"][i], None]
            ys += [p["elevation"][i - 1], p["elevation"][i], None]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name=f"Steeper than {steep:g}%", line=dict(color=RED, width=5), hoverinfo="skip"))
    fig.update_layout(xaxis_title="Chainage (m)", yaxis_title="Height (m)", xaxis_tickformat=",.0f", yaxis_tickformat=",.0f")
    ui.chart(fig, 460)
    df = pd.DataFrame({"chainage_m": p["chainage"].round(3), "chainage": names, "latitude": p["lat"].round(8), "longitude": p["lon"].round(8), "elevation": p["elevation"].round(3), "slope_percent": p["grade"].round(2)})
    fs = [feature("point", f"{n}", "Profile points", [a_, b_, *([round(float(z), 3)] if np.isfinite(z) else [])], "#ffeb3b") for n, a_, b_, z in zip(names, p["lon"], p["lat"], p["elevation"])]
    save([("Download CSV", csv_bytes(df), "road_profile.csv", CSV), ("Download Excel", ui.excel({"Profile": df}), "road_profile.xlsx", XLSX),
          ("Download KML", geo.write_kml(fs, "Road profile"), "road_profile.kml", "application/vnd.google-earth.kml+xml")])
    table(df, 320)


def chainage_points():
    step(1, "Choose the road")
    line, start, sign, _ = ui.pick_line("chainage")
    step(2, "Choose the spacing")
    a, b = st.columns(2)
    every = a.number_input("One point every (metres)", 1.0, 10_000.0, 100.0, 10.0)
    look = b.selectbox("How to write the number", ["0+100", "100.000"])
    ends = st.toggle("Also mark the start and the end of the road", value=True)
    r = f = None
    if st.toggle("Add the height of each point from my TIFF", value="tif" in ui.files()):
        r, f = ui.need_raster()

    def work():
        s = geo.stations(line, every, start, ends)
        lon, lat = line.at(s)
        z = geo.sample(r, lon, lat) if r else np.full(len(s), np.nan)
        e, n = geo.from_lonlat(lon, lat, geo.epsg_crs(epsg := geo.utm_epsg(lon.mean(), lat.mean())))
        names = [geo.chainage_name(round(v, 3), look) for v in s + start]
        fs = [feature("point", n_, "Chainage", [round(a_, 8), round(b_, 8), *([round(float(h), 3)] if np.isfinite(h) else [])], "#ffeb3b", chainage_m=round(float(v), 3))
              for n_, a_, b_, h, v in zip(names, lon, lat, z, s + start)]
        df = pd.DataFrame({"chainage": names, "chainage_m": (s + start).round(3), "latitude": lat.round(8), "longitude": lon.round(8), f"easting_utm{epsg % 100}": e.round(3), f"northing_utm{epsg % 100}": n.round(3)})
        if r:
            df.insert(4, "elevation", z.round(3))
        return {"fs": fs, "df": df}
    got = run("chainage", "Make the points", (sign, every, look, ends, f and f["hash"]), work)
    step(3, "See and download")
    df = got["df"]
    facts([("Road length", geo.distance_text(line.length)), ("Points", f"{len(df):,}"), ("First", df["chainage"].iloc[0]), ("Last", df["chainage"].iloc[-1])])
    road = feature("line", "Road", "Road", line.c.tolist(), RED, 4)
    with_line = st.toggle("Put the road line in the file too", value=True)
    tag = "fs_line" if with_line else "fs_only"
    save_shapes("chainage" + tag, got.setdefault(tag, {}), got["fs"] + ([road] if with_line else []), "chainage_points", ("KML", "DXF", "Shapefile", "GeoJSON"))
    save([("Download CSV", csv_bytes(df), "chainage_points.csv", CSV), ("Download Excel", ui.excel({"Chainage": df}), "chainage_points.xlsx", XLSX)])
    m = ui.base_map(view_of(line.c[:, 0], line.c[:, 1]))
    ui.add_features(m, [road] + got["fs"])
    ui.show_map(m, "chainage_map")
    table(df, 320)


def sections():
    step(1, "Add your TIFF")
    r, f = ui.need_raster()
    step(2, "Choose the road and the size")
    line, start, sign, _ = ui.pick_line("cross", r, f)
    a, b, c = st.columns(3)
    every = a.number_input("One section every (metres)", 1.0, 10_000.0, 50.0, 10.0)
    half = b.number_input("Width on each side (metres)", 1.0, 2000.0, 25.0, 5.0)
    gap = c.number_input("Point every (metres)", 0.1, 100.0, 1.0, 0.5)
    got = run("cross", "Make the cross-sections", (f["hash"], sign, every, half, gap), lambda: {"c": geo.cross_sections(r, line, every, half, gap, start)})
    x = got["c"]
    names = [geo.chainage_name(round(v, 2)) for v in x["chainage"]]
    step(3, "See and download")
    i = st.select_slider("Chainage", range(len(names)), format_func=lambda q: names[q], key=f"cross_{len(names)}") if len(names) > 1 else 0
    z = x["elevation"][i]
    fig = go.Figure(go.Scatter(x=x["offset"], y=z, mode="lines", line=dict(color=BROWN, width=3), fill="tozeroy", fillcolor="rgba(138,75,31,.14)", hovertemplate="%{x:.1f} m from the centre<br>Height %{y:.2f} m<extra></extra>"))
    if np.isfinite(z).any():
        lo, hi = np.nanmin(z), np.nanmax(z)
        fig.update_yaxes(range=[lo - max(1, (hi - lo) * .15), hi + max(1, (hi - lo) * .15)])
    fig.add_vline(x=0, line=dict(color=RED, width=2, dash="dash"), annotation_text="Road centre")
    fig.update_layout(xaxis_title="Left side (m)        Right side (m)", yaxis_title="Height (m)")
    ui.chart(fig)
    centre = len(x["offset"]) // 2
    facts([("Chainage", names[i]), ("Height at the centre", num(z[centre], 2, "m")), ("Left edge", num(z[0], 2, "m")), ("Right edge", num(z[-1], 2, "m")), ("Sections", f"{len(names):,}")])
    st.caption("Left and right are as seen when you travel towards higher chainage.")
    if "long" not in got:
        n = len(x["offset"])
        got["long"] = pd.DataFrame({"chainage_m": np.repeat(x["chainage"].round(3), n), "chainage": np.repeat(names, n), "offset_m": np.tile(x["offset"].round(3), len(names)),
                                    "latitude": x["lat"].ravel().round(8), "longitude": x["lon"].ravel().round(8), "elevation": x["elevation"].ravel().round(3)})
        got["fs"] = [feature("line", nm, "Cross-sections", [[round(lo_, 8), round(la, 8), *([round(float(h), 3)] if np.isfinite(h) else [0])] for lo_, la, h in zip(x["lon"][k], x["lat"][k], x["elevation"][k])], WATER, 2) for k, nm in enumerate(names)]
        wide = pd.DataFrame(x["elevation"].round(3), columns=[f"{o:g}" for o in x["offset"]])
        wide.insert(0, "chainage", names)
        got["files"] = [("Download CSV", csv_bytes(got["long"]), "cross_sections.csv", CSV), ("Download KML", geo.write_kml(got["fs"], "Cross-sections"), "cross_sections.kml", "application/vnd.google-earth.kml+xml")]
        if wide.shape[1] < 16000:
            got["files"].insert(1, ("Download Excel", ui.excel({"Heights": wide}), "cross_sections.xlsx", XLSX))
    save(got["files"])
    m = ui.base_map(view_of(x["lon"], x["lat"]))
    ui.add_features(m, [feature("line", "Road", "", line.c.tolist(), RED, 4), feature("line", names[i], "", np.c_[x["lon"][i], x["lat"][i]].tolist(), YELLOW, 6)] + got["fs"])
    ui.show_map(m, "cross_map")


# ================================================================ terrain
def contours():
    step(1, "Add your TIFF")
    r, f = ui.need_raster()
    step(2, "Choose the area and spacing")
    poly, sign = ui.pick_area("contour", r, f)
    span = float(np.nanmax(r["data"]) - np.nanmin(r["data"]))
    a, b = st.columns(2)
    gap = a.number_input("One line every (metres of height)", 0.1, 1000.0, float(geo.nice_interval(span)), 0.5, key=f"gap_{f['hash']}")
    soft = b.selectbox("Smoothness", ["Smooth", "Very smooth", "Exact (rough)"])
    st.caption("Every fifth line is thicker. Smooth removes the small jagged steps of the pixels.")

    def work():
        g = geo.clip_grid(geo.make_grid(r, poly.bounds if poly is not None else None), poly)
        fs = geo.contours(g, gap, {"Smooth": 1.5, "Very smooth": 4, "Exact (rough)": 0}[soft])
        if not fs:
            raise ValueError("No contour lines at this spacing. Choose a smaller spacing.")
        return {"fs": fs, "cell": g.cell, "box": geo.raster_info(r)[0] if poly is None else poly.bounds}
    got = run("contour", "Make contour lines", (f["hash"], sign, gap, soft), work)
    step(3, "See and download")
    fs, h = got["fs"], [q["props"]["elevation"] for q in got["fs"]]
    facts([("Lines", f"{len(fs):,}"), ("Lowest line", f"{min(h):g} m"), ("Highest line", f"{max(h):g} m"), ("Detail", f"{got['cell']:.2f} m")])
    save_shapes("contour", got, fs, f"contours_{gap:g}m")
    m = ui.base_map(got["box"])
    if not ui.add_features(m, fs):
        st.caption("The map leaves out some of the lines to stay fast. Your download has all of them.")
    ui.show_map(m, "contour_map")


def slope():
    step(1, "Add your TIFF")
    r, f = ui.need_raster()
    step(2, "Choose the area and the map")
    poly, sign = ui.pick_area("slope", r, f)
    kind = st.radio("Map", ["Slope (how steep)", "Hillshade (light and shadow)"], horizontal=True)
    steep = kind.startswith("Slope")

    def work():
        g = geo.clip_grid(geo.make_grid(r, poly.bounds if poly is not None else None, 2_000_000), poly)
        v = geo.slope_degrees(g) if steep else geo.hillshade(g)
        if not np.isfinite(v).any():
            raise ValueError("This area is too small. It must be at least three pixels wide.")
        a, box = geo.lonlat_image(g, v)
        rgba = geo.slope_picture(a) if steep else geo.colour(a, [0, 255], ["#000000", "#ffffff"], 235)
        ok = v[np.isfinite(v)]
        part = [float(((ok >= lo) & (ok < hi)).mean() * 100) for lo, hi, _ in geo.SLOPE_CLASSES]
        return {"rgba": rgba, "box": box, "tif": geo.write_tif(g, v, {"unit": "degrees" if steep else "0-255"}), "kmz": geo.write_kmz_image(rgba, box, kind), "part": part,
                "mean": float(ok.mean()), "max": float(ok.max()), "area": ok.size * g.cell_area, "cell": g.cell}
    got = run("slope", "Make the map", (f["hash"], sign, kind), work)
    step(3, "See and download")
    if steep:
        facts([("Average slope", f"{got['mean']:.1f}°"), ("Steepest", f"{got['max']:.1f}°"), ("Steeper than 35°", f"{sum(got['part'][4:]):.1f}% of the area"), ("Detail", f"{got['cell']:.2f} m")])
        ui.key([(c, f"{lo}° to {hi}°" if hi < 90 else f"Over {lo}°") for lo, hi, c in geo.SLOPE_CLASSES])
    name = "slope" if steep else "hillshade"
    save([("Download TIFF", got["tif"], f"{name}.tif", TIF), ("Download for Google Earth", got["kmz"], f"{name}.kmz", "application/vnd.google-earth.kmz")])
    m = ui.base_map(got["box"])
    ui.add_picture(m, got["rgba"], got["box"])
    ui.show_map(m, "slope_map")
    if steep:
        table(pd.DataFrame([{"Slope": f"{lo}° to {hi}°" if hi < 90 else f"Over {lo}°", "Slope in %": f"{math.tan(math.radians(lo)) * 100:.0f}% to {math.tan(math.radians(hi)) * 100:.0f}%" if hi < 90 else "Over 100%",
                             "Share of the area": f"{p:.1f}%", "Hectares": round(got["area"] * p / 1e6, 3)} for (lo, hi, _), p in zip(geo.SLOPE_CLASSES, got["part"])]))


def volume():
    step(1, "Add your TIFF")
    r, f = ui.need_raster()
    step(2, "Choose the area and the level")
    poly, sign = ui.pick_area("volume", r, f, whole=False)
    how = st.radio("Finished level", ["Balance cut and fill", "I know the level"], horizontal=True)
    level = None
    if how == "I know the level":
        z = geo.sample(r, [poly.centroid.x], [poly.centroid.y])[0]
        level = st.number_input("Level (metres)", value=float(round(z, 1)) if np.isfinite(z) else 0.0, step=0.5, format="%.2f")
    got = run("volume", "Calculate the volume", (f["hash"], sign, level), lambda: geo.cut_fill(r, poly, level))
    step(3, "See and download")
    facts([("Cut (dig out)", num(got["cut"], 1, "m³")), ("Fill (bring in)", num(got["fill"], 1, "m³")), ("Cut minus fill", num(got["cut"] - got["fill"], 1, "m³")),
           ("Finished level", num(got["level"], 2, "m")), ("Area", num(got["area"], 1, "m²")), ("Ground now", f"{got['low']:.2f} to {got['high']:.2f} m")])
    if got["covered"] < 0.995:
        st.warning(f"The TIFF has heights for only {got['covered'] * 100:.0f}% of this area. The volume counts only that part.")
    ui.key([(RED, "Cut"), (WATER, "Fill")])
    if "rgba" not in got:
        a, box = geo.lonlat_image(got["grid"], got["difference"])
        top = float(np.nanmax(np.abs(a))) or 1
        got["rgba"], got["box"] = geo.colour(a, [-top, 0, top], [WATER, "#ffffff", RED], 205), box
        got["tif"] = geo.write_tif(got["grid"], got["difference"], {"meaning": "ground minus finished level, metres"})
    report = pd.DataFrame([{"finished_level_m": round(got["level"], 3), "area_m2": round(got["area"], 2), "cut_m3": round(got["cut"], 2), "fill_m3": round(got["fill"], 2), "net_m3": round(got["cut"] - got["fill"], 2),
                            "lowest_ground_m": round(got["low"], 3), "highest_ground_m": round(got["high"], 3), "covered_percent": round(got["covered"] * 100, 1)}])
    save([("Download report (CSV)", csv_bytes(report), "cut_fill.csv", CSV), ("Download cut and fill TIFF", got["tif"], "cut_fill.tif", TIF),
          ("Download the area (KML)", geo.write_kml(ring_features(poly, "Cut and fill area", "Area"), "Cut and fill"), "cut_fill_area.kml", "application/vnd.google-earth.kml+xml")])
    m = ui.base_map(got["box"])
    ui.add_picture(m, got["rgba"], got["box"])
    ui.add_features(m, [q | {"width": 3, "hollow": True} for q in ring_features(poly, "Area", "", YELLOW)])
    ui.show_map(m, "volume_map")
    st.caption("Volumes have vertical sides and do not include side slopes, or the extra space loose soil takes.")


def area_tool():
    step(1, "Choose the shape")
    how = st.radio("Shape", ["Draw on the map", "All shapes in my KML"], horizontal=True)
    if how == "All shapes in my KML":
        areas = geo.polygons_in(ui.need_shapes())
        if not areas:
            st.warning("This file has no closed shapes. Draw the area on the map instead.")
            st.stop()
    else:
        f = ui.files().get("tif")
        poly, _ = ui.pick_area_draw("area")
        areas = [("Drawn area", poly)]
    step(2, "Read and download")
    rows, fs = [], []
    for name, p in areas[:3000]:
        m2, edge = geo.ground_area(p)
        rows.append({"name": name, "area_m2": round(m2, 2), "hectares": round(m2 / 1e4, 5), "acres": round(m2 / 4046.8564224, 5), "perimeter_m": round(edge, 2)})
        fs += ring_features(p, f"{name}: {m2:,.1f} m²", "Areas", area_m2=round(m2, 2), perimeter_m=round(edge, 2))
    df = pd.DataFrame(rows)
    facts(area_size("Area" if len(df) == 1 else "All areas together", df["area_m2"].sum()) + [("Perimeter" if len(df) == 1 else "All perimeters together", num(df["perimeter_m"].sum(), 2, "m"))])
    if len(df) > 1:
        table(df)
    save([("Download CSV", csv_bytes(df), "areas.csv", CSV), ("Download KML", geo.write_kml(fs, "Areas"), "areas.kml", "application/vnd.google-earth.kml+xml")])
    if how != "Draw on the map":
        b = np.array([p.bounds for _, p in areas])
        m = ui.base_map((b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()))
        ui.add_features(m, [q | {"colour": YELLOW, "width": 3} for q in fs])
        ui.show_map(m, "area_map")


def compare():
    step(1, "Add two TIFFs of the same place")
    st.write("Older TIFF")
    old, fo = ui.need_raster("tif", "Older TIFF")
    st.write("Newer TIFF")
    new, fn = ui.need_raster("tif2")
    step(2, "Choose the area")
    poly, sign = ui.pick_area("compare", old, fo)
    ignore = st.number_input("Ignore changes smaller than (metres)", 0.0, 100.0, 0.2, 0.1, help="Two surveys never match exactly. Small differences are usually measuring noise.")

    def work():
        got = geo.compare(old, new, poly, ignore)
        a, box = geo.lonlat_image(got["grid"], got["grid"].z)
        top = max(ignore * 2, float(np.nanpercentile(np.abs(a), 99.5)), 1e-6)
        rgba = geo.colour(a, [-top, 0, top], [RED, "#ffffff", WATER], 215)
        rgba[np.abs(np.nan_to_num(a)) <= ignore, 3] = 40
        return got | {"rgba": rgba, "box": box, "tif": geo.write_tif(got["grid"], got["grid"].z, {"meaning": "new minus old height, metres"})}
    got = run("compare", "Compare", (fo["hash"], fn["hash"], sign, ignore), work)
    step(3, "See and download")
    facts([("Ground went up", num(got["raised"], 1, "m³")), ("Ground went down", num(got["lowered"], 1, "m³")), ("Largest rise", num(max(0, got["high"]), 2, "m")),
           ("Largest drop", num(max(0, -got["low"]), 2, "m")), ("Average change", num(got["mean"], 3, "m")), ("Area that changed", f"{got['changed'] * 100:.1f}%")])
    if abs(got["mean"]) > max(0.5, 2 * ignore) and got["changed"] > 0.8:
        st.warning("Almost the whole area changed by a similar amount. The two TIFFs may use different height references, so check that before using these numbers.")
    ui.key([(WATER, "Higher now"), (RED, "Lower now")])
    report = pd.DataFrame([{"older": fo["name"], "newer": fn["name"], "ignored_below_m": ignore, "raised_m3": round(got["raised"], 2), "lowered_m3": round(got["lowered"], 2), "mean_change_m": round(got["mean"], 4),
                            "largest_rise_m": round(max(0, got["high"]), 3), "largest_drop_m": round(max(0, -got["low"]), 3), "compared_area_m2": round(got["area"], 1)}])
    save([("Download change TIFF", got["tif"], "height_change.tif", TIF), ("Download for Google Earth", geo.write_kmz_image(got["rgba"], got["box"], "Height change"), "height_change.kmz", "application/vnd.google-earth.kmz"),
          ("Download report (CSV)", csv_bytes(report), "height_change.csv", CSV)])
    m = ui.base_map(got["box"])
    ui.add_picture(m, got["rgba"], got["box"])
    ui.show_map(m, "compare_map")


def water():
    step(1, "Add your TIFF")
    r, f = ui.need_raster()
    step(2, "Choose the area")
    poly, sign = ui.pick_area("water", r, f)
    size = geo.ground_area(poly if poly is not None else shapely_box(*geo.raster_info(r)[0]))[0] / 1e4
    nice = float(f"{max(size / 100, 0.01):.1g}")
    least = st.number_input("Show a stream when at least this much land drains into it (hectares)", 0.001, 100_000.0, nice, max(0.001, nice / 2), format="%.3f", key=f"least_{round(size, 3)}")
    line = None
    if st.toggle("Find where my road crosses the streams (for culverts)"):
        line, start, lsign, _ = ui.pick_line("water_road", r, f)
        sign = (sign, lsign)

    def work():
        g = geo.clip_grid(geo.make_grid(r, poly.bounds if poly is not None else None, 250_000), poly)
        w = geo.Water(g)
        fs = w.stream_features(least * 1e4)
        if not fs:
            raise ValueError("No streams at this size. Enter a smaller number of hectares.")
        cross = []
        for s, lon, lat, area in (w.crossings(line, least * 1e4) if line else []):
            cross.append({"chainage": geo.chainage_name(round(s + start, 1)), "chainage_m": round(s + start, 1), "latitude": round(lat, 7), "longitude": round(lon, 7), "drains_hectares": round(area / 1e4, 3)})
        return {"w": w, "fs": fs, "cross": pd.DataFrame(cross), "cell": g.cell, "box": poly.bounds if poly is not None else geo.raster_info(r)[0]}
    got = run("water", "Find the streams", (f["hash"], str(sign), least), work)
    step(3, "See and download")
    top = max(q["props"]["area_ha"] for q in got["fs"])
    facts([("Stream pieces", f"{len(got['fs']):,}"), ("Largest flow", f"{top:,.2f} ha")] + ([("Road crossings", f"{len(got['cross']):,}")] if line else []) + [("Detail", f"{got['cell']:.2f} m")])
    st.write("Click a stream on the map to see all the land that drains to that place.")
    click = st.session_state.get("water_click")
    basin = None
    if click and click[0] == str(sign) + f["hash"]:
        try:
            basin = got["w"].catchment(*click[1])
        except ValueError as exc:
            st.warning(str(exc))
    fs = list(got["fs"])
    if line:
        fs.append(feature("line", "Road", "Road", line.c.tolist(), RED, 4))
        fs += [feature("point", f"{q.chainage}: {q.drains_hectares:g} ha", "Road crossings", [q.longitude, q.latitude], "#ffeb3b", drains_ha=q.drains_hectares) for q in got["cross"].itertuples()]
    if basin:
        fs += ring_features(basin["polygon"], f"Catchment: {basin['area'] / 1e4:,.3f} ha", "Catchment", "#8e24aa", area_ha=round(basin["area"] / 1e4, 4))
        fs.append(feature("point", "Outlet", "Catchment", [basin["lon"], basin["lat"]], "#ffffff"))
    m = ui.base_map(got["box"])
    ui.add_features(m, fs)
    seen = ui.show_map(m, "water_map", ["last_clicked"]).get("last_clicked")
    if seen:
        new = (str(sign) + f["hash"], (seen["lng"], seen["lat"]))
        if new != click:
            st.session_state["water_click"] = new
            st.rerun()
    if basin:
        facts(area_size("Catchment area", basin["area"]))
        if basin["cut_off"]:
            st.warning("This catchment touches the edge of your area, so the real one may be larger.")
    if line:
        if got["cross"].empty:
            st.info("The road does not cross any stream of this size.")
        else:
            st.write("Road crossings")
            table(got["cross"])
            save([("Download crossings (CSV)", csv_bytes(got["cross"]), "road_crossings.csv", CSV)])
    save_shapes(f"water_{click}", got.setdefault(f"files_{click}", {}), fs, "water_flow", ("KML", "DXF", "Shapefile", "GeoJSON"))
    st.caption("This shows where water runs on the surface of the TIFF. It does not know about existing culverts, drains or the amount of rain.")


# ================================================================ convert
def convert_files():
    step(1, "Add the file")
    f = ui.need("convert", "KML, KMZ, GeoJSON, CSV, DXF, or a Shapefile in a ZIP", ["kml", "kmz", "geojson", "json", "csv", "dxf", "zip"])
    if not f:
        st.stop()
    shapes = ui.need_shapes_from(f, "convert")
    n = {k: sum(q["kind"] == k for q in shapes) for k in ("point", "line", "poly")}
    facts([("Points", f"{n['point']:,}"), ("Lines", f"{n['line']:,}"), ("Areas", f"{n['poly']:,}"), ("Layers", f"{len({q['folder'] for q in shapes}):,}")])
    step(2, "Choose the new type and download")
    save_shapes("convert" + f["hash"], st.session_state.setdefault("convert_made", {}).setdefault(f["hash"], {}), shapes, stem(f))
    st.caption("DXF is written in UTM metres. All other types use latitude and longitude. A CSV can only hold points, so lines and areas become lists of points.")
    c = np.array([q[:2] for s in shapes for q in geo.flat_coords(s)])
    m = ui.base_map(view_of(c[:, 0], c[:, 1]))
    ui.add_features(m, shapes)
    ui.show_map(m, "convert_map")


def convert_coords():
    step(1, "Choose the direction")
    to_utm = st.radio("Direction", ["Latitude and longitude to UTM", "UTM to latitude and longitude"], horizontal=True).startswith("Lat")
    epsg = None
    if not to_utm:
        epsg = ui.utm_choice("coords")
    elif not st.toggle("Find the UTM zone for me", value=True):
        epsg = ui.utm_choice("coords")
    what = st.radio("Convert", ["One point", "A whole CSV"], horizontal=True)
    step(2, "Enter the point" if what == "One point" else "Add the CSV")
    if what == "One point":
        a, b = st.columns(2)
        if to_utm:
            lat = a.number_input("Latitude", -84.0, 84.0, 31.1048, format="%.8f", step=0.0001)
            lon = b.number_input("Longitude", -180.0, 180.0, 77.1734, format="%.8f", step=0.0001)
            code = epsg or geo.utm_epsg(lon, lat)
            x, y = geo.from_lonlat([lon], [lat], geo.epsg_crs(code))
            facts([("Easting", f"{x[0]:,.3f} m"), ("Northing", f"{y[0]:,.3f} m"), ("UTM zone", zone_name(code))])
        else:
            x = a.number_input("Easting (metres)", value=707282.029, format="%.3f", step=1.0)
            y = b.number_input("Northing (metres)", value=3443248.095, format="%.3f", step=1.0)
            lon, lat = geo.to_lonlat([x], [y], geo.epsg_crs(epsg))
            if not np.isfinite(lat[0]):
                st.warning("These numbers are not a valid UTM position.")
                st.stop()
            facts([("Latitude", f"{lat[0]:.8f}"), ("Longitude", f"{lon[0]:.8f}"), ("UTM zone", zone_name(epsg))])
        return
    if to_utm:
        f, _, plain, lat, lon, _ = need_csv(geo.LAT_NAMES, geo.LON_NAMES, "Latitude column", "Longitude column")
        ok = np.isfinite(lat) & np.isfinite(lon) & (np.abs(lat) <= 84) & (np.abs(lon) <= 180)
    else:
        f, _, plain, x, y, _ = need_csv(["easting_m", "easting", "east", "utm_e", "x"], ["northing_m", "northing", "north", "utm_n", "y"], "Easting column", "Northing column")
        ok = np.isfinite(x) & np.isfinite(y)
    if not ok.any():
        st.warning("These columns have no usable numbers.")
        st.stop()
    u, v = np.full(ok.shape, np.nan), np.full(ok.shape, np.nan)
    out = plain.copy()
    if to_utm:
        code = epsg or geo.utm_epsg(float(np.median(lon[ok])), float(np.median(lat[ok])))
        u[ok], v[ok] = geo.from_lonlat(lon[ok], lat[ok], geo.epsg_crs(code))
        names, digits = ("easting", "northing"), 3
    else:
        code = epsg
        v[ok], u[ok] = geo.to_lonlat(x[ok], y[ok], geo.epsg_crs(code))
        names, digits = ("latitude", "longitude"), 8
    good = np.isfinite(u) & np.isfinite(v)
    for n, q in zip(names, (u, v)):
        out[free_name(n, out.columns)] = np.where(good, np.round(q, digits), np.nan)
    if to_utm:
        out[free_name("utm_zone", out.columns)] = zone_name(code)
    step(3, "Download")
    facts([("Rows", f"{len(out):,}"), ("Converted", f"{int(good.sum()):,}"), ("UTM zone", zone_name(code))])
    save([("Download CSV", csv_bytes(out), f"{stem(f)}_{'utm' if to_utm else 'latlong'}.csv", CSV)])
    table(out.head(500), 340)


def zone_name(code):
    return f"{code % 100}{'N' if code < 32700 else 'S'}"


def cut_tiff():
    step(1, "Add your TIFF")
    r, f = ui.need_raster()
    step(2, "Choose the part to keep")
    poly, sign = ui.pick_area("cut", r, f, whole=False)
    exact = st.toggle("Keep only what is inside the shape (off: keep the full rectangle around it)", value=True)
    data, size = run("cut", "Cut the TIFF", (f["hash"], sign, exact), lambda: geo.cut_tif(f["data"], poly, exact))
    step(3, "Download")
    facts([("New size", f"{size[0]:,} × {size[1]:,} pixels"), ("File size", f"{len(data) / 1e6:.2f} MB" if len(data) > 1e5 else f"{len(data) / 1e3:.0f} KB"), ("Before", f"{len(f['data']) / 1e6:.2f} MB")])
    save([("Download TIFF", data, f"{stem(f)}_part.tif", TIF)])
    st.caption("The pixels are copied exactly. Nothing is resampled.")
    if st.button("Use this part in the other tools"):
        ui.keep_file("tif", f"{stem(f)}_part.tif", data)
        st.rerun()


# ================================================================ list of tools
GROUPS = [
    ("Maps", [("KML map", "See your KML on satellite pictures, measure along the road and find points by distance.", kml_viewer),
              ("TIFF map and 3D", "See your elevation TIFF on the map, in 3D and on a globe.", tiff_viewer)]),
    ("Survey", [("Elevation for my CSV", "Add the TIFF height to every survey point in your CSV.", csv_elevation),
                ("CSV from my TIFF", "Get latitude, longitude and height for any area.", tiff_to_csv),
                ("Survey line profiles", "Height profiles between the Start and End points in your KML.", survey_lines)]),
    ("Road", [("Road profile", "Height and slope along your road, by chainage.", road_profile),
              ("Chainage points", "Numbered points along your road, every 20, 50 or 100 metres.", chainage_points),
              ("Cross-sections", "The shape of the ground across your road at each chainage.", sections)]),
    ("Terrain", [("Contour lines", "Contour lines from your own TIFF, for Google Earth or AutoCAD.", contours),
                 ("Slope and hillshade", "See steep ground in colour, or the hills in light and shadow.", slope),
                 ("Cut and fill volume", "How much earth to dig out or bring in to level an area.", volume),
                 ("Area and perimeter", "Measure any shape in square metres, hectares and acres.", area_tool),
                 ("Compare two TIFFs", "Where the ground went up or down between two surveys.", compare),
                 ("Water flow", "Streams, the land that drains to them, and where your road needs culverts.", water)]),
    ("Convert", [("Convert files", "Change between KML, DXF, Shapefile, GeoJSON and CSV.", convert_files),
                 ("Convert coordinates", "Latitude and longitude to UTM and back.", convert_coords),
                 ("Cut a TIFF", "Save only the part of a TIFF that you need.", cut_tiff)]),
]
TOOLS = [t for _, items in GROUPS for t in items]


def home(open_tool):
    ui.title(None, "Survey and road tools", "Add your files here once, then open any tool. Your files stay ready until you close this page.")
    a, b, c = st.columns(3)
    with a:
        st.write("Elevation TIFF")
        ui.need("tif", compact=True)
    with b:
        st.write("KML with your road or points")
        ui.need("shapes", compact=True)
    with c:
        st.write("Survey points CSV")
        ui.need("csv", compact=True)
    if not ui.files():
        x, y = st.columns([1, 2], vertical_alignment="center")
        if x.button("Try with sample files", type="primary", width="stretch", key="sample"):
            s = geo.sample_files()
            for kind, name in (("tif", "sample_terrain.tif"), ("tif2", "sample_terrain_new.tif"), ("shapes", "sample_road.kml"), ("csv", "sample_points.csv")):
                ui.keep_file(kind, name, s[name])
            st.rerun()
        y.write("No files with you? Try every tool with a made-up hill and road.")
    n = 0
    for group, items in GROUPS:
        st.subheader(group, anchor=False)
        cols = st.columns(3)
        for i, (name, text, _) in enumerate(items):
            n += 1
            with cols[i % 3]:
                if st.button(name, key=f"card_{n}", width="stretch"):
                    open_tool(n)
                st.write(text)
