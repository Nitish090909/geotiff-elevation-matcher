"""
Open a KML/KMZ file and view it on a satellite map in your browser.

Usage:
    python view_kml.py                 # opens doc.kml next to this script
    python view_kml.py path\to\file.kml
    python view_kml.py file.kmz --rebuild   # force re-conversion

The KML is converted once to GeoJSON (cached in ./kml_viewer/), then a small
local web server is started and the map opens in your default browser.
Press Ctrl+C in the terminal to stop.

Also used as a module by the Streamlit app (app.py):
    geojson = kml_to_geojson(kml_bytes)
    html = build_html(geojson, title)          # self-contained page, data embedded
"""
import argparse
import base64
import gzip
import html as html_lib
import http.server
import io
import re
import json
import os
import socketserver
import sys
import threading
import webbrowser
import xml.etree.ElementTree as ET
import zipfile
from functools import partial

NS = "{http://www.opengis.net/kml/2.2}"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "kml_viewer")


def kml_color(c, default="#ff3333"):
    """KML colors are aabbggrr -> return (#rrggbb, opacity)."""
    c = (c or "").strip()
    if len(c) != 8:
        return default, 1.0
    a, b, g, r = c[0:2], c[2:4], c[4:6], c[6:8]
    return f"#{r}{g}{b}", round(int(a, 16) / 255, 2)


def parse_coords(text, keep_z=False):
    pts = []
    for tok in (text or "").split():
        parts = tok.split(",")
        if len(parts) >= 2:
            pts.append([round(float(parts[0]), 7), round(float(parts[1]), 7)])
            if keep_z and len(parts) > 2 and parts[2]:
                pts[-1].append(float(parts[2]))
    return pts


def open_kml(src):
    """src: file path or raw bytes of a .kml / .kmz file. Returns a binary file object."""
    if isinstance(src, (bytes, bytearray)):
        f = io.BytesIO(src)
        is_zip = bytes(src[:2]) == b"PK"
    else:
        f = open(src, "rb")
        is_zip = f.read(2) == b"PK"
        f.seek(0)
    if is_zip:  # KMZ = zipped KML
        z = zipfile.ZipFile(f)
        name = next((n for n in z.namelist() if n.lower().endswith(".kml")), None)
        if name is None:
            raise ValueError("KMZ archive does not contain a .kml file")
        return z.open(name)
    return f


def read_styles(path):
    """First pass: collect shared <Style id=...> line/poly colors."""
    styles = {}
    with open_kml(path) as f:
        for _, el in ET.iterparse(f, events=("end",)):
            if el.tag == NS + "Style" and el.get("id"):
                styles["#" + el.get("id")] = style_of(el)
            elif el.tag == NS + "Placemark":
                el.clear()
    return styles


def style_of(st):
    s = {}
    ls = st.find(NS + "LineStyle")
    if ls is not None:
        s["line"], _ = kml_color(ls.findtext(NS + "color"))
        s["width"] = float(ls.findtext(NS + "width") or 1.5)
    ps = st.find(NS + "PolyStyle")
    if ps is not None:
        s["fill"], s["fillOpacity"] = kml_color(ps.findtext(NS + "color"))
        s["outline"] = (ps.findtext(NS + "outline") or "1").strip() != "0"
    return s


def kml_to_geojson(path, keep_z=False):
    """Convert a KML/KMZ (path or bytes) into a GeoJSON FeatureCollection dict.
    One feature per placemark and geometry kind (poly / line / point)."""
    styles = read_styles(path)
    features = []
    folder_stack = []
    with open_kml(path) as f:
        for ev, el in ET.iterparse(f, events=("start", "end")):
            tag = el.tag
            if ev == "start":
                if tag == NS + "Folder":
                    folder_stack.append(None)
                continue
            if tag == NS + "name" and folder_stack and folder_stack[-1] is None:
                # first <name> closed inside a folder = folder name
                folder_stack[-1] = el.text or ""
            elif tag == NS + "Folder":
                folder_stack.pop()
                el.clear()
            elif tag == NS + "Placemark":
                name = el.findtext(NS + "name") or ""
                st = dict(styles.get((el.findtext(NS + "styleUrl") or "").strip(), {}))
                inline = el.find(NS + "Style")
                if inline is not None:
                    st.update(style_of(inline))
                folder = " / ".join(x for x in folder_stack if x)
                desc = el.findtext(NS + "description") or ""

                polys, lines, points = [], [], []
                for g in el.iter():
                    if g.tag == NS + "Polygon":
                        rings = []
                        ob = g.find(f"{NS}outerBoundaryIs/{NS}LinearRing/{NS}coordinates")
                        if ob is not None:
                            rings.append(parse_coords(ob.text, keep_z))
                        for ib in g.findall(f"{NS}innerBoundaryIs/{NS}LinearRing/{NS}coordinates"):
                            rings.append(parse_coords(ib.text, keep_z))
                        if rings and len(rings[0]) >= 3:
                            polys.append(rings)
                    elif g.tag == NS + "LineString":
                        c = parse_coords(g.findtext(NS + "coordinates"), keep_z)
                        if len(c) >= 2:
                            lines.append(c)
                    elif g.tag == NS + "Point":
                        c = parse_coords(g.findtext(NS + "coordinates"), keep_z)
                        if c:
                            points.append(c[0])

                props = {"name": name, "folder": folder, "description": desc,
                         "line": st.get("line") or st.get("fill") or "#ff3333",
                         "width": st.get("width", 1.5),
                         "fill": st.get("fill") or st.get("line") or "#ff3333",
                         "fillOpacity": st.get("fillOpacity", 0.6)}
                if polys:
                    features.append({"type": "Feature", "properties": {**props, "kind": "poly"},
                                     "geometry": {"type": "MultiPolygon", "coordinates": polys}})
                if lines:
                    features.append({"type": "Feature", "properties": {**props, "kind": "line"},
                                     "geometry": {"type": "MultiLineString", "coordinates": lines}})
                for p in points:
                    features.append({"type": "Feature", "properties": {**props, "kind": "point"},
                                     "geometry": {"type": "Point", "coordinates": p}})
                el.clear()
    if not features:
        raise ValueError("No Point, LineString or Polygon geometry found in this KML")
    return {"type": "FeatureCollection", "features": features}


def summarize(geojson):
    """Counts of placemark layers and individual geometries."""
    out = {"poly": 0, "line": 0, "point": 0, "polygons": 0, "linestrings": 0}
    for f in geojson["features"]:
        k = f["properties"]["kind"]
        out[k] += 1
        if k == "poly":
            out["polygons"] += len(f["geometry"]["coordinates"])
        elif k == "line":
            out["linestrings"] += len(f["geometry"]["coordinates"])
    return out


def convert(path, out_path):
    print(f"Converting {path} (this can take a minute for big files) ...")
    geojson = kml_to_geojson(path)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(geojson, f, separators=(",", ":"))
    print(f"Wrote {len(geojson['features'])} features -> {out_path} "
          f"({os.path.getsize(out_path) / 1e6:.1f} MB)")


HTML = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>__TITLE__</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<link href="https://unpkg.com/maplibre-gl@4.7.1/dist/maplibre-gl.css" rel="stylesheet">
<script src="https://unpkg.com/maplibre-gl@4.7.1/dist/maplibre-gl.js"></script>
<script src="https://unpkg.com/maplibre-contour@0.1.0/dist/index.min.js"></script>
<link href="https://fonts.googleapis.com/css2?family=Overpass:wght@600;700;800&display=swap" rel="stylesheet">
<style>
  html,body,#map{margin:0;height:100%}
  body,button,input,select,#map,.maplibregl-popup-content{font:700 17px/1.4 Overpass,'Segoe UI',sans-serif;color:#16261d}
  #panel{position:absolute;top:10px;left:10px;z-index:2;background:#fff;border:2px solid #16261d;border-radius:8px;max-height:calc(100% - 64px);overflow:auto;
         width:min(380px,calc(100vw - 20px));box-sizing:border-box}
  #ptop{position:sticky;top:0;z-index:1;display:flex;gap:10px;align-items:center;justify-content:space-between;background:#0b5d3b;color:#fff;padding:8px 8px 8px 14px}
  #ptop span{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
  #panel.shut{width:auto} #panel.shut details,#panel.shut #ptop span{display:none} #panel.shut #ptop{padding:0} #panel.shut #ptop .btn{border:0}
  #panel details{border-top:2px solid #16261d} #panel #ptop + details{border-top:0} #panel details > div{padding:2px 14px 14px}
  #panel summary{display:flex;align-items:center;justify-content:space-between;cursor:pointer;min-height:48px;padding:0 14px}
  #panel summary::-webkit-details-marker{display:none} #panel summary::after{content:'+';font-size:24px;color:#0b5d3b} #panel details[open] summary::after{content:'−'}
  #panel label{display:block;margin:8px 0;cursor:pointer;overflow-wrap:anywhere} #panel small{font-size:inherit;color:#4c6155}
  #panel .f{display:grid;gap:4px} .row{display:flex;flex-wrap:wrap;gap:8px;margin:8px 0;align-items:center}
  #panel select,#panel input[type=search],#panel input[type=number]{min-height:44px;box-sizing:border-box;width:100%;min-width:0;padding:4px 10px;border:1px solid #8aa094;border-radius:6px;background:#eef4ef}
  #panel .row select{width:auto} #panel .row input[type=search]{flex:1 1 120px}
  input[type=checkbox],input[type=radio]{width:20px;height:20px;margin:0 8px 0 0;vertical-align:-4px;accent-color:#0b5d3b} input[type=range]{width:100%;accent-color:#0b5d3b}
  .sw{display:inline-block;width:14px;height:14px;border-radius:3px;vertical-align:-1px;margin-right:6px;border:1px solid #16261d}
  .btn{min-height:44px;padding:4px 14px;cursor:pointer;border:2px solid #0b5d3b;border-radius:6px;background:#fff;color:#0b5d3b}
  .btn:hover{background:#e3f0e8} .btn.go{background:#0b5d3b;color:#fff} .btn.go:hover{background:#08472d} .btn.wide{width:100%} .btn:disabled{opacity:.45;cursor:default}
  .btn.on{background:#ffc400;color:#16261d;border-color:#16261d}
  :focus-visible{outline:3px solid #ffc400;outline-offset:2px}
  #prof{position:absolute;left:410px;right:60px;bottom:40px;z-index:2;background:#fff;border:2px solid #16261d;border-radius:8px;display:none;padding:8px 14px 6px}
  #prof .hd{display:flex;gap:14px;align-items:center;flex-wrap:wrap} #prof .hd .btn:first-of-type{margin-left:auto}
  #prof svg{width:100%;height:175px;display:block} #prof svg text{font-size:13px} #prof .note{color:#4c6155} #prof .st span{margin-right:14px;white-space:nowrap}
  #status{position:absolute;bottom:40px;left:50%;transform:translateX(-50%);background:#16261d;color:#fff;padding:10px 18px;border-radius:6px;z-index:3}
  #panel table{border-collapse:collapse;width:100%;margin-top:4px} #panel td,#panel th{padding:6px 6px 6px 0;border-bottom:1px solid #c5d3ca;text-align:left;overflow-wrap:anywhere}
  #mout{overflow-x:auto} #dout tr[data-i]{cursor:pointer} #dout tr[data-i]:hover{background:#e3f0e8} .scr{max-height:260px;overflow:auto;margin-top:4px}
  .mlbl{background:#ffc400;color:#16261d;font-size:14px;padding:1px 6px;border-radius:4px;border:1px solid #16261d;white-space:nowrap;pointer-events:none}
  .pick .lbl{pointer-events:auto;cursor:pointer}
  .lbl{color:#fff;font-size:13px;text-shadow:0 0 3px #000,0 0 3px #000,0 0 2px #000;white-space:nowrap;pointer-events:none}
  .lbl::before{content:'';display:inline-block;width:6px;height:6px;border-radius:50%;background:#ffeb3b;
               margin-right:3px;border:1px solid #000}
  #coord{position:absolute;bottom:6px;right:60px;background:#fff;padding:2px 10px;border-radius:4px;z-index:1}
  #coord:empty{display:none} .maplibregl-ctrl-attrib,.maplibregl-ctrl-attrib a,.maplibregl-ctrl-scale{font-size:13px;color:#16261d}
  @media (max-width:760px){#prof{left:10px;right:10px} #coord{display:none}}
</style></head><body>
<div id="map"></div>
<div id="panel">
  <div id="ptop"><span>__TITLE__</span><button id="pshut" class="btn" aria-expanded="true">Hide</button></div>
  <details open><summary>Find points by distance</summary><div>
    <form id="dform" class="row"><input id="dq" type="search" placeholder="6, 7, 8, 17" aria-label="Distances to find"><select id="dunit" aria-label="Unit"><option value="km">km</option><option value="m">m</option></select><button class="btn go">Find</button></form>
    <label class="f">Measure <select id="dmode"><option value="line">In a straight line</option><option value="curve">Along the road or line</option></select></label>
    <div id="cbox" style="display:none"><label class="f">Road or line <select id="dcurve"></select></label>
    <label class="f">Use points this close to the line (metres) <input id="dsnap" type="number" min="1" step="any" value="50"></label></div>
    <label class="f">Allowed difference (metres) <input id="dtol" type="number" min="0" step="any" value="50"></label>
    <div class="row"><button id="sbtn" class="btn">Select points</button><button id="sundo" class="btn">Undo</button><button id="sclear" class="btn">Clear</button></div>
    <label><input type="checkbox" id="donly">Only between selected points</label>
    <label><input type="checkbox" id="dline" checked>Show the line</label>
    <div id="sout"></div>
    <div id="dout"></div>
    <label class="f">Points in the KML <select class="kpt"><option value="dot">Small yellow dot and number</option><option value="pin">Pin</option></select></label>
    <label><input type="checkbox" class="ksnap">Move points onto the line</label><div class="ksnapinfo"></div>
    <button id="dkml" class="btn go wide" disabled title="Selected points and ticked results. Lines are included only when Show the line is ticked.">Download KML</button>
  </div></details>
  <details><summary>Measure on the map</summary><div>
    <div class="row"><button id="mbtn" class="btn">Start</button><button id="mundo" class="btn">Undo</button><button id="mclear" class="btn">Clear</button></div>
    <div id="mout">Press Start, then click points on the map. Double-click to finish.</div>
  </div></details>
  <details><summary>Layers and download</summary><div>
    <div class="row"><button id="lall" class="btn">All</button><button id="lnone" class="btn">None</button></div>
    <label><input type="checkbox" id="pts" checked>Points and numbers</label><div id="layers" class="scr"></div>
    <label class="f">Points in the KML <select class="kpt"><option value="dot">Small yellow dot and number</option><option value="pin">Pin</option></select></label>
    <label><input type="checkbox" class="ksnap">Move points onto the line</label><div class="ksnapinfo"></div>
    <button id="lkml" class="btn go wide" title="The file holds only the ticked layers">Download ticked layers</button>
  </div></details>
  <details><summary>Map style</summary><div>
    <label><input type="radio" name="base" value="sat" checked>Satellite</label>
    <label><input type="radio" name="base" value="osm">Street map</label>
    <label><input type="checkbox" id="refs" checked>Place names and roads</label>
    <label><input type="checkbox" id="contour">Contour lines</label>
    <label class="f">One contour every <select id="cint">
      <option value="auto" selected>Automatic</option>
      <option value="10">10 m</option><option value="20">20 m</option>
      <option value="50">50 m</option><option value="100">100 m</option></select></label>
    <div id="cinfo"></div>
    <label class="f">Strength of the colours <input type="range" id="op" min="0" max="1" step="0.05" value="0.85"></label>
  </div></details>
</div>
<div id="prof"><div class="hd"><b>Elevation profile <span class="note">(public data, about 30 m detail)</span></b>
  <button class="btn" id="pcsv">Download CSV</button><button class="btn" id="pclose">Hide</button></div>
  <div class="st" id="pstat">Loading elevation…</div>
  <svg id="psvg"></svg></div>
<div id="status">Loading KML data…</div>
<script>
async function loadData() { __LOADER__ }
let measuring = false, picking = false;
// How points look in downloaded KML files; the two selectors stay in step
const kptSel = [...document.querySelectorAll('.kpt')];
kptSel.forEach(e => e.onchange = () => kptSel.forEach(o => o.value = e.value));
const DOT = '<IconStyle><color>ff00ffff</color><scale>0.35</scale><Icon><href>https://maps.google.com/mapfiles/kml/shapes/shaded_dot.png</href></Icon>' +
  '<hotSpot x="0.5" y="0.5" xunits="fraction" yunits="fraction"/></IconStyle><LabelStyle><color>ffffffff</color><scale>0.9</scale></LabelStyle>';
const kmlIcon = pin => kptSel[0].value === 'dot' ? DOT : pin;
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
// ---------- Elevation sampling from public Terrarium DEM tiles ----------
const DEM_Z = 14, demTiles = new Map();
function demTile(x, y) {
  const k = x + '/' + y;
  if (!demTiles.has(k)) demTiles.set(k, (async () => {
    const r = await fetch(`https://elevation-tiles-prod.s3.amazonaws.com/terrarium/${DEM_Z}/${x}/${y}.png`);
    const bmp = await createImageBitmap(await r.blob());
    const c = new OffscreenCanvas(256, 256), g = c.getContext('2d'); g.drawImage(bmp, 0, 0);
    return g.getImageData(0, 0, 256, 256).data;
  })());
  return demTiles.get(k);
}
async function demPx(px, py) {          // global pixel coords at DEM_Z
  const d = await demTile(Math.floor(px / 256), Math.floor(py / 256));
  const i = ((py % 256) * 256 + (px % 256)) * 4;
  return d[i] * 256 + d[i + 1] + d[i + 2] / 256 - 32768;
}
async function elevAt(lng, lat) {      // bilinear interpolation
  const n = 256 * 2 ** DEM_Z, s = Math.sin(lat * Math.PI / 180);
  const fx = (lng + 180) / 360 * n - 0.5, fy = (0.5 - Math.log((1 + s) / (1 - s)) / (4 * Math.PI)) * n - 0.5;
  const x0 = Math.floor(fx), y0 = Math.floor(fy), dx = fx - x0, dy = fy - y0;
  const [a, b, c, d] = await Promise.all([demPx(x0, y0), demPx(x0 + 1, y0), demPx(x0, y0 + 1), demPx(x0 + 1, y0 + 1)]);
  return a * (1 - dx) * (1 - dy) + b * dx * (1 - dy) + c * (1 - dx) * dy + d * dx * dy;
}
const esri = 'https://server.arcgisonline.com/ArcGIS/rest/services/';
// Contours generated in the browser from free AWS Terrain (DEM) tiles
const dem = new mlcontour.DemSource({
  url: 'https://elevation-tiles-prod.s3.amazonaws.com/terrarium/{z}/{x}/{y}.png',
  encoding: 'terrarium', maxzoom: 13, worker: true });
dem.setupMaplibre(maplibregl);
const AUTO = {11:[200,1000], 12:[100,500], 13:[50,250], 14:[20,100], 15:[10,50]};
const contourUrl = iv => dem.contourProtocolUrl({
  thresholds: iv==='auto' ? AUTO : {11:[+iv, +iv*5]},
  elevationKey:'ele', levelKey:'level', contourLayer:'contours', multiplier:1 });
const map = new maplibregl.Map({
  container: 'map', maxZoom: 22,
  style: {version: 8,
    glyphs: 'https://protomaps.github.io/basemaps-assets/fonts/{fontstack}/{range}.pbf',
    sources: {
      contours: {type:'vector', tiles:[contourUrl('auto')], maxzoom:15},
      sat: {type:'raster', tileSize:256, maxzoom:19, attribution:'Imagery © Esri, Maxar, Earthstar Geographics',
            tiles:[esri+'World_Imagery/MapServer/tile/{z}/{y}/{x}']},
      osm: {type:'raster', tileSize:256, maxzoom:19, attribution:'© OpenStreetMap contributors',
            tiles:['https://tile.openstreetmap.org/{z}/{x}/{y}.png']},
      refs: {type:'raster', tileSize:256, maxzoom:19,
            tiles:[esri+'Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}']},
      roads: {type:'raster', tileSize:256, maxzoom:19,
            tiles:[esri+'Reference/World_Transportation/MapServer/tile/{z}/{y}/{x}']}},
    layers: [
      {id:'sat', type:'raster', source:'sat'},
      {id:'osm', type:'raster', source:'osm', layout:{visibility:'none'}},
      {id:'roads', type:'raster', source:'roads'},
      {id:'refs', type:'raster', source:'refs'},
      {id:'contour-line', type:'line', source:'contours', 'source-layer':'contours',
       layout:{visibility:'none'},
       paint:{'line-color':'#ffd54f', 'line-opacity':0.8,
              'line-width':['match',['get','level'],1,1.6,0.7]}},
      {id:'contour-label', type:'symbol', source:'contours', 'source-layer':'contours',
       layout:{visibility:'none', 'symbol-placement':'line', 'symbol-spacing':220,
               'text-size':['match',['get','level'],1,12,9.5],
               'text-field':['concat',['number-format',['get','ele'],{}],' m'],
               'text-font':['Noto Sans Medium']},
       paint:{'text-color':['match',['get','level'],1,'#fff3b0','#ffffff'],
              'text-halo-color':'#000', 'text-halo-width':1.2}}]},
  center: [__LON__, __LAT__], zoom: 12
});
map.addControl(new maplibregl.NavigationControl({visualizePitch:true}));
map.addControl(new maplibregl.ScaleControl({unit:'metric'}));
map.addControl(new maplibregl.FullscreenControl());

document.querySelectorAll('input[name=base]').forEach(r => r.onchange = () => {
  map.setLayoutProperty('sat','visibility', r.value==='sat'&&r.checked ? 'visible':'none');
  map.setLayoutProperty('osm','visibility', r.value==='osm'&&r.checked ? 'visible':'none');
});
const cLayers = ['contour-line','contour-label'];
document.getElementById('contour').onchange = e => cLayers.forEach(l =>
  map.setLayoutProperty(l,'visibility', e.target.checked ? 'visible':'none'));
(() => {                               // show or hide the panel; starts hidden on a phone
  const box = document.getElementById('panel'), b = document.getElementById('pshut');
  const shut = on => { box.classList.toggle('shut', on); b.textContent = on ? 'Show tools' : 'Hide'; b.setAttribute('aria-expanded', !on); };
  b.onclick = () => shut(!box.classList.contains('shut')); if (innerWidth < 640) shut(true);
})();
const cintSel = document.getElementById('cint');
function contourInfo() {
  const z = Math.floor(map.getZoom()), box = document.getElementById('cinfo');
  let pair;
  if (cintSel.value === 'auto') {
    const keys = Object.keys(AUTO).map(Number).filter(k => k <= z);
    pair = keys.length ? AUTO[Math.max(...keys)] : null;
  } else pair = z >= 11 ? [+cintSel.value, +cintSel.value*5] : null;
  box.innerHTML = pair
    ? `<span style="display:inline-block;width:18px;border-top:1px solid #d4a800"></span> thin line every <b>${pair[0]} m</b><br>`+
      `<span style="display:inline-block;width:18px;border-top:3px solid #d4a800"></span> thick line every <b>${pair[1]} m</b><br>`+
      `Point at a line to see its height`
    : 'Zoom in to see contour lines';
}
cintSel.onchange = e => { map.getSource('contours').setTiles([contourUrl(e.target.value)]); contourInfo(); };
map.on('zoomend', contourInfo); map.on('load', contourInfo);
// Hover any contour -> elevation tooltip
const cPop = new maplibregl.Popup({closeButton:false, closeOnClick:false, offset:8});
map.on('mousemove', 'contour-line', e => {
  if (measuring || picking) { cPop.remove(); return; }
  const p = e.features[0].properties;
  map.getCanvas().style.cursor = 'crosshair';
  cPop.setLngLat(e.lngLat).setHTML(`<b>${p.ele} m</b> ${p.level ? '(major)' : '(minor)'}`).addTo(map);
});
map.on('mouseleave', 'contour-line', () => { if (!measuring && !picking) map.getCanvas().style.cursor=''; cPop.remove(); });
document.getElementById('refs').onchange = e => ['refs','roads'].forEach(l =>
  map.setLayoutProperty(l,'visibility', e.target.checked ? 'visible':'none'));

map.on('load', async () => {
  const data = await loadData();
  document.getElementById('status').remove();
  data.features.forEach((f,i) => f.id = i);
  map.addSource('kml', {type:'geojson', data, tolerance:0.2});

  map.addLayer({id:'kml-fill', type:'fill', source:'kml', filter:['==',['get','kind'],'poly'],
    paint:{'fill-color':['get','fill'], 'fill-opacity':0.85}});
  map.addLayer({id:'kml-line', type:'line', source:'kml', filter:['==',['get','kind'],'line'],
    paint:{'line-color':['get','line'], 'line-opacity':0.9,
           'line-width':['interpolate',['linear'],['zoom'], 10,['max',['get','width'],1.5], 16,['max',['*',['get','width'],2],3]]}});

  // Point labels as HTML markers (no font server needed)
  const markers = data.features.filter(f => f.properties.kind==='point').map(f => {
    const el = document.createElement('div'); el.className='lbl'; el.textContent = f.properties.name;
    return new maplibregl.Marker({element:el, anchor:'left', offset:[-4,0]}).setLngLat(f.geometry.coordinates).addTo(map);
  });
  document.getElementById('pts').onchange = e => markers.forEach(m =>
    m.getElement().style.display = e.target.checked ? '' : 'none');

  // Per-placemark toggles (polygons / lines)
  const box = document.getElementById('layers'), hidden = new Set();
  const applyFilter = () => {
    const ids = [...hidden];
    ['kml-fill','kml-line'].forEach(l => {
      const kind = l==='kml-fill' ? 'poly' : 'line';
      map.setFilter(l, ['all', ['==',['get','kind'],kind], ['!', ['in', ['id'], ['literal', ids]]]]);
    });
  };
  data.features.filter(f => f.properties.kind!=='point').forEach(f => {
    const p = f.properties, col = p.kind==='poly' ? p.fill : p.line;
    const lab = document.createElement('label');
    lab.innerHTML = `<input type="checkbox" checked> <span class="sw" style="background:${col}"></span>`+
                    `${esc(p.name) || '(unnamed)'} <small>${p.kind === 'poly' ? 'area' : 'line'}</small>`;
    lab.querySelector('input').onchange = e => { e.target.checked ? hidden.delete(f.id) : hidden.add(f.id); applyFilter(); };
    box.appendChild(lab);
  });
  const layerInputs = [...box.querySelectorAll('input')], ptsBox = document.getElementById('pts');
  const setAll = on => { layerInputs.forEach(i => i.checked = on); hidden.clear();
    if (!on) data.features.forEach(f => { if (f.properties.kind !== 'point') hidden.add(f.id); });
    applyFilter(); ptsBox.checked = on; ptsBox.onchange({target: ptsBox}); };
  document.getElementById('lall').onclick = () => setAll(true);
  document.getElementById('lnone').onclick = () => setAll(false);
  document.getElementById('lkml').onclick = () => {        // KML with only what is ticked
    const x = t => esc(String(t ?? '').replace(/[\x00-\x08\x0b\x0c\x0e-\x1f]/g, ''));
    const col = (h, o = 1) => Math.round(o*255).toString(16).padStart(2, '0') + h.slice(5,7) + h.slice(3,5) + h.slice(1,3);
    const cs = l => '<coordinates>' + l.map(c => c[0] + ',' + c[1] + ',0').join(' ') + '</coordinates>';
    const ring = l => '<LinearRing>' + cs(l) + '</LinearRing>';
    const geom = g => g.type === 'Point' ? `<Point>${cs([g.coordinates])}</Point>` : '<MultiGeometry>' + g.coordinates.map(c => g.type === 'MultiLineString'
      ? `<LineString><tessellate>1</tessellate>${cs(c)}</LineString>`
      : `<Polygon><outerBoundaryIs>${ring(c[0])}</outerBoundaryIs>${c.slice(1).map(h => `<innerBoundaryIs>${ring(h)}</innerBoundaryIs>`).join('')}</Polygon>`).join('') + '</MultiGeometry>';
    const folders = new Map(), moved = new Map(kmlPts.map(p => [p.fid, p.c]));
    data.features.forEach(f => { const q = f.properties; if (q.kind === 'point' ? !ptsBox.checked : hidden.has(f.id)) return;
      if (!folders.has(q.folder)) folders.set(q.folder, []);
      folders.get(q.folder).push(`<Placemark><name>${x(q.name)}</name>${q.description ? `<description>${x(q.description)}</description>` : ''}` +
        `<Style>${q.kind === 'point' ? kmlIcon('') : ''}<LineStyle><color>${col(q.line)}</color><width>${q.width}</width></LineStyle><PolyStyle><color>${col(q.fill, q.fillOpacity)}</color></PolyStyle></Style>${geom(q.kind === 'point' ? {type:'Point', coordinates:moved.get(f.id)} : f.geometry)}</Placemark>\n`); });
    if (!folders.size) { alert('Tick at least one layer first.'); return; }
    const out = ['<?xml version="1.0" encoding="UTF-8"?>\n<kml xmlns="http://www.opengis.net/kml/2.2"><Document><name>Selected layers</name>\n'];
    folders.forEach((items, name) => { out.push(`<Folder><name>${x(name || 'Layers')}</name>\n`); for (const i of items) out.push(i); out.push('</Folder>\n'); });
    out.push('</Document></kml>');
    const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob(out, {type:'application/vnd.google-earth.kml+xml'}));
    a.download = 'selected_layers.kml'; a.click();
  };
  document.getElementById('op').oninput = e => {
    map.setPaintProperty('kml-fill','fill-opacity', +e.target.value);
    map.setPaintProperty('kml-line','line-opacity', +e.target.value);
  };

  // Zoom to data
  const b = new maplibregl.LngLatBounds();
  const walk = c => typeof c[0]==='number' ? b.extend(c) : c.forEach(walk);
  data.features.forEach(f => walk(f.geometry.coordinates));
  if (!b.isEmpty()) map.fitBounds(b, {padding: innerWidth > 800 ? {top:40, bottom:50, right:60, left:420} : 40, duration:0});

  // Click info
  ['kml-fill','kml-line'].forEach(l => {
    map.on('click', l, e => {
      if (measuring || picking) return;
      const p = e.features[0].properties;
      new maplibregl.Popup().setLngLat(e.lngLat).setHTML(
        `<b>${esc(p.name)}</b><br><small>${esc(p.folder)}</small>${p.description?'<hr>'+p.description:''}`).addTo(map);
    });
    map.on('mouseenter', l, () => { if (!measuring && !picking) map.getCanvas().style.cursor='pointer'; });
    map.on('mouseleave', l, () => { if (!measuring && !picking) map.getCanvas().style.cursor=''; });
  });
  // ---------- Distance measurement ----------
  const mPts = [], mMarks = [];
  map.addSource('measure', {type:'geojson', data:{type:'FeatureCollection', features:[]}});
  map.addLayer({id:'measure-line', type:'line', source:'measure', filter:['==',['geometry-type'],'LineString'],
    paint:{'line-color':'#00e5ff', 'line-width':3, 'line-dasharray':[2,1]}});
  map.addLayer({id:'measure-pt', type:'circle', source:'measure', filter:['==',['geometry-type'],'Point'],
    paint:{'circle-radius':5, 'circle-color':'#00e5ff', 'circle-stroke-color':'#000', 'circle-stroke-width':1.5}});
  // WGS84 ellipsoid distance in metres (Andoyer-Lambert); a plain sphere is up to ~0.5 % off
  const hav = (a, b) => { const r = Math.PI/180, F = (a[1]+b[1])/2*r, G = (a[1]-b[1])/2*r, l = (a[0]-b[0])/2*r;
    const sq = x => x*x, sF = sq(Math.sin(F)), cF = 1-sF, sG = sq(Math.sin(G)), cG = 1-sG, sl = sq(Math.sin(l)), cl = 1-sl;
    const S = sG*cl + cF*sl, C = cG*cl + sF*sl;
    if (S === 0 || C === 0) return S ? Math.PI*6371008.8 : 0;
    const w = Math.atan(Math.sqrt(S/C)), R = Math.sqrt(S*C)/w;
    return 2*w*6378137*(1 + ((3*R-1)/(2*C)*sF*cG - (3*R+1)/(2*S)*cF*sG)/298.257223563); };
  const fmt = m => m >= 999.95 ? +(m/1000).toFixed(3) + ' km' : +m.toFixed(1) + ' m';   // 17 km, not 17.000 km
  const mOut = document.getElementById('mout'), mBtn = document.getElementById('mbtn');
  function mRedraw() {
    const feats = mPts.map(p => ({type:'Feature', geometry:{type:'Point', coordinates:p}}));
    if (mPts.length > 1) feats.push({type:'Feature', geometry:{type:'LineString', coordinates:mPts}});
    map.getSource('measure').setData({type:'FeatureCollection', features:feats});
    mMarks.splice(0).forEach(m => m.remove());
    let along = 0, rows = '';
    mPts.forEach((p, i) => {
      const seg = i ? hav(mPts[i-1], p) : 0; along += seg;
      const direct = i ? hav(mPts[0], p) : 0;
      const el = document.createElement('div'); el.className = 'mlbl';
      el.textContent = i ? `P${i+1} · ${fmt(along)}` : 'P1';
      mMarks.push(new maplibregl.Marker({element:el, anchor:'bottom', offset:[0,-8]}).setLngLat(p).addTo(map));
      if (i) rows += `<tr><td>P${i}→P${i+1}</td><td>${fmt(seg)}</td><td>${fmt(along)}</td><td>${fmt(direct)}</td></tr>`;
    });
    mOut.innerHTML = mPts.length < 2
      ? (measuring ? `Click the map to add points (${mPts.length} so far).` : 'Press Start, then click points on the map. Double-click to finish.')
      : `<b>Total along path: ${fmt(along)}</b><br>Straight P1 → P${mPts.length}: ${fmt(hav(mPts[0], mPts[mPts.length-1]))}` +
        `<table><tr><th>Segment</th><th>Length</th><th>From P1 (path)</th><th>From P1 (straight)</th></tr>${rows}</table>`;
    updateProfile();
  }

  // ---------- Elevation profile chart ----------
  const prof = document.getElementById('prof'), psvg = document.getElementById('psvg'), pstat = document.getElementById('pstat');
  let profData = [], profJob = 0, profClosed = false;
  const hoverMk = new maplibregl.Marker({color:'#ff4081', scale:0.6});
  document.getElementById('pclose').onclick = () => { profClosed = true; prof.style.display = 'none'; hoverMk.remove(); };
  document.getElementById('pcsv').onclick = () => {
    const csv = 'distance_m,longitude,latitude,elevation_m\n' +
      profData.map(r => [r.d.toFixed(2), r.lng.toFixed(7), r.lat.toFixed(7), r.e.toFixed(2)].join(',')).join('\n');
    const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([csv], {type:'text/csv'}));
    a.download = 'elevation_profile.csv'; a.click();
  };
  async function updateProfile() {
    if (mPts.length < 2) { prof.style.display = 'none'; hoverMk.remove(); profData = []; profClosed = false; return; }
    if (profClosed) return;
    prof.style.left = (document.getElementById('panel').offsetWidth + 22) + 'px';
    prof.style.display = 'block'; pstat.textContent = 'Loading elevation…';
    const job = ++profJob;
    // sample points along the path (vertices included)
    const segs = []; let total = 0;
    for (let i = 1; i < mPts.length; i++) { const L = hav(mPts[i-1], mPts[i]); segs.push(L); total += L; }
    const N = Math.min(400, Math.max(60, Math.round(total / 5)));
    const samples = [], vtx = [0];
    let acc = 0;
    segs.forEach((L, i) => {
      const a = mPts[i], b = mPts[i+1], k = Math.max(1, Math.round(N * L / total));
      for (let j = (i ? 1 : 0); j <= k; j++) {
        const t = j / k; samples.push({d: acc + L * t, lng: a[0] + (b[0]-a[0]) * t, lat: a[1] + (b[1]-a[1]) * t});
      }
      acc += L; vtx.push(acc);
    });
    let elev;
    try { elev = await Promise.all(samples.map(p => elevAt(p.lng, p.lat))); }
    catch (err) { if (job === profJob) pstat.textContent = 'Could not load elevation data: ' + err.message; return; }
    if (job !== profJob) return;                    // a newer path replaced this one
    samples.forEach((p, i) => p.e = elev[i]);
    profData = samples;
    drawProfile(samples, vtx, total);
  }
  function drawProfile(S, vtx, total) {
    const W = psvg.clientWidth || 800, H = 175, L = 52, R = 12, T = 10, B = 24;
    const es = S.map(p => p.e), lo = Math.min(...es), hi = Math.max(...es);
    const pad = Math.max(5, (hi - lo) * 0.1), y0 = lo - pad, y1 = hi + pad;
    const X = d => L + (W - L - R) * d / total, Y = e => T + (H - T - B) * (1 - (e - y0) / (y1 - y0));
    let up = 0, down = 0;
    for (let i = 1; i < es.length; i++) { const dd = es[i] - es[i-1]; dd > 0 ? up += dd : down -= dd; }
    // slope over >= 30 m windows (the DEM is ~30 m, so shorter steps only show noise)
    let maxSlope = 0;
    for (let i = 0, j = 0; i < S.length; i++) {
      while (j < S.length && S[j].d - S[i].d < 30) j++;
      if (j >= S.length) break;
      maxSlope = Math.max(maxSlope, Math.abs(S[j].e - S[i].e) / (S[j].d - S[i].d) * 100);
    }
    pstat.innerHTML = `<span>Length <b>${fmt(total)}</b></span><span>Start <b>${es[0].toFixed(1)} m</b></span>` +
      `<span>End <b>${es[es.length-1].toFixed(1)} m</b></span><span>Min <b>${lo.toFixed(1)} m</b></span><span>Max <b>${hi.toFixed(1)} m</b></span>` +
      `<span>Ascent <b style="color:#2e7d32">+${up.toFixed(1)} m</b></span><span>Descent <b style="color:#c62828">−${down.toFixed(1)} m</b></span>` +
      `<span>Net <b>${(es[es.length-1]-es[0]).toFixed(1)} m</b></span>` +
      (total >= 30 ? `<span>Max slope <b>${maxSlope.toFixed(1)} %</b> (${(Math.atan(maxSlope/100)*180/Math.PI).toFixed(1)}°)</span>` : '') +
      '';
    const path = S.map((p, i) => (i ? 'L' : 'M') + X(p.d).toFixed(1) + ',' + Y(p.e).toFixed(1)).join('');
    let g = '';
    const step = (() => { const r = (y1 - y0) / 4, m = 10 ** Math.floor(Math.log10(r)); return [1,2,5,10].map(k => k*m).find(v => v >= r) || r; })();
    for (let v = Math.ceil(y0 / step) * step; v <= y1; v += step)
      g += `<line x1="${L}" x2="${W-R}" y1="${Y(v)}" y2="${Y(v)}" stroke="#e3e3e3"/><text x="${L-5}" y="${Y(v)+4}" text-anchor="end" fill="#666">${Math.round(v)}</text>`;
    const dstep = (() => { const r = total / 6, m = 10 ** Math.floor(Math.log10(r)); return [1,2,5,10].map(k => k*m).find(v => v >= r) || r; })();
    for (let d = 0; d <= total + 1e-6; d += dstep)
      g += `<text x="${X(d)}" y="${H-6}" text-anchor="middle" fill="#666">${d >= 1000 ? (d/1000).toFixed(d % 1000 ? 1 : 0) + ' km' : Math.round(d) + ' m'}</text>`;
    vtx.forEach((d, i) => g += `<line x1="${X(d)}" x2="${X(d)}" y1="${T}" y2="${H-B}" stroke="#00bcd4" stroke-dasharray="3,3"/>` +
      `<text x="${i === vtx.length-1 ? X(d)-3 : X(d)+3}" y="${T+10}" text-anchor="${i === vtx.length-1 ? 'end' : 'start'}" fill="#0097a7" font-weight="600">P${i+1}</text>`);
    psvg.innerHTML = g +
      `<path d="${path}L${X(total)},${H-B}L${L},${H-B}Z" fill="#8d6e63" fill-opacity="0.25"/>` +
      `<path d="${path}" fill="none" stroke="#6d4c41" stroke-width="2"/>` +
      `<text x="12" y="${(H-B)/2}" transform="rotate(-90 12 ${(H-B)/2})" text-anchor="middle" fill="#666">Elevation (m)</text>` +
      `<line id="phl" y1="${T}" y2="${H-B}" stroke="#ff4081" visibility="hidden"/><circle id="phc" r="4" fill="#ff4081" visibility="hidden"/>` +
      `<text id="pht" fill="#000" font-weight="600" visibility="hidden"></text>`;
    psvg.onmousemove = ev => {
      const r = psvg.getBoundingClientRect(), d = (ev.clientX - r.left - L) / (W - L - R) * total;
      if (d < 0 || d > total) return;
      let best = S[0]; for (const p of S) if (Math.abs(p.d - d) < Math.abs(best.d - d)) best = p;
      const hl = psvg.querySelector('#phl'), hc = psvg.querySelector('#phc'), ht = psvg.querySelector('#pht');
      hl.setAttribute('x1', X(best.d)); hl.setAttribute('x2', X(best.d)); hc.setAttribute('cx', X(best.d)); hc.setAttribute('cy', Y(best.e));
      ht.setAttribute('x', Math.min(X(best.d) + 6, W - 150)); ht.setAttribute('y', Math.max(Y(best.e) - 8, T + 22));
      ht.textContent = `${best.e.toFixed(1)} m  @ ${fmt(best.d)}`;
      [hl, hc, ht].forEach(e => e.setAttribute('visibility', 'visible'));
      hoverMk.setLngLat([best.lng, best.lat]).addTo(map);
    };
    psvg.onmouseleave = () => { psvg.querySelectorAll('#phl,#phc,#pht').forEach(e => e.setAttribute('visibility','hidden')); hoverMk.remove(); };
  }
  window.addEventListener('resize', () => { if (profData.length && prof.style.display === 'block') updateProfile(); });
  function mSet(on) {
    measuring = on; mBtn.classList.toggle('on', on); mBtn.textContent = on ? 'Finish' : 'Start';
    map.getCanvas().style.cursor = on ? 'crosshair' : '';
    on ? map.doubleClickZoom.disable() : map.doubleClickZoom.enable(); mRedraw();
  }
  mBtn.onclick = () => { pSet(false); mSet(!measuring); };
  document.getElementById('mundo').onclick = () => { mPts.pop(); mRedraw(); };
  document.getElementById('mclear').onclick = () => { mPts.length = 0; profClosed = false; mRedraw(); };
  map.on('click', e => { if (measuring) { mPts.push([e.lngLat.lng, e.lngLat.lat]); mRedraw(); } });
  map.on('dblclick', e => { if (measuring) { e.preventDefault(); mSet(false); } });
  document.addEventListener('keydown', e => { if (e.key === 'Escape' && measuring) mSet(false); });

  // ---------- Select points + find points by distance ----------
  const $ = id => document.getElementById(id);
  const kmlPts = data.features.filter(f => f.properties.kind==='point')
    .map((f, i) => ({name: f.properties.name || `Point ${i+1}`, c: f.geometry.coordinates, id: i, fid: f.id}));
  markers.forEach((m, i) => m.getElement().dataset.i = i);
  const sel = [], COLORS = ['#ff4081','#ffea00','#76ff03','#ff9100','#b388ff','#40c4ff'];
  const MAX_PAIRS = 2000, MAX_ROWS = 200;
  let pairs = [], marks = [], customNo = 0, drawFound = () => [];
  const off = new Set(), pairKey = p => Math.min(p.a.id, p.b.id) + '|' + Math.max(p.a.id, p.b.id);   // results the user unticked
  const onPairs = () => pairs.filter(p => !off.has(pairKey(p)));
  const kmlBtn = () => { $('dkml').disabled = !sel.length && !onPairs().length; };
  const none = {type:'FeatureCollection', features:[]};
  map.addSource('found', {type:'geojson', data:none});
  map.addSource('sel', {type:'geojson', data:none});
  map.addLayer({id:'found-line', type:'line', source:'found', filter:['==',['get','t'],'pair'],
    paint:{'line-color':['get','col'], 'line-width':2.5}});
  map.addLayer({id:'found-ring', type:'line', source:'found', filter:['==',['get','t'],'ring'],
    paint:{'line-color':['get','col'], 'line-width':1.5, 'line-dasharray':[3,2]}});
  map.addLayer({id:'found-pt', type:'circle', source:'found', filter:['==',['get','t'],'pt'],
    paint:{'circle-radius':6, 'circle-color':['get','col'], 'circle-stroke-color':'#000', 'circle-stroke-width':1.5}});
  map.addLayer({id:'found-label', type:'symbol', source:'found', filter:['in',['get','t'],['literal',['pair','ring']]],
    layout:{'symbol-placement':'line-center', 'text-field':['get','txt'], 'text-size':12, 'text-font':['Noto Sans Medium']},
    paint:{'text-color':'#fff', 'text-halo-color':'#000', 'text-halo-width':1.5}});
  map.addLayer({id:'sel-line', type:'line', source:'sel', filter:['==',['geometry-type'],'LineString'],
    paint:{'line-color':'#fff', 'line-width':3}});
  map.addLayer({id:'sel-pt', type:'circle', source:'sel', filter:['==',['geometry-type'],'Point'],
    paint:{'circle-radius':8, 'circle-color':'#fff', 'circle-stroke-color':'#d50000', 'circle-stroke-width':3}});
  map.addSource('hi', {type:'geojson', data:none});
  map.addLayer({id:'hi-line', type:'line', source:'hi', paint:{'line-color':'#fff', 'line-width':6, 'line-opacity':0.85}}, 'found-pt');
  map.addLayer({id:'mark-pt', type:'circle', source:'found', filter:['==',['get','t'],'mark'],
    paint:{'circle-radius':7, 'circle-color':'#fff', 'circle-stroke-color':['get','col'], 'circle-stroke-width':4}});
  map.addLayer({id:'mark-label', type:'symbol', source:'found', filter:['==',['get','t'],'mark'],
    layout:{'text-field':['get','txt'], 'text-size':12, 'text-font':['Noto Sans Medium'], 'text-anchor':'top', 'text-offset':[0,0.9]},
    paint:{'text-color':'#fff', 'text-halo-color':'#000', 'text-halo-width':1.5}});
  const feat = (type, coordinates, properties) => ({type:'Feature', properties, geometry:{type, coordinates}});
  const showBox = cs => { const bb = new maplibregl.LngLatBounds(); cs.forEach(c => bb.extend(c));
    map.fitBounds(bb, {padding:{top:60, bottom:60, right:60, left:$('panel').offsetWidth + 40}, maxZoom:17}); };
  function ringAt(c, d) {                 // circle exactly d metres from c
    const r = Math.PI/180, la = c[1]*r, out = [];
    const dest = (brg, dist) => { const q = dist/6371008.8, y = Math.asin(Math.sin(la)*Math.cos(q) + Math.cos(la)*Math.sin(q)*Math.cos(brg));
      return [c[0] + Math.atan2(Math.sin(brg)*Math.sin(q)*Math.cos(la), Math.cos(q) - Math.sin(la)*Math.sin(y))/r, y/r]; };
    for (let i = 0; i <= 180; i++) { let k = d, p;
      for (let j = 0; j < 3; j++) { p = dest(i*2*r, k); k *= d / hav(c, p); }
      out.push(p); }
    return out;
  }
  function parseDistances(q) {            // "6, 7 km 500 m" -> metres; plain numbers use the km / m selector
    const out = [...q.matchAll(/(\d+\.?\d*|\.\d+)\s*(km|m)?/gi)].map(m => +m[1] * ((m[2] || $('dunit').value).toLowerCase() === 'm' ? 1 : 1000));
    return [...new Set(out)].filter(d => d > 0 && d < 5e6);
  }
  // ---------- Curves: line pieces of one KML shape joined end to end, with the distance s along them ----------
  const planar = c0 => { const kx = 111320*Math.cos(c0[1]*Math.PI/180); return c => [(c[0]-c0[0])*kx, (c[1]-c0[1])*110800]; };
  function simplify(c, tol) {             // Douglas-Peucker; returns the indices to keep
    const q = c.map(planar(c[0])), keep = new Set([0, c.length-1]), todo = [[0, c.length-1]];
    while (todo.length) { const [i, j] = todo.pop(), dx = q[j][0]-q[i][0], dy = q[j][1]-q[i][1], L = dx*dx + dy*dy; let far = tol, at = -1;
      for (let k = i+1; k < j; k++) { const ux = q[k][0]-q[i][0], uy = q[k][1]-q[i][1], t = L ? Math.max(0, Math.min(1, (ux*dx + uy*dy)/L)) : 0;
        const e = Math.hypot(ux - t*dx, uy - t*dy); if (e > far) { far = e; at = k; } }
      if (at > 0) { keep.add(at); todo.push([i, at], [at, j]); } }
    return [...keep].sort((a, b) => a - b);
  }
  function joinParts(parts) {             // join pieces whose ends meet (up to 1 m apart): closest end first, straight on at a junction
    const xy = planar(parts[0][0]), seen = new Set(), ends = new Map(), used = new Set();
    parts = parts.filter(l => { const k = [l[0].join(), l[l.length-1].join()].sort().join('|') + '|' + l.length; return seen.has(k) ? false : seen.add(k); });
    parts.forEach((l, i) => [0, 1].forEach(e => { const q = xy(e ? l[l.length-1] : l[0]), k = Math.floor(q[0]) + ',' + Math.floor(q[1]);
      if (!ends.has(k)) ends.set(k, []); ends.get(k).push({i, e, q}); }));
    const near = c => { const q = xy(c), x = Math.floor(q[0]), y = Math.floor(q[1]), out = [];
      for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) for (const n of ends.get((x+a) + ',' + (y+b)) || [])
        { const d = Math.hypot(n.q[0]-q[0], n.q[1]-q[1]);
          if (!used.has(n.i) && d <= 1) out.push({...n, d}); }
      const min = Math.min(...out.map(n => n.d)); return out.filter(n => n.d <= min + 0.03); };
    const grow = c => { for (;;) {
      const u = xy(c[c.length-2]), v = xy(c[c.length-1]); const cand = near(c[c.length-1]); let best = null, bc = cand.length > 1 ? -0.9 : -2;
      for (const n of cand) { const l = n.e ? parts[n.i].slice().reverse() : parts[n.i], a = xy(l[0]), b = xy(l[1]);
        const d = [v[0]-u[0], v[1]-u[1]], f = [b[0]-a[0], b[1]-a[1]], m = Math.hypot(...d)*Math.hypot(...f), cos = m ? (d[0]*f[0] + d[1]*f[1])/m : 1;
        if (cos > bc) { bc = cos; best = {i:n.i, l}; } }
      if (!best) return c;
      used.add(best.i); for (const pt of best.l) c.push(pt); } };
    const out = [];
    parts.forEach((l, i) => { if (used.has(i)) return; used.add(i); out.push(grow(grow(l.slice()).reverse())); });
    return out;
  }
  let curves = null;
  const getCurves = () => curves || (curves = data.features.filter(f => f.properties.kind === 'line').flatMap(f =>
    joinParts(f.geometry.coordinates).map(raw => {
      const c = raw.filter((p, i) => !i || p[0] !== raw[i-1][0] || p[1] !== raw[i-1][1]), s = [0], b = [1e9, 1e9, -1e9, -1e9];
      c.forEach((p, i) => { if (i) s.push(s[i-1] + hav(c[i-1], p)); b[0] = Math.min(b[0], p[0]); b[1] = Math.min(b[1], p[1]); b[2] = Math.max(b[2], p[0]); b[3] = Math.max(b[3], p[1]); });
      const keep = c.length > 1 ? simplify(c, 0.3) : [0], len = s[s.length-1];
      return {c, s, b, len, closed: len > 3 && hav(c[0], c[c.length-1]) <= 1, g: keep.map(i => c[i]), gs: keep.map(i => s[i]),
              name: [f.properties.name, f.properties.folder.split(' / ').pop()].filter(Boolean).join(' · ') || 'Line'}; }))
    .filter(ch => ch.len > 1).map((ch, i) => Object.assign(ch, {i})));
  const snapM = () => Math.max(0.1, +$('dsnap').value || 50);
  function onCurves(p) {                  // where p sits on each nearby curve: [{ch, s, off}], closest first
    const m = snapM(); if (p.snap === m) return p.on;
    const o = p.orig || p.c, xy = planar(o), dy = m/110000, dx = dy/Math.cos(o[1]*Math.PI/180), out = [];   // always from the original position
    for (const ch of getCurves()) {
      const b = ch.b; if (o[0] < b[0]-dx || o[0] > b[2]+dx || o[1] < b[1]-dy || o[1] > b[3]+dy) continue;
      let off = m, s = -1, a = xy(ch.c[0]);
      for (let i = 1; i < ch.c.length; i++) { const e = xy(ch.c[i]), ux = e[0]-a[0], uy = e[1]-a[1], L = ux*ux + uy*uy;
        const t = L ? Math.max(0, Math.min(1, -(a[0]*ux + a[1]*uy)/L)) : 0, d = Math.hypot(a[0] + t*ux, a[1] + t*uy);
        if (d < off) { off = d; s = ch.s[i-1] + t*(ch.s[i] - ch.s[i-1]); } a = e; }
      if (s >= 0) out.push({ch, s, off, p});
    }
    p.snap = m; return p.on = out.sort((x, y) => x.off - y.off);
  }
  const curveMode = () => $('dmode').value === 'curve';
  const usable = p => { const v = $('dcurve').value; return onCurves(p).filter(o => v === '' || o.ch.i === +v); };
  const alongD = (ch, s, t) => { const d = Math.abs(s - t); return ch.closed ? Math.min(d, ch.len - d) : d; };
  function pointAt(ch, s) { let lo = 0, hi = ch.s.length-1; while (hi - lo > 1) { const m = (lo+hi) >> 1; ch.s[m] <= s ? lo = m : hi = m; }
    const t = Math.max(0, Math.min(1, (s - ch.s[lo]) / (ch.s[hi] - ch.s[lo] || 1))), a = ch.c[lo], b = ch.c[hi];
    return [+(a[0] + (b[0]-a[0])*t).toFixed(7), +(a[1] + (b[1]-a[1])*t).toFixed(7)]; }
  function section(ch, s, t) {            // the piece of the curve from s to t (the short way round a closed curve)
    if (s > t) return section(ch, t, s).reverse();
    const cutOut = (u, v) => [pointAt(ch, u), ...ch.g.filter((_, i) => ch.gs[i] > u && ch.gs[i] < v), pointAt(ch, v)];
    return ch.closed && t - s > ch.len/2 ? [...cutOut(t, ch.len), ...cutOut(0, s)].reverse() : cutOut(s, t);
  }
  function link(a, b) {                   // distance and shape between two points in the chosen measuring mode
    if (curveMode()) { let best = null;
      for (const x of usable(a)) for (const y of usable(b)) if (x.ch === y.ch && (!best || x.off + y.off < best.off))
        best = {off: x.off + y.off, d: alongD(x.ch, x.s, y.s), ch: x.ch, sa: x.s, sb: y.s};
      if (best) return best; }
    return {d: hav(a.c, b.c)};
  }
  const shape = (a, b, l) => l.ch ? section(l.ch, l.sa, l.sb) : [a.c, b.c];
  function selPath() { const cs = sel.length ? [sel[0].c] : []; let d = 0;
    for (let i = 1; i < sel.length; i++) { const l = link(sel[i-1], sel[i]); d += l.d; if (l.ch && i === 1) cs.length = 0; for (const c of shape(sel[i-1], sel[i], l)) if (!cs.length || c.join() !== cs[cs.length-1].join()) cs.push(c); }
    return {cs, d}; }
  function selRedraw() {
    const path = selPath(), sf = sel.map(p => feat('Point', p.c, {}));
    if (sel.length > 1 && $('dline').checked) sf.push(feat('LineString', path.cs, {}));
    map.getSource('sel').setData({type:'FeatureCollection', features:sf});
    let rows = '', n = 0;
    for (let i = 0; i < sel.length; i++) for (let j = i+1; j < sel.length; j++) if (n++ < MAX_ROWS) { const l = link(sel[i], sel[j]);
      rows += `<tr><td>${esc(sel[i].name)} → ${esc(sel[j].name)}</td><td><b>${fmt(l.d)}</b>${curveMode() ? (l.ch ? `<br><small>straight ${fmt(hav(sel[i].c, sel[j].c))}</small>` : '<br><small>straight (not on one line)</small>') : ''}</td></tr>`; }
    $('sout').innerHTML = !sel.length
      ? (picking ? 'Click KML points, or anywhere on the map. Click a selected point again to remove it.' : '')
      : `<b>${sel.length} selected:</b> ${sel.slice(0, 20).map(p => esc(p.name)).join(', ')}${sel.length > 20 ? ' …' : ''}` +
        (sel.length > 1 && $('dline').checked ? `<br>Polyline length: <b>${fmt(path.d)}</b>` : '') +
        (n ? `<div class="scr"><table>${rows}</table></div>` : '') + (n > MAX_ROWS ? `Showing ${MAX_ROWS} of ${n} distances.` : '');
    find(false);
  }
  function find(zoom) {
    const q = $('dq').value.trim(), ds = parseDistances(q), tol = Math.max(0, +$('dtol').value || 0), only = $('donly').checked;
    pairs = []; marks = []; if (zoom) off.clear();
    map.getSource('hi').setData(none);
    const draw = fs => map.getSource('found').setData({type:'FeatureCollection', features:fs});
    if (!ds.length) { drawFound = () => { draw([]); return []; }; drawFound(); kmlBtn(); $('dout').innerHTML = q ? 'Type a distance such as <b>6 km</b> or <b>6, 7, 8, 17</b>.' : ''; return; }
    const selIds = new Set(sel.map(p => p.id)), extra = sel.filter(p => p.id < 0);
    const all = only ? [...sel] : [...kmlPts, ...extra];
    all.sort((a, b) => a.c[1] - b.c[1]);
    const lim = Math.max(...ds) + tol, dLat = lim / 110500, count = ds.map(() => 0);
    const byError = (a, b) => Math.abs(a.d - ds[a.k]) - Math.abs(b.d - ds[b.k]);
    const match = d => { let k = -1; ds.forEach((t, n) => { const e = Math.abs(d - t); if (e <= tol && (k < 0 || e < Math.abs(d - ds[k]))) k = n; }); return k; };
    if (curveMode()) {
      const by = new Map(), best = new Map();
      all.forEach(p => usable(p).forEach(o => { if (!by.has(o.ch)) by.set(o.ch, []); by.get(o.ch).push(o); }));
      by.forEach((os, ch) => { os.sort((x, y) => x.s - y.s);
        for (let i = 0; i < os.length; i++) for (let j = i+1; j < os.length; j++) { let x = os[i], y = os[j];
          if (!ch.closed && y.s - x.s > lim) break;
          if (sel.length && !selIds.has(x.p.id) && !selIds.has(y.p.id)) continue;
          const d = alongD(ch, x.s, y.s), k = match(d); if (k < 0) continue;
          if (selIds.has(y.p.id) && !selIds.has(x.p.id)) [x, y] = [y, x];
          const q = {a:x.p, b:y.p, d, k, ch, sa:x.s, sb:y.s, off:x.off + y.off}, key = pairKey(q), old = best.get(key);
          if (!old || q.off < old.off) best.set(key, q); } });
      pairs = [...best.values()]; pairs.forEach(p => count[p.k]++);
      sel.slice(0, 20).forEach(p => ds.forEach((d, k) => usable(p).slice(0, 3).forEach(o => [-d, d].forEach(e => {   // the exact spot on the curve
        const t = o.ch.closed ? ((o.s + e) % o.ch.len + o.ch.len) % o.ch.len : o.s + e;
        if (t >= 0 && t <= o.ch.len && d <= o.ch.len) marks.push({name:`${fmt(d)} from ${p.name}`, c:pointAt(o.ch, t), k}); }))));
    } else for (let i = 0; i < all.length; i++) for (let j = i+1; j < all.length; j++) {
      const a = all[i], b = all[j];
      if (b.c[1] - a.c[1] > dLat) break;                       // sorted by latitude: the rest are farther
      if (sel.length && !selIds.has(a.id) && !selIds.has(b.id)) continue;
      const d = hav(a.c, b.c);
      if (d > lim) continue;
      const k = match(d);
      if (k < 0) continue;
      count[k]++;
      pairs.push(selIds.has(b.id) && !selIds.has(a.id) ? {a:b, b:a, d, k} : {a, b, d, k});
      if (pairs.length >= 4 * MAX_PAIRS) pairs = pairs.sort(byError).slice(0, MAX_PAIRS);   // keep the closest matches
    }
    pairs = pairs.sort(byError).slice(0, MAX_PAIRS).sort((x, y) => x.k - y.k || byError(x, y));
    const col = k => COLORS[k % COLORS.length];
    drawFound = () => { const fs = [];
    if (!curveMode()) sel.slice(0, 20).forEach(p => ds.forEach((d, k) => fs.push(feat('LineString', ringAt(p.c, d), {t:'ring', col:col(k), txt:fmt(d)}))));
    if (curveMode() && $('dline').checked) {          // overlapping sections of a curve are drawn once
      const groups = new Map();
      onPairs().forEach(p => { const key = p.k + '|' + p.ch.i; if (!groups.has(key)) groups.set(key, []); groups.get(key).push(p); });
      groups.forEach(ps => { const ch = ps[0].ch, line = (u, v, txt) => fs.push(feat('LineString', section(ch, u, v), {t:'pair', col:col(ps[0].k), txt}));
        if (ch.closed) { ps.forEach(p => line(p.sa, p.sb, fmt(p.d))); return; }
        const iv = ps.map(p => [Math.min(p.sa, p.sb), Math.max(p.sa, p.sb), fmt(p.d)]).sort((x, y) => x[0] - y[0]); let cur = iv[0];
        iv.slice(1).forEach(v => { if (v[0] <= cur[1]) cur = [cur[0], Math.max(cur[1], v[1]), '']; else { line(...cur); cur = v; } }); line(...cur); });
    }
    marks.forEach(m => fs.push(feat('Point', m.c, {t:'mark', col:col(m.k), txt:m.name})));
    onPairs().forEach(p => { if (!p.ch && $('dline').checked) fs.push(feat('LineString', [p.a.c, p.b.c], {t:'pair', col:col(p.k), txt:fmt(p.d)}));
      fs.push(feat('Point', p.a.c, {t:'pt', col:col(p.k)}), feat('Point', p.b.c, {t:'pt', col:col(p.k)})); });
    draw(fs); kmlBtn(); return fs; };
    const fs = drawFound(), total = count.reduce((x, y) => x + y, 0);
    let h = ds.map((d, k) => `<div><span class="sw" style="background:${col(k)}"></span><b>${fmt(d)}</b>: ${count[k]} pair${count[k] === 1 ? '' : 's'}</div>`).join('');
    h += `<div>Measured ${curveMode() ? 'along the line' : 'in a straight line'}.</div>`;
    if (sel.length) h += curveMode() ? `<div>${marks.length ? 'White dots are the exact places on the line.' : 'The line does not reach that far from the selected points.'}</div>`
      : '<div>Dashed circles are the exact distance from each selected point.</div>';
    if (all.length < 2) h += only ? '<div>Select at least 2 points.</div>'
      : '<div>This file has too few KML points to compare. Use “Select points” and click the map.</div>';
    else if (!total && curveMode()) h += '<div>No matching points on the line. Allow a larger difference, or measure in a straight line.</div>';
    else if (!total) h += '<div>No matching points. Allow a larger difference.</div>';
    if (pairs.length) h += `<div class="scr"><table><tr><th></th><th>From</th><th>To</th><th>Distance</th></tr>` +
      pairs.slice(0, MAX_ROWS).map((p, i) => `<tr data-i="${i}" title="Click to zoom to this pair"><td><input type="checkbox" title="Show and export this pair"${off.has(pairKey(p)) ? '' : ' checked'}></td><td><span class="sw" style="background:${col(p.k)}"></span>${esc(p.a.name)}</td>` +
        `<td>${esc(p.b.name)}</td><td>${fmt(p.d)}</td></tr>`).join('') + '</table></div>' +
      (total > MAX_ROWS ? `<div>List shows ${Math.min(MAX_ROWS, pairs.length)}, map shows ${pairs.length}, of ${total} pairs.</div>` : '') +
      '<button class="btn" id="dcsv" style="margin-top:8px">Download this list (CSV)</button>';
    $('dout').innerHTML = h;
    $('dout').querySelectorAll('tr[data-i]').forEach(tr => {
      const p = pairs[+tr.dataset.i], cb = tr.querySelector('input');
      cb.onchange = () => { cb.checked ? off.delete(pairKey(p)) : off.add(pairKey(p)); drawFound(); };
      tr.onclick = e => { if (cb.closest('td').contains(e.target)) return;
        const cs = shape(p.a, p.b, p); map.getSource('hi').setData(feat('LineString', cs, {})); showBox([...cs, p.a.c, p.b.c]); };
    });
    if (pairs.length) $('dcsv').onclick = () => {
      const t = s => { s = String(s); return '"' + (/^[=+\-@]/.test(s) ? "'" : '') + s.replace(/"/g, '""') + '"'; };
      const csv = '\ufeffsearched_m,from,from_lon,from_lat,to,to_lon,to_lat,distance_m\n' + onPairs().map(p =>
        [ds[p.k], t(p.a.name), ...p.a.c, t(p.b.name), ...p.b.c, p.d.toFixed(2)].join(',')).join('\n');
      const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([csv], {type:'text/csv'}));
      a.download = 'points_by_distance.csv'; a.click();
    };
    if (zoom && fs.length) showBox(fs.flatMap(f => f.geometry.type === 'Point' ? [f.geometry.coordinates] : f.geometry.coordinates));
  }
  function buildKml() {                   // selected points + ticked results; lines only when Polyline is on
    const lines = $('dline').checked, x = s => esc(String(s).replace(/[\x00-\x08\x0b\x0c\x0e-\x1f]/g, ''));
    const kc = h => 'ff' + h.slice(5,7) + h.slice(3,5) + h.slice(1,3), at = c => c[0] + ',' + c[1] + ',0';      // KML colours are aabbggrr
    const style = (id, h) => `<Style id="${id}">${kmlIcon(`<IconStyle><color>${kc(h)}</color></IconStyle>`)}<LineStyle><color>${kc(h)}</color><width>3</width></LineStyle></Style>`;
    const pt = (p, st) => `<Placemark><name>${x(p.name)}</name><styleUrl>#${st}</styleUrl><Point><coordinates>${at(p.c)}</coordinates></Point></Placemark>`;
    const ln = (name, cs, st, d) => `<Placemark><name>${x(name)}</name><description>Length: ${fmt(d)}</description><styleUrl>#${st}</styleUrl>` +
      `<LineString><tessellate>1</tessellate><coordinates>${cs.map(at).join(' ')}</coordinates></LineString></Placemark>`;
    const folder = (name, items) => `<Folder><name>${x(name)}</name>\n${items.join('\n')}\n</Folder>\n`;
    const ds = parseDistances($('dq').value), on = onPairs();
    let body = style('sel', '#ffffff') + COLORS.map((c, i) => style('c' + i, c)).join('') + '\n';
    if (sel.length) body += folder('Selected points', [...sel.map(p => pt(p, 'sel')),
      ...(lines && sel.length > 1 ? [ln('Selected polyline', selPath().cs, 'sel', selPath().d)] : [])]);
    ds.forEach((d, k) => { const ps = on.filter(p => p.k === k), st = 'c' + k % COLORS.length;
      const ms = marks.filter(m => m.k === k);
      if (!ps.length && !ms.length) return;
      const uniq = new Map(ps.flatMap(p => [[p.a.id, p.a], [p.b.id, p.b]]));
      body += folder('Distance ' + fmt(d), [...[...uniq.values(), ...ms].map(p => pt(p, st)),
        ...(lines ? ps.map(p => ln(`${p.a.name} → ${p.b.name} (${fmt(p.d)})`, shape(p.a, p.b, p), st, p.d)) : [])]); });
    return `<?xml version="1.0" encoding="UTF-8"?>\n<kml xmlns="http://www.opengis.net/kml/2.2"><Document><name>Points by distance</name>\n${body}</Document></kml>`;
  }
  $('dkml').onclick = () => {
    const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([buildKml()], {type:'application/vnd.google-earth.kml+xml'}));
    a.download = $('dline').checked ? 'points_with_polylines.kml' : 'points_only.kml'; a.click();
  };
  // Move points onto the line: p.c becomes the nearest spot on the chosen (or closest) curve, p.orig keeps the KML position
  const snapBoxes = [...document.querySelectorAll('.ksnap')];
  function place(p) {
    p.orig = p.orig || p.c; const os = snapBoxes[0].checked ? usable(p) : [];
    // already on a line (within 2 m): stay there; otherwise take the line that carries the most points, not a stray tick mark
    const o = os.length && os[0].off > 2 ? os.reduce((a, b) => (b.ch.n || 0) > (a.ch.n || 0) ? b : a) : os[0];
    p.c = o ? pointAt(o.ch, o.s) : p.orig; return !!o;
  }
  function placeAll() {
    const on = snapBoxes[0].checked, n = kmlPts.filter(place).length; sel.forEach(place);
    markers.forEach((m, i) => m.setLngLat(kmlPts[i].c));
    document.querySelectorAll('.ksnapinfo').forEach(e => e.textContent = !on ? '' : `${n} of ${kmlPts.length} points moved.` +
      (n < kmlPts.length ? ` The rest have no line within ${snapM()} m.` : ''));
    selRedraw();
  }
  snapBoxes.forEach(e => { e.disabled = !data.features.some(f => f.properties.kind === 'line');
    e.onchange = () => { snapBoxes.forEach(o => o.checked = e.checked); placeAll(); }; });
  $('dline').onchange = selRedraw;
  $('dcurve').onchange = placeAll;
  function listCurves() {                 // fill the curve list; returns how many curves carry 2+ KML points
    const n = new Map(); kmlPts.forEach(p => onCurves(p).forEach(o => n.set(o.ch, (n.get(o.ch) || 0) + 1)));
    getCurves().forEach(ch => ch.n = n.get(ch) || 0);
    const top = [...n].filter(x => x[1] > 1).sort((a, b) => b[1] - a[1] || b[0].len - a[0].len), was = $('dcurve').value;
    $('dcurve').innerHTML = '<option value="">All lines</option>' + top.slice(0, 50).map(([ch, k]) =>
      `<option value="${ch.i}">${esc(ch.name)} (${fmt(ch.len)}, ${k} points)</option>`).join('');
    if (top.slice(0, 50).some(x => String(x[0].i) === was)) $('dcurve').value = was;
    return top.length;
  }
  $('dmode').onchange = () => { $('cbox').style.display = curveMode() ? '' : 'none'; if (curveMode()) listCurves(); placeAll(); };
  $('dsnap').onchange = () => { listCurves(); placeAll(); };
  if (!data.features.some(f => f.properties.kind === 'line')) $('dmode').options[1].disabled = true;
  else if (kmlPts.length && listCurves()) { $('dmode').value = 'curve'; $('cbox').style.display = ''; }   // points on a curve: measure along it
  function pSet(on) {
    picking = on; $('sbtn').classList.toggle('on', on); $('sbtn').textContent = on ? 'Done' : 'Select points';
    map.getContainer().classList.toggle('pick', on);
    map.getCanvas().style.cursor = on ? 'crosshair' : '';
    on ? map.doubleClickZoom.disable() : map.doubleClickZoom.enable(); selRedraw();
  }
  $('sbtn').onclick = () => { if (measuring) mSet(false); pSet(!picking); };
  $('sundo').onclick = () => { sel.pop(); selRedraw(); };
  $('sclear').onclick = () => { sel.length = 0; customNo = 0; off.clear(); selRedraw(); };
  $('dform').onsubmit = e => { e.preventDefault(); find(true); };
  $('dq').addEventListener('search', () => { if (!$('dq').value) find(false); });
  $('dtol').onchange = $('dunit').onchange = $('donly').onchange = () => find(false);
  document.addEventListener('keydown', e => { if (e.key === 'Escape' && picking) pSet(false); });
  map.on('click', e => {
    if (!picking) return;
    const near = list => { let best = null, bd = 14; list.forEach(p => { const q = map.project(p.c), d = Math.hypot(q.x - e.point.x, q.y - e.point.y);
      if (d < bd) { bd = d; best = p; } }); return best; };
    const lbl = e.originalEvent.target.closest && e.originalEvent.target.closest('.lbl');
    const p = (lbl && kmlPts[+lbl.dataset.i]) || near(sel) || near(kmlPts) ||
      {name: `S${++customNo}`, c: [e.lngLat.lng, e.lngLat.lat], id: -customNo};
    const at = sel.findIndex(x => x.id === p.id);
    if (at < 0) { place(p); sel.push(p); } else sel.splice(at, 1);
    selRedraw();
  });

  // Show coordinates under cursor
  const coord = document.createElement('div');
  coord.id = 'coord';
  document.body.appendChild(coord);
  map.on('mousemove', e => coord.textContent = `${e.lngLat.lat.toFixed(6)}, ${e.lngLat.lng.toFixed(6)}`);
});
</script></body></html>"""


def get_lookat(path):
    with open_kml(path) as f:
        head = f.read(20000).decode("utf-8", "ignore")
    lon = re.search(r"<longitude>([-\d.]+)", head)
    lat = re.search(r"<latitude>([-\d.]+)", head)
    return (float(lon.group(1)) if lon else 0.0, float(lat.group(1)) if lat else 0.0)


def build_html(geojson=None, title="KML", lon=0.0, lat=0.0, data_url=None):
    """Return the map page. With data_url the page fetches GeoJSON from that URL;
    otherwise the GeoJSON is gzip-compressed and embedded (self-contained page)."""
    if data_url:
        loader = f"return (await fetch({json.dumps(data_url)})).json();"
    else:
        raw = json.dumps(geojson, separators=(",", ":")).encode("utf-8")
        b64 = base64.b64encode(gzip.compress(raw, 6)).decode("ascii")
        loader = ("const r = await fetch('data:application/gzip;base64," + b64 + "');"
                  "const s = (await r.blob()).stream().pipeThrough(new DecompressionStream('gzip'));"
                  "return JSON.parse(await new Response(s).text());")
    page = HTML.replace("__TITLE__", html_lib.escape(title)).replace("__LON__", str(lon)).replace("__LAT__", str(lat))
    return page.replace("__LOADER__", loader)


def main():
    ap = argparse.ArgumentParser(description="View a KML/KMZ on a satellite map")
    ap.add_argument("kml", nargs="?", default=os.path.join(HERE, "doc.kml"))
    ap.add_argument("--rebuild", action="store_true", help="re-convert even if cache exists")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()

    kml = os.path.abspath(args.kml)
    if not os.path.exists(kml):
        sys.exit(f"File not found: {kml}")

    out = os.path.join(OUT_DIR, "data.geojson")
    if args.rebuild or not os.path.exists(out) or os.path.getmtime(out) < os.path.getmtime(kml):
        convert(kml, out)
    else:
        print("Using cached", out, "(use --rebuild to force)")

    lon, lat = get_lookat(kml)
    title = os.path.basename(kml)
    html = build_html(title=title, lon=lon, lat=lat, data_url="data.geojson")
    with open(os.path.join(OUT_DIR, "index.html"), "w", encoding="utf-8") as f:
        f.write(html)

    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a):
            pass

    handler = partial(Quiet, directory=OUT_DIR)
    for port in range(args.port, args.port + 20):
        try:
            httpd = socketserver.ThreadingTCPServer(("127.0.0.1", port), handler)
            break
        except OSError:
            continue
    else:
        sys.exit("No free port found")

    url = f"http://127.0.0.1:{port}/index.html"
    print(f"\nMap running at {url}\nPress Ctrl+C to stop.")
    threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
