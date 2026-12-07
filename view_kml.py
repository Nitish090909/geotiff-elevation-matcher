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


def parse_coords(text):
    pts = []
    for tok in (text or "").split():
        parts = tok.split(",")
        if len(parts) >= 2:
            pts.append([round(float(parts[0]), 7), round(float(parts[1]), 7)])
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


def kml_to_geojson(path):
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
                            rings.append(parse_coords(ob.text))
                        for ib in g.findall(f"{NS}innerBoundaryIs/{NS}LinearRing/{NS}coordinates"):
                            rings.append(parse_coords(ib.text))
                        if rings and len(rings[0]) >= 3:
                            polys.append(rings)
                    elif g.tag == NS + "LineString":
                        c = parse_coords(g.findtext(NS + "coordinates"))
                        if len(c) >= 2:
                            lines.append(c)
                    elif g.tag == NS + "Point":
                        c = parse_coords(g.findtext(NS + "coordinates"))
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
<style>
  html,body,#map{margin:0;height:100%;font-family:system-ui,Segoe UI,sans-serif}
  #panel{position:absolute;top:10px;left:10px;z-index:2;background:#fff;border-radius:8px;
         padding:10px 12px;box-shadow:0 2px 10px #0004;max-height:85vh;overflow:auto;font-size:13px;min-width:210px}
  #panel h3{margin:0 0 6px;font-size:14px} #panel label{display:block;margin:3px 0;cursor:pointer}
  #panel hr{border:0;border-top:1px solid #ddd;margin:8px 0}
  .sw{display:inline-block;width:12px;height:12px;border-radius:2px;vertical-align:middle;margin-right:4px}
  #status{position:absolute;bottom:30px;left:50%;transform:translateX(-50%);background:#000c;color:#fff;
          padding:8px 14px;border-radius:6px;z-index:3}
  .btn{font-size:12px;padding:2px 7px;cursor:pointer;border:1px solid #bbb;border-radius:4px;background:#f6f6f6}
  .btn.on{background:#00bcd4;color:#fff;border-color:#0097a7}
  #mout table{border-collapse:collapse;margin-top:4px} #mout td,#mout th{padding:1px 5px;border-bottom:1px solid #eee;text-align:right}
  .mlbl{background:#00bcd4;color:#fff;font:600 11px system-ui;padding:1px 5px;border-radius:3px;white-space:nowrap;pointer-events:none;
        box-shadow:0 1px 3px #0007}
  .lbl{color:#fff;font:600 11px system-ui;text-shadow:0 0 3px #000,0 0 3px #000;white-space:nowrap;pointer-events:none}
  .lbl::before{content:'';display:inline-block;width:6px;height:6px;border-radius:50%;background:#ffeb3b;
               margin-right:3px;border:1px solid #000}
</style></head><body>
<div id="map"></div>
<div id="panel">
  <h3>__TITLE__</h3>
  <b>Base map</b>
  <label><input type="radio" name="base" value="sat" checked> Satellite</label>
  <label><input type="radio" name="base" value="osm"> Street map</label>
  <label><input type="checkbox" id="refs" checked> Place names / roads</label>
  <label><input type="checkbox" id="contour"> Contour lines</label>
  <label style="margin-left:18px">Interval <select id="cint">
    <option value="auto" selected>Auto (by zoom)</option>
    <option value="10">10 m</option><option value="20">20 m</option>
    <option value="50">50 m</option><option value="100">100 m</option></select></label>
  <div id="cinfo" style="margin-left:18px;color:#555;font-size:12px"></div>
  <hr><b>Layers</b><div id="layers"></div>
  <hr><b>Measure distance</b><br>
  <button id="mbtn" class="btn">📏 Start</button> <button id="mundo" class="btn">Undo</button> <button id="mclear" class="btn">Clear</button>
  <div id="mout" style="font-size:12px;color:#444;margin-top:4px">Press Start, then click points on the map (P1, P2, …). Double-click or Esc to finish.</div>
  <hr><label><input type="checkbox" id="pts" checked> Point labels</label>
  <label>Opacity <input type="range" id="op" min="0" max="1" step="0.05" value="0.85"></label>
</div>
<div id="status">Loading KML data…</div>
<script>
async function loadData() { __LOADER__ }
let measuring = false;
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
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
               'text-font':['Noto Sans Regular']},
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
const cintSel = document.getElementById('cint');
function contourInfo() {
  const z = Math.floor(map.getZoom()), box = document.getElementById('cinfo');
  let pair;
  if (cintSel.value === 'auto') {
    const keys = Object.keys(AUTO).map(Number).filter(k => k <= z);
    pair = keys.length ? AUTO[Math.max(...keys)] : null;
  } else pair = z >= 11 ? [+cintSel.value, +cintSel.value*5] : null;
  box.innerHTML = pair
    ? `<span style="display:inline-block;width:18px;border-top:1px solid #d4a800"></span> minor every <b>${pair[0]} m</b><br>`+
      `<span style="display:inline-block;width:18px;border-top:3px solid #d4a800"></span> major every <b>${pair[1]} m</b><br>`+
      `<i>Hover a line to see its elevation</i>`
    : '<i>Zoom in to see contours</i>';
}
cintSel.onchange = e => { map.getSource('contours').setTiles([contourUrl(e.target.value)]); contourInfo(); };
map.on('zoomend', contourInfo); map.on('load', contourInfo);
// Hover any contour -> elevation tooltip
const cPop = new maplibregl.Popup({closeButton:false, closeOnClick:false, offset:8});
map.on('mousemove', 'contour-line', e => {
  if (measuring) { cPop.remove(); return; }
  const p = e.features[0].properties;
  map.getCanvas().style.cursor = 'crosshair';
  cPop.setLngLat(e.lngLat).setHTML(`<b>${p.ele} m</b> ${p.level ? '(major)' : '(minor)'}`).addTo(map);
});
map.on('mouseleave', 'contour-line', () => { if (!measuring) map.getCanvas().style.cursor=''; cPop.remove(); });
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
    return new maplibregl.Marker({element:el, anchor:'left'}).setLngLat(f.geometry.coordinates).addTo(map);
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
                    `${esc(p.name) || '(unnamed)'} <small style="color:#888">${p.kind}</small>`;
    lab.querySelector('input').onchange = e => { e.target.checked ? hidden.delete(f.id) : hidden.add(f.id); applyFilter(); };
    box.appendChild(lab);
  });
  document.getElementById('op').oninput = e => {
    map.setPaintProperty('kml-fill','fill-opacity', +e.target.value);
    map.setPaintProperty('kml-line','line-opacity', +e.target.value);
  };

  // Zoom to data
  const b = new maplibregl.LngLatBounds();
  const walk = c => typeof c[0]==='number' ? b.extend(c) : c.forEach(walk);
  data.features.forEach(f => walk(f.geometry.coordinates));
  if (!b.isEmpty()) map.fitBounds(b, {padding:40, duration:0});

  // Click info
  ['kml-fill','kml-line'].forEach(l => {
    map.on('click', l, e => {
      if (measuring) return;
      const p = e.features[0].properties;
      new maplibregl.Popup().setLngLat(e.lngLat).setHTML(
        `<b>${esc(p.name)}</b><br><small>${esc(p.folder)}</small>${p.description?'<hr>'+p.description:''}`).addTo(map);
    });
    map.on('mouseenter', l, () => { if (!measuring) map.getCanvas().style.cursor='pointer'; });
    map.on('mouseleave', l, () => { if (!measuring) map.getCanvas().style.cursor=''; });
  });
  // ---------- Distance measurement ----------
  const mPts = [], mMarks = [];
  map.addSource('measure', {type:'geojson', data:{type:'FeatureCollection', features:[]}});
  map.addLayer({id:'measure-line', type:'line', source:'measure', filter:['==',['geometry-type'],'LineString'],
    paint:{'line-color':'#00e5ff', 'line-width':3, 'line-dasharray':[2,1]}});
  map.addLayer({id:'measure-pt', type:'circle', source:'measure', filter:['==',['geometry-type'],'Point'],
    paint:{'circle-radius':5, 'circle-color':'#00e5ff', 'circle-stroke-color':'#000', 'circle-stroke-width':1.5}});
  const hav = (a, b) => { const R = 6371008.8, r = Math.PI/180, dLat = (b[1]-a[1])*r, dLon = (b[0]-a[0])*r;
    const h = Math.sin(dLat/2)**2 + Math.cos(a[1]*r)*Math.cos(b[1]*r)*Math.sin(dLon/2)**2;
    return 2*R*Math.asin(Math.min(1, Math.sqrt(h))); };
  const fmt = m => m >= 1000 ? (m/1000).toFixed(3) + ' km' : m.toFixed(1) + ' m';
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
      ? (measuring ? `Click the map to add points (${mPts.length} so far).` : 'Press Start, then click points on the map (P1, P2, …). Double-click or Esc to finish.')
      : `<b>Total along path: ${fmt(along)}</b><br>Straight P1 → P${mPts.length}: ${fmt(hav(mPts[0], mPts[mPts.length-1]))}` +
        `<table><tr><th>Segment</th><th>Length</th><th>From P1 (path)</th><th>From P1 (straight)</th></tr>${rows}</table>`;
  }
  function mSet(on) {
    measuring = on; mBtn.classList.toggle('on', on); mBtn.textContent = on ? '✔ Finish' : '📏 Start';
    map.getCanvas().style.cursor = on ? 'crosshair' : '';
    on ? map.doubleClickZoom.disable() : map.doubleClickZoom.enable(); mRedraw();
  }
  mBtn.onclick = () => mSet(!measuring);
  document.getElementById('mundo').onclick = () => { mPts.pop(); mRedraw(); };
  document.getElementById('mclear').onclick = () => { mPts.length = 0; mRedraw(); };
  map.on('click', e => { if (measuring) { mPts.push([e.lngLat.lng, e.lngLat.lat]); mRedraw(); } });
  map.on('dblclick', e => { if (measuring) { e.preventDefault(); mSet(false); } });
  document.addEventListener('keydown', e => { if (e.key === 'Escape' && measuring) mSet(false); });

  // Show coordinates under cursor
  const coord = document.createElement('div');
  coord.style.cssText='position:absolute;bottom:4px;right:200px;background:#fffc;padding:2px 6px;font:12px monospace;border-radius:3px';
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
