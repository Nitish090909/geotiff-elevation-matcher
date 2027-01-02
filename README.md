# GeoTIFF Elevation Matcher

Simple survey and road tools in the browser. Add a GeoTIFF, a KML or a CSV once, then open any tool.

## 🚀 Live Demo

**[Open the app](https://geotiff-elevation-matcher-m2m3iphltodwatqdknraeh.streamlit.app/)**. Press **Try with sample files** to test every tool without your own data.

## ✨ Tools

| No. | Tool | What you get |
| --- | --- | --- |
| 1 | KML map | KML on satellite pictures: find points by distance, measure, layers, KML download |
| 2 | TIFF map and 3D | TIFF on the map, as heights, in 3D and on a globe |
| 3 | Elevation for my CSV | Your survey CSV with the TIFF height added to every point |
| 4 | CSV from my TIFF | Latitude, longitude and height for any area |
| 5 | Survey line profiles | Profiles between the Start and End points in a KML |
| 6 | Road profile | Height and slope by chainage: chart, CSV, Excel, KML |
| 7 | Chainage points | Numbered points every 20, 50, 100 m or any distance |
| 8 | Cross-sections | Ground across the road at each chainage |
| 9 | Contour lines | Contours from your own TIFF |
| 10 | Slope and hillshade | Coloured slope map, or light and shadow |
| 11 | Cut and fill volume | Earth to dig out and bring in for a level |
| 12 | Area and perimeter | Drawn shapes or all shapes in a KML |
| 13 | Compare two TIFFs | Where the ground went up or down, and by how much |
| 14 | Water flow | Streams, catchments and road crossings for culverts |
| 15 | Convert files | KML, KMZ, GeoJSON, Shapefile, DXF and CSV |
| 16 | Convert coordinates | Latitude and longitude to UTM and back |
| 17 | Cut a TIFF | A smaller TIFF with the same pixels |

Good to know:

- Areas, distances and volumes are true ground values, corrected for the UTM scale.
- Cut and fill volumes have vertical sides. They do not include side slopes or loose soil.
- Water flow uses only the shape of the ground. It does not know about existing culverts or rainfall.
- Results can only be as accurate as your TIFF.

### 🛰️ More about tool 1, KML map

- Upload **KML or KMZ files up to 200 MB** (large CAD exports with hundreds of thousands of shapes work).
- View them on **Esri satellite imagery** or a street map, with place names and roads.
- **Download ticked layers (KML)**: tick the layers you want and download a KML that holds only those.
- **Point style in downloaded KML**: yellow dot with its number (default) or the normal pin.
- **Move points onto the line**: shift points that sit beside a line (such as offset chainage labels) exactly onto it, on the map and in downloaded KML files.
- Turn each KML layer on or off, adjust opacity, and show or hide point labels (for example chainages).
- **Contour lines**: auto spacing by zoom or a fixed 10 / 20 / 50 / 100 m interval. Every line is labelled with its elevation and major lines are drawn thicker; hover a line to see its elevation. *Contours come from public ~30 m AWS Terrain Tiles, not from your GeoTIFF.*
- Click a shape for its name and folder; the coordinates under the cursor are shown.
- **Measure distance**: press Start and click points P1, P2, … to see each segment length, the distance along the path from P1 and the straight-line distance from P1.
- **Select points**: press Select points and click KML points (or anywhere on the map) to list the distance between every selected pair.
- **Find points by distance**: choose km or m and type `6`, or several at once such as `6, 7, 8, 17`, to highlight every pair of KML points that far apart (± an adjustable tolerance, 50 m by default). With points selected, it searches from those points and draws circles at the exact distance. Click a result to zoom to it, or download the list as CSV.
- **Distance along a KML curve**: when the KML has points and a line (for example chainages on a road centreline), distances follow the line instead of going straight across. Pieces of a CAD polyline are joined automatically and points up to 50 m from the line are snapped to it (adjustable). Select a point to mark the exact spot 6 km, 7 km, … along the curve. Choose In a straight line at any time.
- **Show the line and KML export**: join the selected points in order and show lines between matching pairs, untick any result you do not want, then press Download KML. The file holds the selected points and ticked results, with lines only when Show the line is ticked.
- **Elevation profile** of the measured path: chart with P1, P2, … markers, start/end/min/max elevation, total ascent and descent, net change and maximum slope. Hover the chart to see the spot on the map, and download the profile as CSV. *Uses public ~30 m terrain data.*
- Download the map as a standalone HTML file.
- Run it locally without Streamlit: `python view_kml.py path/to/file.kml`

## 🛠️ Technologies Used

- **Python** — Core programming language
- **Streamlit** — Interactive web application
- **Rasterio** — GeoTIFF and raster data processing
- **NumPy** — Numerical computation
- **Pandas** — Tabular data processing
- **Plotly** — Interactive data visualization
- **SciPy, Shapely, contourpy** — Terrain and shape calculations
- **Folium** — Maps and drawing
- **pyshp, ezdxf** — Shapefile and DXF files

## 💻 Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/Nitish090909/geotiff-elevation-matcher.git
cd geotiff-elevation-matcher
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Run the application

Navigate to the directory containing `app.py`, if necessary, and run:

```bash
python -m streamlit run app.py
```

Open the local URL displayed in your terminal, usually `http://localhost:8501`.

## 📂 Project Purpose

Everyday survey and road work with elevation TIFFs and KML files, without desktop GIS software.

`app.py` is the menu, `tools.py` the pages, `ui.py` the look, `geo.py` the calculations and `view_kml.py` the KML map. Run the tests with `python -m pytest tests`.

## 📄 License

A license has not yet been specified for this project.
