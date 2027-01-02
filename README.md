# GeoTIFF Elevation Matcher

A Python-based geospatial application for working with GeoTIFF elevation data, sampling elevation values at geographic coordinates, and visualizing elevation results in 2D and 3D.

## 🚀 Live Demo

**[Open GeoTIFF Elevation Matcher](https://geotiff-elevation-matcher-m2m3iphltodwatqdknraeh.streamlit.app/)**

## ✨ Features

- Load and process GeoTIFF elevation data.
- Work with geographic coordinates (latitude and longitude).
- Extract elevation values at specified locations.
- **Update a survey CSV**: upload a CSV with latitude and longitude and download the same file with the TIFF's elevation added. Your own columns stay unchanged; pick rows to export only those, and see every point on a map.
- **CSV from TIFF**: export latitude, longitude and elevation for the area around your survey points or for a box you draw.
- Compare elevation values and calculate differences.
- Visualize elevation data using interactive Plotly charts.
- Explore elevation surfaces in 2D and 3D.

### 🛰️ KML Satellite Viewer (sidebar → *KML Satellite Viewer*)

- Upload **KML or KMZ files up to 200 MB** (large CAD exports with hundreds of thousands of shapes work).
- View them on **Esri satellite imagery** or a street map, with place names and roads.
- **Download ticked layers (KML)**: tick the layers you want and download a KML that holds only those.
- **Point style in downloaded KML**: yellow dot with its number (default) or the normal pin.
- **Move points onto the line**: shift points that sit beside a line (such as offset chainage labels) exactly onto it, on the map and in downloaded KML files.
- Turn each KML layer on or off, adjust opacity, and show or hide point labels (for example chainages).
- **Contour lines**: auto spacing by zoom or a fixed 10 / 20 / 50 / 100 m interval. Every line is labelled with its elevation and major lines are drawn thicker; hover a line to see its elevation. *Contours come from public ~30 m AWS Terrain Tiles, not from your GeoTIFF.*
- Click a shape for its name and folder; the coordinates under the cursor are shown.
- **Measure distance**: press 📏 Start and click points P1, P2, … to see each segment length, the distance along the path from P1 and the straight-line distance from P1.
- **Select points**: press 📍 Select points and click KML points (or anywhere on the map) to list the distance between every selected pair.
- **Find points by distance**: choose km or m and type `6`, or several at once such as `6, 7, 8, 17`, to highlight every pair of KML points that far apart (± an adjustable tolerance, 50 m by default). With points selected, it searches from those points and draws circles at the exact distance. Click a result to zoom to it, or download the list as CSV.
- **Distance along a KML curve**: when the KML has points and a line (for example chainages on a road centreline), distances follow the line instead of going straight across. Pieces of a CAD polyline are joined automatically and points up to 50 m from the line are snapped to it (adjustable). Select a point to mark the exact spot 6 km, 7 km, … along the curve. Switch to Straight line at any time.
- **Polyline on / off and KML export**: join the selected points in order and show lines between matching pairs, untick any result you do not want, then press ⬇ Download KML. The file holds the selected points and ticked results, with lines only when Polyline is on.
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
- **SciPy** — Scientific computing and interpolation
- **PyProj** — Coordinate reference system transformations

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

This project helps explore workflows involving elevation rasters, coordinate-based elevation sampling, interpolation, and elevation-difference analysis.

## 📄 License

A license has not yet been specified for this project.
