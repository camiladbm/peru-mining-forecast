"""
Download MapBiomas Amazonia mining history (1985-2023), aggregated to the basin 5 km grid, via Google Earth Engine.
Run from the repository root (needs `earthengine authenticate` once and an Earth Engine Cloud project):

  python src/download_mapbiomas.py --project <cloud-project-id>
  python src/download_mapbiomas.py --project <cloud-project-id> --tiles 2_1   # test: one tile, no saving

Source: MapBiomas Amazonia Collection 6, annual 30 m land cover 1985-2023, class 30 = mining
(projects/mapbiomas-public/assets/amazon/lulc/collection6/mapbiomas_collection60_integration_v1).
Licence CC-BY-SA 4.0; cite "MapBiomas Amazonia Project - Collection 6 of the annual land cover and land use maps".

Steps (on Earth Engine):
  1. One band per pixel: the first year the pixel is classified as mining (masked if never).
  2. For each 5 km cell of the basin grid (ESRI:102033, same lattice as build_grid_dataset.py; Earth Engine
     coveringGrid), a histogram of that band by year (reduceRegions). Cells without mining are dropped.
     Exported as one table per tile (TILES x TILES) to projects/<project>/assets/mapbiomas_mining_5km/.
  (Averaging the 30 m raster to 5 km with reduceResolution fails at this size: out of memory / reprojection
  output too large.)
Then the tables are downloaded and saved as data/raw/mapbiomas/mining_share_5km.npz:
  share[year_index, row, col] = share of the cell mined at least once by that year (cumulative), years, origin.
"""
import argparse
import os
import time

import ee
import numpy as np
import pyarrow.parquet as pq
from pyproj import CRS, Transformer

SRC = "projects/mapbiomas-public/assets/amazon/lulc/collection6/mapbiomas_collection60_integration_v1"
YEARS = list(range(1985, 2024))
CELL_M = 5000
TILES = 4
OUT = "data/raw/mapbiomas/mining_share_5km.npz"


def grid():
    """Origin (top-left corner) and size of the basin 5 km lattice in ESRI:102033."""
    c = pq.read_table("data/basin_mining_grid_panel_v3.parquet", columns=["lon", "lat", "year"]).to_pandas()
    c = c[c.year == c.year.min()]
    x, y = Transformer.from_crs("EPSG:4326", "ESRI:102033", always_xy=True).transform(c.lon.values, c.lat.values)
    # lon/lat are rounded to 4 decimals, so snap with the median offset
    left = np.median(x - np.round((x - x.min()) / CELL_M) * CELL_M) - CELL_M / 2
    top = np.median(y + np.round((y.max() - y) / CELL_M) * CELL_M) + CELL_M / 2
    ncol = int(np.round((x.max() - left) / CELL_M + 0.5))
    nrow = int(np.round((top - y.min()) / CELL_M + 0.5))
    return left, top, ncol, nrow


def first_mined_year():
    img = ee.Image(SRC)
    ims = [ee.Image.constant(y).toInt16().updateMask(img.select(f"classification_{y}").eq(30)) for y in YEARS]
    first = ee.ImageCollection(ims).min().rename("first")
    return first.addBands(img.select(0).gte(0).rename("one"))   # "one": every mapped pixel, for the cell total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--tiles", help="test: export only these tiles, e.g. 2_1 (default: all)")
    a = ap.parse_args()
    ee.Initialize(project=a.project)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)

    left, top, ncol, nrow = grid()
    wkt = CRS("ESRI:102033").to_wkt("WKT1_ESRI")
    proj = ee.Projection(wkt, [CELL_M, 0, left, 0, -CELL_M, top])
    folder = f"projects/{a.project}/assets/mapbiomas_mining_5km"
    try:
        ee.data.getAsset(folder)
    except ee.EEException:
        ee.data.createAsset({"type": "FOLDER"}, folder)

    img = first_mined_year()
    src_proj = ee.Image(SRC).projection()
    reducer = (ee.Reducer.fixedHistogram(YEARS[0], YEARS[-1] + 1, len(YEARS)).forEach(["first"])
               .combine(ee.Reducer.count().forEach(["one"]), sharedInputs=False))
    rsplit, csplit = np.array_split(np.arange(nrow), TILES), np.array_split(np.arange(ncol), TILES)
    tiles = [(i, j, r, c) for i, r in enumerate(rsplit) for j, c in enumerate(csplit)]
    if a.tiles:
        tiles = [t for t in tiles if f"{t[0]}_{t[1]}" in a.tiles.split(",")]

    tasks = {}
    for i, j, r, c in tiles:
        asset = f"{folder}/table_{i}_{j}"
        try:
            ee.data.getAsset(asset)
            continue
        except ee.EEException:
            pass
        # shrink by 1 m so the covering grid does not pick up the neighbouring row/column
        x0, x1 = left + c[0] * CELL_M + 1, left + (c[-1] + 1) * CELL_M - 1
        y0, y1 = top - (r[-1] + 1) * CELL_M + 1, top - r[0] * CELL_M - 1
        cells = ee.Geometry.Rectangle([x0, y0, x1, y1], wkt, False).coveringGrid(proj)
        cells = cells.map(lambda f: f.set("xy", f.geometry().centroid(1, ee.Projection(wkt)).coordinates()))
        stats = img.reduceRegions(collection=cells, reducer=reducer, crs=src_proj, tileScale=16)
        stats = stats.filter(ee.Filter.notNull(["first"]))
        names = ee.List([f"y{y}" for y in YEARS])

        def flat(f):  # table assets cannot hold arrays: one column per year (pixels first mined that year)
            counts = ee.Array(f.get("first")).slice(1, 1, 2).project([0])
            return (ee.Feature(f.geometry().centroid(1), ee.Dictionary.fromLists(names, counts.toList()))
                    .set("x", ee.List(f.get("xy")).get(0), "y", ee.List(f.get("xy")).get(1), "one", f.get("one"),
                         "mined_px", counts.reduce(ee.Reducer.sum(), [0]).get([0])))
        stats = stats.map(flat)
        stats = stats.filter(ee.Filter.gt("mined_px", 0))   # keep only cells with mining
        t = ee.batch.Export.table.toAsset(collection=stats, description=f"mapbiomas_mining_table_{i}_{j}",
                                          assetId=asset)
        t.start()
        tasks[(i, j)] = t
    print(f"started {len(tasks)} Earth Engine tasks", flush=True)
    while any(t.active() for t in tasks.values()):
        time.sleep(60)
        states = [t.status()["state"] for t in tasks.values()]
        print("  " + ", ".join(f"{s}: {states.count(s)}" for s in sorted(set(states))), flush=True)
    failed = {k: t.status().get("error_message") for k, t in tasks.items() if t.status()["state"] != "COMPLETED"}
    if failed:
        raise RuntimeError(failed)

    share = np.zeros((len(YEARS), nrow, ncol), np.float32)
    n = 0
    for i, j, r, c in tiles:
        fc = ee.FeatureCollection(f"{folder}/table_{i}_{j}")
        size = fc.size().getInfo()
        for off in range(0, size, 5000):
            for f in fc.toList(5000, off).getInfo():
                p = f["properties"]
                hist = np.array([p[f"y{y}"] for y in YEARS])   # pixels first mined in each year
                if hist.sum() == 0:
                    continue
                x, y = p["x"], p["y"]
                col, row = int((x - left) // CELL_M), int((top - y) // CELL_M)
                share[:, row, col] = np.cumsum(hist) / p["one"]
                n += 1
        print(f"downloaded tile {i}_{j}: {size:,} cells", flush=True)
    if a.tiles:
        print(f"test: {n:,} cells with mining; max share 2023 {share[-1].max():.3f}")
        return
    np.savez_compressed(OUT, share=share, years=np.array(YEARS), left=left, top=top, cell_m=CELL_M)
    print(f"saved {OUT} {share.shape}; cells mined by 2000 / 2023: "
          f"{(share[YEARS.index(2000)] > 0).sum():,} / {(share[-1] > 0).sum():,}")


if __name__ == "__main__":
    main()
