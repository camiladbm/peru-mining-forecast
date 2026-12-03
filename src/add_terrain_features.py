"""
Add terrain features (Copernicus DEM GLO-90) to the basin panel:
  python src/add_terrain_features.py
data/basin_mining_grid_panel_v6.parquet -> data/basin_mining_grid_panel_v7.parquet

Why: gold geology (alluvial deposits) was the most useful feature group in Peru, but there is no basin-wide
geological map. Amazon gold mining is mostly alluvial: flat, low ground next to rivers. Terrain measures that
everywhere, in the same way in every country, and does not change over time (no leakage).

Source: Copernicus DEM GLO-90 (ESA / Airbus, 3 arc-seconds, ~90 m), public tiles on AWS
(s3://copernicus-dem-90m, 1 x 1 degree, ~5 MB each), downloaded to data/raw/dem/. Licence: free use with
attribution, "produced using Copernicus WorldDEM-90 (c) DLR e.V. 2010-2014 and (c) Airbus Defence and Space
GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved".
It is a surface model (top of canopy in forest), so slope is computed after 3 x 3 smoothing.

Pixels are summarised on 12 x 12 pixel blocks (0.01 degree, ~1.1 km); each block is assigned to the 5 km
cell that contains its center (as in add_forest_loss.py). Cell-level, time-invariant features:
  elevation_m          mean elevation
  mean_slope_deg       mean slope
  local_relief_m       mean elevation minus the lowest block-minimum within 10 km (cell centers <= 10 km)
                       ~0 on floodplains, large on terraces and hills
  share_flat_lowland   share of the cell that is flat (slope < 2 degrees) and in a block whose mean elevation
                       is within 20 m of that 10 km minimum: a stand-in for alluvial floodplain
"""
import os
import shutil
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from scipy.ndimage import uniform_filter
from scipy.spatial import cKDTree

import panel_io

CRS_M = "ESRI:102033"
CELL_M = 5000
DIR = "data/raw/dem"
URL = "https://copernicus-dem-90m.s3.amazonaws.com/{0}/{0}.tif"
SRC, OUT = "data/basin_mining_grid_panel_v6.parquet", "data/basin_mining_grid_panel_v7.parquet"
NB = 100            # blocks per tile side (0.01 degree)
FLAT_DEG = 2.0      # slope below this counts as flat
LOW_M = 20          # "lowland": block mean within this many meters of the 10 km minimum
RADIUS_M = 10_000


def tile_name(lat, lon):
    """Tile with south-west corner (lat, lon)."""
    return (f"Copernicus_DSM_COG_30_{'N' if lat >= 0 else 'S'}{abs(lat):02d}_00_"
            f"{'E' if lon >= 0 else 'W'}{abs(lon):03d}_00_DEM")


def fetch(name):
    path = f"{DIR}/{name}.tif"
    if os.path.exists(path):
        return path
    if os.path.exists(path + ".missing"):  # no tile (ocean)
        return None
    try:
        tmp = path + ".part"
        with urllib.request.urlopen(URL.format(name), timeout=300) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        os.replace(tmp, path)
        return path
    except urllib.error.HTTPError as e:
        if e.code in (403, 404):
            open(path + ".missing", "w").close()
            return None
        raise


def tile_blocks(path):
    """Per 0.01-degree block: center lon/lat, mean and min elevation, mean slope, flat pixels, pixels."""
    with rasterio.open(path) as src:
        z = src.read(1).astype(np.float64)
        left, top = src.transform.c, src.transform.f
        H, W = z.shape
    bh, bw = H // NB, W // NB
    lats = top - (np.arange(H) + 0.5) / H                          # tile spans 1 degree
    dy = 111_320 / H
    dx = (111_320 / W) * np.cos(np.radians(lats))[:, None]
    zs = uniform_filter(z, 3)
    gy = np.gradient(zs, axis=0) / dy
    gx = np.gradient(zs, axis=1) / dx
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))

    def blk(a):
        return a[: NB * bh, : NB * bw].reshape(NB, bh, NB, bw)

    zb = blk(z)
    rr, cc = np.divmod(np.arange(NB * NB), NB)
    return pd.DataFrame({
        "lon": left + (cc + 0.5) / NB, "lat": top - (rr + 0.5) / NB,
        "elev": zb.mean((1, 3)).ravel(), "elev_min": zb.min((1, 3)).ravel(),
        "slope": blk(slope).mean((1, 3)).ravel(),
        "flat": (blk(slope) < FLAT_DEG).sum((1, 3)).ravel(), "n": bh * bw})


def main():
    os.makedirs(DIR, exist_ok=True)
    p = panel_io.read(SRC)
    cells = p.drop_duplicates("cell_id")[["cell_id", "lon", "lat"]].sort_values("cell_id").reset_index(drop=True)
    tf = Transformer.from_crs("EPSG:4326", CRS_M, always_xy=True)
    cxy = np.column_stack(tf.transform(cells.lon.values, cells.lat.values))
    tree = cKDTree(cxy)

    tiles = sorted(set(zip(np.floor(cells.lat).astype(int), np.floor(cells.lon).astype(int))))
    names = {t: tile_name(*t) for t in tiles}
    print(f"DEM tiles: {len(tiles)}", flush=True)
    with ThreadPoolExecutor(8) as ex:
        paths = dict(zip(tiles, ex.map(fetch, names.values())))
    print(f"downloaded; missing (ocean): {sum(v is None for v in paths.values())}", flush=True)

    parts = []
    for k, (t, path) in enumerate(paths.items()):
        if path is None:
            continue
        b = tile_blocks(path)
        d, i = tree.query(np.column_stack(tf.transform(b.lon.values, b.lat.values)),
                          distance_upper_bound=CELL_M * 0.75)
        ok = np.isfinite(d)
        parts.append(b[ok].assign(cell=i[ok]))
        if k % 50 == 0:
            print(f"processed {k}/{len(paths)} tiles", flush=True)
    B = pd.concat(parts, ignore_index=True)

    n = len(cells)
    g = B.groupby("cell")
    elev = g.elev.mean().reindex(range(n)).values
    cmin = g.elev_min.min().reindex(range(n)).values
    slope = g.slope.mean().reindex(range(n)).values
    # lowest block-minimum among cells whose centers are within 10 km (incl. the cell itself)
    ref = np.where(np.isnan(cmin), np.inf, cmin)
    pairs = tree.query_pairs(RADIUS_M, output_type="ndarray")
    ref10 = ref.copy()
    np.minimum.at(ref10, pairs[:, 0], ref[pairs[:, 1]])
    np.minimum.at(ref10, pairs[:, 1], ref[pairs[:, 0]])
    ref10[np.isinf(ref10)] = np.nan
    B["low"] = (B.elev - ref10[B.cell.values]) <= LOW_M
    fl = (B.flat * B.low).groupby(B.cell).sum().reindex(range(n)).values
    tot = g.n.sum().reindex(range(n)).values

    F = pd.DataFrame({"cell_id": cells.cell_id, "elevation_m": elev.round(1), "mean_slope_deg": slope.round(2),
                      "local_relief_m": (elev - ref10).round(1), "share_flat_lowland": (fl / tot).round(3)})
    print(f"cells without DEM: {F.elevation_m.isna().sum():,}")
    print(F.drop(columns="cell_id").describe().T.round(2).to_string())
    out = p.merge(F, on="cell_id", how="left")
    panel_io.write(out, OUT)
    print(f"saved {OUT}", out.shape)


if __name__ == "__main__":
    main()
