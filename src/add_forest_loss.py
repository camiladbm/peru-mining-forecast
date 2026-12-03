"""
Add forest-loss features (Hansen Global Forest Change v1.13) to the basin panel.

  python src/add_forest_loss.py            # basin: data/basin_mining_grid_panel_v3 -> _v4
  python src/add_forest_loss.py --region peru

Source: Hansen et al. 2013, Global Forest Change 2000-2025 v1.13 (University of Maryland), "lossyear" layer:
30 m pixels coded with the year of stand-replacing forest loss (1 = 2001 ... 25 = 2025). CC-BY-4.0.
Tiles (10 x 10 degrees, ~1.5 GB for the basin) are downloaded to data/raw/hansen/.

Loss is counted on 0.01-degree blocks (~1.1 km), converted to hectares, and each block is assigned to the
5 km cell that contains its center.

Features for row (cell, t), two versions:
  up to t (information available by the end of year t)
    loss_ha_t            loss in the cell in year t
    loss_ha_3yr          loss in the cell in years t-2..t
    loss_10km_ha_t       loss within 10 km of the cell center in year t
    loss_10km_ha_3yr     loss within 10 km in years t-2..t
    loss_ha_cum          loss in the cell 2001..t
  lagged one year (same, shifted to t-1): names end in "_lag"
The lagged version excludes year-t clearing, part of which may be the very mining that Amazon Mining Watch
first detects in t+1 (the label). Comparing the two separates forecasting from earlier detection.
"""
import argparse
import os
import shutil
import urllib.request

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.windows import Window
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from shapely.geometry import box

import panel_io

CRS_M = "ESRI:102033"
VERSION = "GFC-2025-v1.13"
URL = f"https://storage.googleapis.com/earthenginepartners-hansen/{VERSION}/Hansen_{VERSION}_lossyear_{{}}.tif"
DIR = "data/raw/hansen"
PIX_DEG = 0.00025          # Hansen pixel size
BLOCK = 40                 # pixels per block side (0.01 degree)
ROWS = 1000                # rows read per window (keeps memory near 1 GB)
NYEARS = 26                # codes 0..25
CELL_M = 5000
OUT = {"peru": ("v4", "data/peru_mining_grid_panel_v5.csv"), "basin": ("v3", "data/basin_mining_grid_panel_v4.parquet")}


def tile_name(top, left):
    ns = f"{abs(top):02d}{'N' if top >= 0 else 'S'}"
    return f"{ns}_{abs(left):03d}{'W' if left < 0 else 'E'}"


def tiles_for(area):
    x0, y0, x1, y1 = area.bounds
    out = []
    for top in range(int(np.ceil(y1 / 10) * 10), int(np.floor(y0 / 10) * 10), -10):
        for left in range(int(np.floor(x0 / 10) * 10), int(np.ceil(x1 / 10) * 10), 10):
            if area.intersects(box(left, top - 10, left + 10, top)):
                out.append(tile_name(top, left))
    return out


def fetch(name):
    path = f"{DIR}/{name}.tif"
    if not (os.path.exists(path) and os.path.getsize(path) > 0):
        print(f"get   {name}", flush=True)
        tmp = path + ".part"
        with urllib.request.urlopen(URL.format(name), timeout=600) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        os.replace(tmp, path)
    return path


def tile_block_loss(path):
    """Return block-center lon, lat and an (n_blocks, NYEARS) array of loss in hectares."""
    with rasterio.open(path) as src:
        H, W = src.height, src.width
        left, top = src.transform.c, src.transform.f
        nbr, nbc = H // BLOCK, W // BLOCK
        counts = np.zeros((nbr * nbc, NYEARS), np.int32)
        for r0 in range(0, H, ROWS):
            a = src.read(1, window=Window(0, r0, W, min(ROWS, H - r0)))
            a = a[: a.shape[0] // BLOCK * BLOCK, : nbc * BLOCK]
            br = (np.arange(a.shape[0]) // BLOCK + r0 // BLOCK)[:, None]
            bc = (np.arange(a.shape[1]) // BLOCK)[None, :]
            idx = ((br * nbc + bc) * NYEARS + np.minimum(a, NYEARS - 1)).ravel()
            counts += np.bincount(idx, minlength=nbr * nbc * NYEARS).reshape(-1, NYEARS)[: nbr * nbc]
    rr, cc = np.divmod(np.arange(nbr * nbc), nbc)
    lon = left + (cc + 0.5) * BLOCK * PIX_DEG
    lat = top - (rr + 0.5) * BLOCK * PIX_DEG
    pix_ha = (PIX_DEG * 111_320) ** 2 * np.cos(np.radians(lat)) / 1e4
    ha = counts * pix_ha[:, None]
    keep = ha[:, 1:].sum(axis=1) > 0
    return lon[keep], lat[keep], ha[keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", choices=["peru", "basin"], default="basin")
    region = ap.parse_args().region
    src_key, out_path = OUT[region]
    os.makedirs(DIR, exist_ok=True)

    p = panel_io.read(panel_io.PATHS[region][src_key])
    cells = p.drop_duplicates("cell_id")[["cell_id", "lon", "lat"]].sort_values("cell_id").reset_index(drop=True)
    tf = Transformer.from_crs("EPSG:4326", CRS_M, always_xy=True)
    cxy = np.column_stack(tf.transform(cells.lon.values, cells.lat.values))
    tree = cKDTree(cxy)

    area = box(cells.lon.min() - 0.05, cells.lat.min() - 0.05, cells.lon.max() + 0.05, cells.lat.max() + 0.05)
    cov = gpd.read_file("data/raw/Amazon_ACA.geojson").union_all().intersection(area)
    names = tiles_for(cov)
    print(f"Hansen tiles: {len(names)}", flush=True)

    L = np.zeros((len(cells), NYEARS))  # loss ha per cell and year code
    for name in names:
        lon, lat, ha = tile_block_loss(fetch(name))
        d, i = tree.query(np.column_stack(tf.transform(lon, lat)), distance_upper_bound=CELL_M * 0.75)
        ok = np.isfinite(d)
        np.add.at(L, i[ok], ha[ok])
        print(f"done  {name}: {ok.sum():,} blocks with loss in cells", flush=True)

    # 10 km neighborhood sums: sparse adjacency over cell centers (incl. the cell itself)
    pairs = tree.query_pairs(10_000, output_type="ndarray")
    n = len(cells)
    rows = np.concatenate([pairs[:, 0], pairs[:, 1], np.arange(n)])
    cols = np.concatenate([pairs[:, 1], pairs[:, 0], np.arange(n)])
    A = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    L10 = A @ L

    def feats(t, suffix):
        y = t - 2000  # year code
        return {f"loss_ha_t{suffix}": L[:, y], f"loss_ha_3yr{suffix}": L[:, y - 2:y + 1].sum(1),
                f"loss_10km_ha_t{suffix}": L10[:, y], f"loss_10km_ha_3yr{suffix}": L10[:, y - 2:y + 1].sum(1),
                f"loss_ha_cum{suffix}": L[:, 1:y + 1].sum(1)}

    parts = []
    for t in sorted(p.year.unique()):
        f = pd.DataFrame({"cell_id": cells.cell_id, "year": t, **feats(t, ""), **feats(t - 1, "_lag")})
        parts.append(f)
    F = pd.concat(parts)
    F[F.columns[2:]] = F[F.columns[2:]].round(2)
    out = p.merge(F, on=["cell_id", "year"], how="left")
    panel_io.write(out, out_path)
    print(f"saved {out_path}", out.shape)
    print(F.drop(columns=["cell_id"]).describe().T.round(2).to_string())


if __name__ == "__main__":
    main()
