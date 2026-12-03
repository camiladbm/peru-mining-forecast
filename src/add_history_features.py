"""
Add long-term mining-history features (MapBiomas Amazonia, 1985-2023) to the basin panel:
  python src/add_history_features.py
data/basin_mining_grid_panel_v7.parquet -> data/basin_mining_grid_panel_v8.parquet
(run src/download_mapbiomas.py first)

Adding MapBiomas years as extra training rows did not work for the main model (history_eval.py --full): its
features count AMW polygons, which MapBiomas cannot reproduce. Here the training rows stay AMW only, and the
history enters as features. All use MapBiomas up to t-1 only (MapBiomas ends in 2023; feature years end in 2024),
from the share of each cell mined at least once (cumulative):
  mb_share_lag            share of the cell mined by t-1
  mb_share_10km_lag       mean share of cells within 10 km (centers) by t-1
  mb_dist_mined_km        distance to the nearest cell with any MapBiomas mining by t-1 (also mining AMW misses)
  mb_years_mined_10km     years since mining first appeared within 10 km (NaN if never by t-1)
  mb_growth_20km_5yr      change in the mean share within 20 km from t-6 to t-1
  mb_growth_20km_since_2000  change in the mean share within 20 km from 2000 to t-1
"""
import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

import panel_io

CRS_M = "ESRI:102033"
CELL_M = 5000
SRC, OUT = "data/basin_mining_grid_panel_v7.parquet", "data/basin_mining_grid_panel_v8.parquet"
COLS = ["mb_share_lag", "mb_share_10km_lag", "mb_dist_mined_km", "mb_years_mined_10km",
        "mb_growth_20km_5yr", "mb_growth_20km_since_2000"]


def neighbourhood(tree, n, r):
    """Row-normalised adjacency: mean over cells whose centers are within r (incl. the cell itself)."""
    pairs = tree.query_pairs(r, output_type="ndarray")
    rows = np.concatenate([pairs[:, 0], pairs[:, 1], np.arange(n)])
    cols = np.concatenate([pairs[:, 1], pairs[:, 0], np.arange(n)])
    A = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    return csr_matrix(A.multiply(1 / np.asarray(A.sum(1)))), A


def main():
    p = panel_io.read(SRC)
    cells = p.drop_duplicates("cell_id")[["cell_id", "lon", "lat"]].sort_values("cell_id").reset_index(drop=True)
    cxy = np.column_stack(Transformer.from_crs("EPSG:4326", CRS_M, always_xy=True)
                          .transform(cells.lon.values, cells.lat.values))
    n = len(cells)
    tree = cKDTree(cxy)

    z = np.load("data/raw/mapbiomas/mining_share_5km.npz")
    years = z["years"].tolist()
    col = np.floor((cxy[:, 0] - float(z["left"])) / CELL_M).astype(int)
    row = np.floor((float(z["top"]) - cxy[:, 1]) / CELL_M).astype(int)
    share = np.nan_to_num(z["share"][:, row, col])                 # (years, cells), cumulative
    M10, A10 = neighbourhood(tree, n, 10_001)
    M20, _ = neighbourhood(tree, n, 20_001)
    s10 = {y: M10 @ share[k] for k, y in enumerate(years)}
    s20 = {y: M20 @ share[k] for k, y in enumerate(years)}
    # first year with any mining within 10 km
    any10 = np.stack([(A10 @ (share[k] > 0)) > 0 for k in range(len(years))])
    first10 = np.where(any10.any(0), np.array(years)[any10.argmax(0)], np.nan)

    parts = []
    for t in sorted(p.year.unique()):
        y = t - 1
        k = years.index(y)
        mined = share[k] > 0
        f = pd.DataFrame({"cell_id": cells.cell_id, "year": t})
        f["mb_share_lag"] = share[k].round(4)
        f["mb_share_10km_lag"] = s10[y].round(4)
        f["mb_dist_mined_km"] = (cKDTree(cxy[mined]).query(cxy)[0] / 1000).round(2)
        f["mb_years_mined_10km"] = np.where(first10 <= y, y - first10, np.nan)
        f["mb_growth_20km_5yr"] = (s20[y] - s20[y - 5]).round(4)
        f["mb_growth_20km_since_2000"] = (s20[y] - s20[2000]).round(4)
        parts.append(f)
    F = pd.concat(parts, ignore_index=True)
    out = p.merge(F, on=["cell_id", "year"], how="left")
    panel_io.write(out, OUT)
    print(f"saved {OUT}", out.shape)
    print(F[COLS].describe().T.round(3).to_string())
    g = out[out.year.between(2020, 2024) & (out.frontier == 1)]
    print("\nnever-mined cells, medians by label:")
    print(g.groupby("label")[COLS].median().round(3).to_string())


if __name__ == "__main__":
    main()
