"""
Add RAISG mining-concession and indigenous-territory features to the basin panel:
  python src/add_raisg_features.py
data/basin_mining_grid_panel_v5.parquet -> data/basin_mining_grid_panel_v6.parquet
(run src/download_raisg.py first)

Cell-level, time-invariant (layers are 2013-2018 snapshots, before the first feature year 2019):
  concession_share       share of the cell inside a mining concession or application (9 points, 3 x 3 lattice)
  dist_concession_km     distance from the cell center to the nearest concession (0 if inside)
  indigenous_share       share of the cell inside an indigenous territory
  dist_indigenous_km     distance from the cell center to the nearest indigenous territory (0 if inside)
Countries the layer does not cover get NaN instead of "far from everything":
  concessions: French Guiana (none) and Suriname (11 polygons); indigenous territories: Suriname.
"""
import geopandas as gpd
import numpy as np
import shapely
from pyproj import Transformer

import panel_io

CRS_M = "ESRI:102033"
CELL_M = 5000
SRC, OUT = "data/basin_mining_grid_panel_v5.parquet", "data/basin_mining_grid_panel_v6.parquet"
LAYERS = {
    "concession": ("data/raw/ext/raisg_concessions.geojson", {"France", "Suriname"}),
    "indigenous": ("data/raw/ext/raisg_indigenous_territories.geojson", {"Suriname"}),
}


def main():
    p = panel_io.read(SRC)
    cells = p.drop_duplicates("cell_id")[["cell_id", "lon", "lat", "country"]].reset_index(drop=True)
    cxy = np.column_stack(Transformer.from_crs("EPSG:4326", CRS_M, always_xy=True)
                          .transform(cells.lon.values, cells.lat.values))
    centers = shapely.points(cxy)
    off = (np.arange(3) - 1) * CELL_M / 3                      # 3 x 3 lattice, 1.67 km apart
    dx, dy = [a.ravel() for a in np.meshgrid(off, off)]
    lattice = shapely.points(np.repeat(cxy, 9, axis=0) + np.tile(np.column_stack([dx, dy]), (len(cxy), 1)))

    for name, (path, missing) in LAYERS.items():
        g = gpd.read_file(path).to_crs(CRS_M)
        geoms = shapely.buffer(np.asarray(g.geometry.values), 0)   # repair self-intersections from simplifying
        geoms = geoms[~shapely.is_empty(geoms)]
        tree = shapely.STRtree(geoms)
        pt_idx, _ = tree.query(lattice, predicate="intersects")
        inside = np.zeros(len(lattice), bool)
        inside[np.unique(pt_idx)] = True
        cells[f"{name}_share"] = inside.reshape(-1, 9).mean(1).round(3)
        (ci, gi), dist = tree.query_nearest(centers, return_distance=True, all_matches=False)
        d = np.full(len(cells), np.nan)
        d[ci] = dist / 1000
        cells[f"dist_{name}_km"] = d.round(2)
        nocov = cells.country.isin(missing)
        cells.loc[nocov, [f"{name}_share", f"dist_{name}_km"]] = np.nan
        print(f"{name}: {len(g):,} polygons; cells with any overlap {(cells[f'{name}_share'] > 0).mean():.1%}; "
              f"set to NaN (no coverage) {nocov.sum():,}")

    cols = ["concession_share", "dist_concession_km", "indigenous_share", "dist_indigenous_km"]
    out = p.merge(cells[["cell_id"] + cols], on="cell_id", how="left")
    panel_io.write(out, OUT)
    print(f"saved {OUT}", out.shape)
    print(cells.groupby("country")[cols].median().round(2).to_string())


if __name__ == "__main__":
    main()
