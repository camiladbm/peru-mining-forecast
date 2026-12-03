"""
Add border and river-size features to the basin panel:  python src/add_quick_features.py
data/basin_mining_grid_panel_v4.parquet -> data/basin_mining_grid_panel_v5.parquet

Cell-level, time-invariant:
  dist_border_km        distance to the nearest international land border (Natural Earth 1:10m v5.1.2)
  river_order           Strahler order of the nearest river reach (HydroRIVERS, any size)
  river_flow_cms        mean flow of that reach (m3/s)
  river_upland_km2      upstream drainage area of that reach (km2)
Two more "quick" features are derived from existing columns in basin_feature_eval.py:
  near_mining_x_gold    closeness to mining x yearly gold price (as in the Peru study)
  country_<name>        one indicator column per country
"""
import geopandas as gpd
import numpy as np
from pyproj import Transformer
from scipy.spatial import cKDTree
from shapely import get_coordinates

import panel_io

CRS_M = "ESRI:102033"
SRC, OUT = "data/basin_mining_grid_panel_v4.parquet", "data/basin_mining_grid_panel_v5.parquet"


def main():
    p = panel_io.read(SRC)
    cells = p.drop_duplicates("cell_id")[["cell_id", "lon", "lat"]].reset_index(drop=True)
    cxy = np.column_stack(Transformer.from_crs("EPSG:4326", CRS_M, always_xy=True)
                          .transform(cells.lon.values, cells.lat.values))
    bbox = (cells.lon.min() - 1, cells.lat.min() - 1, cells.lon.max() + 1, cells.lat.max() + 1)

    b = gpd.read_file("data/raw/ne_10m_admin_0_boundary_lines_land.geojson", bbox=bbox)
    bv = get_coordinates(b.to_crs(CRS_M).segmentize(500).values)
    cells["dist_border_km"] = (cKDTree(bv).query(cxy)[0] / 1000).round(2)

    rv = gpd.read_file("data/raw/ext/HydroRIVERS_v10_sa_shp/HydroRIVERS_v10_sa.shp", bbox=bbox).to_crs(CRS_M)
    geo = rv.geometry.segmentize(500)
    counts = np.array([len(get_coordinates(g)) for g in geo.values])
    vreach = np.repeat(np.arange(len(rv)), counts)
    _, v = cKDTree(get_coordinates(geo.values)).query(cxy)
    near = rv.iloc[vreach[v]]
    cells["river_order"] = near.ORD_STRA.values
    cells["river_flow_cms"] = near.DIS_AV_CMS.values.round(2)
    cells["river_upland_km2"] = near.UPLAND_SKM.values.round(1)

    out = p.merge(cells.drop(columns=["lon", "lat"]), on="cell_id", how="left")
    panel_io.write(out, OUT)
    print(f"saved {OUT}", out.shape)
    print(cells.drop(columns=["cell_id", "lon", "lat"]).describe().T.round(2).to_string())


if __name__ == "__main__":
    main()
