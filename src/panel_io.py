"""Read and write panel files as CSV or Parquet, chosen by file extension.

The basin-wide panel has ~2 million rows, so it is stored as Parquet; the Peru panel stays CSV.
"""
import pandas as pd

# Panel file names per region and pipeline stage
PATHS = {
    "peru": {"v1": "data/peru_mining_grid_panel.csv", "v2": "data/peru_mining_grid_panel_v2.csv",
             "v3": "data/peru_mining_grid_panel_v3.csv", "v4": "data/peru_mining_grid_panel_v4.csv"},
    "basin": {"v1": "data/basin_mining_grid_panel.parquet", "v2": "data/basin_mining_grid_panel_v2.parquet",
              "v3": "data/basin_mining_grid_panel_v3.parquet"},
}


def read(path, **kw):
    return pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path, **kw)


def write(df, path):
    if path.endswith(".parquet"):
        df.to_parquet(path, index=False)
    else:
        df.to_csv(path, index=False)
