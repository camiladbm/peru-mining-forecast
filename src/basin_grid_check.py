"""
Grid check: does a model trained on the whole basin beat distance on Peru's never-mined cells,
when everything is scored on exactly the same cells and labels?

The basin grid is aligned with the Peru grid (build_grid_dataset.py --region basin), so every
Peru cell has a twin in the basin panel. All models are scored on the Peru panel's cells and
labels (the target in the Peru README), for feature years t = 2020..2024:

  Distance                       -distance to nearest mining (Peru panel)
  Peru-only, full features       logistic / XGBoost on the Peru panel with all Peru features
  Peru-only, basin features      logistic / XGBoost on the Peru panel, basin-wide features only
  Basin-trained                  logistic / XGBoost trained on the whole basin panel,
                                 applied to the twin cells' basin features

Paired bootstrap over cells (100 draws): PR-AUC gain vs distance and vs the best Peru-only model.

Run from the repository root (after steps 2-5 for Peru and 2-4 with --region basin):
  python src/basin_grid_check.py
Output: results/basin/grid_check.csv
"""
import argparse
import os

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.spatial import cKDTree

import basin_eval as B
import panel_io
import rolling_eval as R

CRS_M = "ESRI:102033"
OUT = "results/basin/grid_check.csv"


def match_cells(peru, basin):
    """Map Peru cell_id -> basin cell_id by cell center (tolerance 100 m)."""
    tf = Transformer.from_crs("EPSG:4326", CRS_M, always_xy=True)
    pc = peru.drop_duplicates("cell_id")[["cell_id", "lon", "lat"]]
    bc = basin.drop_duplicates("cell_id")[["cell_id", "lon", "lat"]]
    pxy = np.column_stack(tf.transform(pc.lon.values, pc.lat.values))
    bxy = np.column_stack(tf.transform(bc.lon.values, bc.lat.values))
    d, i = cKDTree(bxy).query(pxy)
    ok = d < 100
    print(f"Peru cells matched to basin cells: {ok.sum():,} of {len(pc):,} (max offset {d[ok].max():.1f} m)")
    return pd.Series(bc.cell_id.values[i[ok]], index=pc.cell_id.values[ok])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=100)
    a = ap.parse_args()

    peru = B.add_interactions(R.add_interactions(panel_io.read(panel_io.PATHS["peru"]["v4"])))
    basin = B.add_interactions(panel_io.read(panel_io.PATHS["basin"]["v3"]))
    twin = match_cells(peru, basin)
    peru = peru[peru.cell_id.isin(twin.index)].copy()
    peru["basin_cell_id"] = peru.cell_id.map(twin)

    # How often do the two panels agree on the label and the never-mined flag for twin cells?
    chk = peru[["basin_cell_id", "year", "label", "frontier"]].merge(
        basin[["cell_id", "year", "label", "frontier"]].rename(columns={"cell_id": "basin_cell_id"}),
        on=["basin_cell_id", "year"], suffixes=("", "_basin"))
    print(f"label agreement: {(chk.label == chk.label_basin).mean():.4%}; "
          f"never-mined flag agreement: {(chk.frontier == chk.frontier_basin).mean():.4%}")

    parts = []
    for t in B.YEARS:
        ptr, te = peru[peru.year < t], peru[peru.year == t].copy()
        btr = basin[basin.year < t]
        bte = (te[["basin_cell_id"]].merge(basin[basin.year == t], left_on="basin_cell_id",
                                          right_on="cell_id", how="left").set_index(te.index))
        te["Distance"] = -te.dist_nearest_mining_km
        te["Peru-only logistic, full features"] = (R.logit().fit(R.prep(ptr, R.V4), ptr.label)
                                                   .predict_proba(R.prep(te, R.V4))[:, 1])
        te["Peru-only XGBoost, full features"] = (R.mono_xgb(R.V4, ptr.label).fit(ptr[R.V4], ptr.label)
                                                  .predict_proba(te[R.V4])[:, 1])
        for name, cols in [("past mining", R.HISTORY), ("basin features", B.FEATS)]:
            te[f"Peru-only logistic, {name}"] = (R.logit().fit(R.prep(ptr, cols), ptr.label)
                                                 .predict_proba(R.prep(te, cols))[:, 1])
            te[f"Basin-trained logistic, {name}"] = (R.logit().fit(R.prep(btr, cols), btr.label)
                                                     .predict_proba(R.prep(bte, cols))[:, 1])
        te["Peru-only XGBoost, basin features"] = (R.mono_xgb(B.FEATS, ptr.label).fit(ptr[B.FEATS], ptr.label)
                                                   .predict_proba(te[B.FEATS])[:, 1])
        te["Basin-trained XGBoost, basin features"] = (R.mono_xgb(B.FEATS, btr.label).fit(btr[B.FEATS], btr.label)
                                                       .predict_proba(bte[B.FEATS])[:, 1])
        parts.append(te)
        print(f"fold t={t} done", flush=True)
    d = pd.concat(parts).reset_index(drop=True)
    models = [c for c in d.columns if c == "Distance" or c.startswith(("Peru-only", "Basin-trained"))]

    rng = np.random.default_rng(0)
    rows = []
    for subset, mask in [("all cells", np.ones(len(d), bool)), ("never-mined cells", d.frontier.values == 1)]:
        s = d[mask].reset_index(drop=True)
        pt = {m: B.mean_ap(s, m) for m in models}
        best_peru = max((m for m in models if m.startswith("Peru-only")), key=pt.get)
        boot = {m: [] for m in models}
        for w in B.boot_weights(s, a.n_boot, rng):
            for m in models:
                boot[m].append(B.mean_ap(s, m, w))
        base, bp = np.array(boot["Distance"]), np.array(boot[best_peru])
        for m in models:
            b = np.array(boot[m])
            rows.append({"subset": subset, "model": m, "PR-AUC": pt[m],
                         "PR-AUC 95% low": np.percentile(b, 2.5), "PR-AUC 95% high": np.percentile(b, 97.5),
                         "gain vs distance": pt[m] - pt["Distance"],
                         "gain vs distance 95% low": np.percentile(b - base, 2.5),
                         "gain vs distance 95% high": np.percentile(b - base, 97.5),
                         "P(beats distance)": (b > base).mean(),
                         "best Peru-only model": best_peru,
                         "gain vs best Peru-only": pt[m] - pt[best_peru],
                         "gain vs best Peru-only 95% low": np.percentile(b - bp, 2.5),
                         "gain vs best Peru-only 95% high": np.percentile(b - bp, 97.5),
                         "cell-years": len(s), "positives": int(s.label.sum())})
    res = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    res.to_csv(OUT, index=False)
    pd.set_option("display.width", 250, "display.max_columns", 20)
    print(res.drop(columns=["best Peru-only model"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
