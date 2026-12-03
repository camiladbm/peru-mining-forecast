"""
Does a longer mining history help the basin model? Adds MapBiomas Amazonia mining history (1985-2023) as extra
training years and tests on Amazon Mining Watch (AMW) exactly as before. Run from the repository root
(after download_mapbiomas.py):

  python src/history_eval.py --check     # agreement between MapBiomas and AMW, 2019-2023
  python src/history_eval.py             # cell-level features -> results/basin/history_results.csv
  python src/history_eval.py --full      # main basin model -> results/basin/history_results_full.csv

Why cell-level features: AMW features count AMW polygons, while MapBiomas gives the mining share of each cell,
so feature values would not mean the same thing. Here every mining feature is computed from one yearly
cell-level indicator, "new mining in this 5 km cell in year t", the same way for both sources:
  mining_present, new_mining_t, new_mining_within_10km_t, dist_nearest_mining_km, dist_recent_mining_km,
  mined_0_5km, mined_5_10km, mined_10_20km, new_within_10km_lag1, growth_20km_2yr  (counts are of cells)
  + static river distances and near_mining_x_river. River-network distances are left out (not rebuilt here).
AMW: a cell has new mining in t if an AMW detection with onset t falls in it (as in build_grid_dataset.py).
MapBiomas: if the share of the cell mined at least once (cumulative, download_mapbiomas.py) grows by more than
NEW_SHARE from t-1 to t.

--full: the main basin model instead (basin_eval.FEATS, incl. river-network distances). AMW rows keep their
panel features (AMW polygon counts); MapBiomas rows get the same features computed with each new-mining
cell-year as one "detection" at the cell center (add_dynamic_features.dynamic_features). Counts are therefore
on somewhat different scales between the sources, which the "(flag)" model can learn.

Training rows (feature year t, label = new mining in t+1 from the same source):
  AMW         t = 2019 .. test year - 1                (as in basin_eval.py)
  MapBiomas   t = 1990 .. 2017 (labels up to 2018, before any test label)
Models (XGBoost, monotone constraints as in rolling_eval.py):
  AMW only           control: same features, AMW rows only
  + history          AMW + MapBiomas rows
  + history (flag)   AMW + MapBiomas rows + an indicator of the source (0 for every test row)
Test: AMW feature years 2020..2024, labels from the basin panel; all cells, never-mined cells, and inside the
10 km ring (subset of the same predictions). Paired cell bootstrap of each model's gain over "AMW only".
"""
import argparse
import os

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.spatial import cKDTree

import add_dynamic_features as A
import basin_eval as B
import panel_io
import rolling_eval as R

CRS_M = "ESRI:102033"
CELL_M = 5000
NEW_SHARE = 0.0005         # MapBiomas: growth of the mined share that counts as new mining (~1.25 ha);
                           # gives as many new-mining cell-years as AMW in 2019-2023 (--check)
MB_FIRST, MB_LAST = 1990, 2017
STATIC = ["dist_river_km", "dist_river_10cms_km", "dist_river_100cms_km", "cell_to_reach_km"]
MINING = ["mining_present", "new_mining_t", "new_mining_within_10km_t", "dist_nearest_mining_km",
          "dist_recent_mining_km", "mined_0_5km", "mined_5_10km", "mined_10_20km",
          "new_within_10km_lag1", "growth_20km_2yr"]
FEATS = MINING + STATIC + ["near_mining_x_river"]
FAR_KM = 999.0


def load_cells():
    p = panel_io.read(panel_io.PATHS["basin"]["v3"])
    cells = p[p.year == 2019][["cell_id", "lon", "lat", "country"] + STATIC].sort_values("cell_id")
    cxy = np.column_stack(Transformer.from_crs("EPSG:4326", CRS_M, always_xy=True)
                          .transform(cells.lon.values, cells.lat.values))
    return p, cells.reset_index(drop=True), cxy


def amw_new(cxy):
    """new[year] -> bool array over cells, AMW, years 2018..2025 (2018 = stock)."""
    det = gpd.read_parquet("data/raw/amw.parquet")
    det["year"] = det.onset.map(lambda v: 2000 + int(str(v).strip().upper()[2:]) if str(v).strip().upper()
                                .startswith("Q") else int(str(v)[:4]))
    det = det[(det.status == "confirmed") | (det.year == 2025)].to_crs(CRS_M)
    pts = det.geometry.representative_point()
    d, i = cKDTree(cxy).query(np.column_stack([pts.x, pts.y]), distance_upper_bound=CELL_M * 0.75)
    ok = np.isfinite(d)
    out = {}
    for y in range(2018, 2026):
        a = np.zeros(len(cxy), bool)
        a[i[ok & (det.year.values == y)]] = True
        out[y] = a
    return out


def mapbiomas_share(cxy):
    z = np.load("data/raw/mapbiomas/mining_share_5km.npz")
    share, years = z["share"], z["years"]
    col = np.floor((cxy[:, 0] - float(z["left"])) / CELL_M).astype(int)
    row = np.floor((float(z["top"]) - cxy[:, 1]) / CELL_M).astype(int)
    s = np.nan_to_num(share[:, row, col])                     # (years, cells)
    return dict(zip(years.tolist(), np.maximum.accumulate(s, axis=0)))


def mapbiomas_new(cm, thr=NEW_SHARE):
    ys = sorted(cm)
    out = {ys[0]: cm[ys[0]] > thr}
    for a, b in zip(ys, ys[1:]):
        out[b] = (cm[b] - cm[a]) > thr
    return out


def features(new, years, cxy):
    """Cell-level mining features for each t in years, from new[year] (bool over cells)."""
    ys = sorted(new)
    cum = {}
    acc = np.zeros(len(cxy), bool)
    for y in ys:
        acc = acc | new[y]
        cum[y] = acc.copy()

    def count(mask, r):
        return (cKDTree(cxy[mask]).query_ball_point(cxy, r, return_length=True) if mask.any()
                else np.zeros(len(cxy), int))

    def dist(mask):
        return cKDTree(cxy[mask]).query(cxy)[0] / 1000 if mask.any() else np.full(len(cxy), FAR_KM)

    rows = []
    for t in years:
        f = pd.DataFrame({"cell": np.arange(len(cxy)), "year": t})
        f["mining_present"] = cum[t].astype(int)
        f["new_mining_t"] = new[t].astype(int)
        f["new_mining_within_10km_t"] = count(new[t], 10_001)
        f["dist_nearest_mining_km"] = dist(cum[t]).round(2)
        f["dist_recent_mining_km"] = dist(new[t]).round(2)
        r5, r10, r20 = count(cum[t], 5_001), count(cum[t], 10_001), count(cum[t], 20_001)
        f["mined_0_5km"], f["mined_5_10km"], f["mined_10_20km"] = r5, r10 - r5, r20 - r10
        # the first year of a source is its starting stock, not new mining (as in add_dynamic_features.py)
        f["new_within_10km_lag1"] = count(new[t - 1], 10_001) if t - 1 > ys[0] else np.nan
        f["growth_20km_2yr"] = r20 - count(cum[t - 2], 20_001) if t - 2 in cum else np.nan
        f["label"] = new[t + 1].astype(int)
        f["frontier"] = 1 - f.mining_present
        rows.append(f)
    return pd.concat(rows, ignore_index=True)


def full_rows(P, cells, cxy):
    """--full: the main basin model's features (basin_eval.FEATS) for AMW rows (from the panel) and for
    MapBiomas rows, where each new-mining cell-year is one "detection" at the cell center."""
    new = mapbiomas_new(mapbiomas_share(cxy))
    ys = sorted(new)
    pc = np.concatenate([np.flatnonzero(new[y]) for y in ys])
    dyr = np.concatenate([np.full(new[y].sum(), y) for y in ys])
    dxy = cxy[pc]
    years = list(range(MB_FIRST, MB_LAST + 1))
    bbox = (cells.lon.min() - 1, cells.lat.min() - 1, cells.lon.max() + 1, cells.lat.max() + 1)
    dyn = A.dynamic_features(cells.cell_id.values, cxy, dxy, dyr, years, bbox)
    rows = []
    for t in years:  # past-mining features as in build_grid_dataset.py
        upto, now = dyr <= t, dyr == t
        f = pd.DataFrame({"cell_id": cells.cell_id.values, "year": t})
        cnt = np.bincount(pc[now], minlength=len(cxy))
        cum = np.bincount(pc[upto], minlength=len(cxy))
        f["mining_present"] = (cum > 0).astype(int)
        f["new_mining_t"] = cnt
        f["new_mining_within_10km_t"] = cKDTree(dxy[now]).query_ball_point(cxy, r=10_000, return_length=True)
        f["dist_nearest_mining_km"] = (cKDTree(dxy[upto]).query(cxy)[0] / 1000).round(2)
        f["label"] = new[t + 1].astype(int)
        f["frontier"] = (cum == 0).astype(int)
        rows.append(f)
    mb = pd.concat(rows, ignore_index=True).merge(dyn, on=["cell_id", "year"])
    mb = mb.merge(cells[["cell_id", "country"] + B.RIVERS], on="cell_id")
    amw = P[["cell_id", "year", "country", "label", "frontier"] + [c for c in B.FEATS if c in P]].copy()
    amw["src_mapbiomas"], mb["src_mapbiomas"] = 0, 1
    D = B.add_interactions(pd.concat([amw, mb], ignore_index=True))
    D["panel_label"], D["panel_frontier"], D["panel_dist"] = D.label, D.frontier, D.dist_nearest_mining_km
    return D


def check(cxy, cells):
    amw = amw_new(cxy)
    cm = mapbiomas_share(cxy)
    print("Mined by year (cells): AMW cumulative vs MapBiomas share > 0")
    acc = np.zeros(len(cxy), bool)
    for y in range(2018, 2024):
        acc |= amw[y]
        mb = cm[y] > 0
        print(f"  {y}: AMW {acc.sum():,}  MapBiomas {mb.sum():,}  both {(acc & mb).sum():,}  "
              f"AMW cells also in MapBiomas {(acc & mb).sum() / acc.sum():.1%}")
    print("\nNew mining, 2019-2023: MapBiomas share growth > thr vs AMW new detection (cell-years)")
    for thr in [0, 0.0005, 0.001, 0.002, 0.005, 0.01]:
        mbn = mapbiomas_new(cm, thr)
        tp = sum((mbn[y] & amw[y]).sum() for y in range(2019, 2024))
        npred = sum(mbn[y].sum() for y in range(2019, 2024))
        ntrue = sum(amw[y].sum() for y in range(2019, 2024))
        print(f"  thr {thr:<6}: MapBiomas new {npred:>6,}  AMW new {ntrue:>6,}  "
              f"precision {tp / max(npred, 1):.2f}  recall {tp / ntrue:.2f}")
    print("\nMapBiomas new-mining cells per year (thr = NEW_SHARE), by country:")
    mbn = mapbiomas_new(cm)
    t = pd.DataFrame({y: pd.Series(mbn[y]).groupby(cells.country).sum() for y in range(1986, 2024, 3)})
    print(t.to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--n-boot", type=int, default=100)
    ap.add_argument("--full", action="store_true", help="main basin model features (incl. river network)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    a.out = a.out or f"results/basin/history_results{'_full' if a.full else ''}.csv"
    P, cells, cxy = load_cells()
    if a.check:
        check(cxy, cells)
        return

    if a.full:
        D, feats = full_rows(P, cells, cxy), B.FEATS
    else:
        amw = features(amw_new(cxy), range(2019, 2025), cxy)
        mb = features(mapbiomas_new(mapbiomas_share(cxy)), range(MB_FIRST, MB_LAST + 1), cxy)
        amw["src_mapbiomas"], mb["src_mapbiomas"] = 0, 1
        D = pd.concat([amw, mb], ignore_index=True)
        D = D.join(cells[["cell_id", "country"] + STATIC], on="cell")
        D = B.add_interactions(D)
        # test labels and subsets come from the basin panel, so the test is identical to basin_eval.py
        ref = P[["cell_id", "year", "label", "frontier", "dist_nearest_mining_km"]].rename(
            columns={"label": "panel_label", "frontier": "panel_frontier", "dist_nearest_mining_km": "panel_dist"})
        D = D.merge(ref, on=["cell_id", "year"], how="left")
        feats = FEATS
    is_amw = D.src_mapbiomas == 0
    print(f"AMW cell labels match the panel: {(D.label[is_amw] == D.panel_label[is_amw]).mean():.4f}")
    print(f"training rows: AMW {is_amw.sum():,}, MapBiomas {(~is_amw).sum():,}; "
          f"MapBiomas positive rate {D.label[~is_amw].mean():.4f}, AMW {D.label[is_amw].mean():.4f}", flush=True)

    models = {"AMW only": (feats, False), "+ history": (feats, True),
              "+ history (flag)": (feats + ["src_mapbiomas"], True)}
    parts = []
    for t in B.YEARS:
        te = D[is_amw & (D.year == t)].copy()
        te["Distance"] = -te.panel_dist
        for name, (cols, hist) in models.items():
            tr = D[(is_amw & (D.year < t)) | (~is_amw if hist else False)]
            te[name] = R.mono_xgb(cols, tr.label).fit(tr[cols], tr.label).predict_proba(te[cols])[:, 1]
        parts.append(te)
        print(f"fold t={t} done", flush=True)
    d = pd.concat(parts, ignore_index=True)
    d["label"], d["frontier"] = d.panel_label, d.panel_frontier

    names = ["Distance"] + list(models)
    rng = np.random.default_rng(0)
    countries = [c for c in sorted(d.loc[d.label == 1, "country"].unique()) if c != "none"]
    rows = []
    for setting, mask in [("all cells", np.ones(len(d), bool)), ("never-mined cells", d.frontier == 1),
                          ("inside ring", d.panel_dist <= B.RING_KM)]:
        for country in ["all"] + countries:
            s = d[mask & ((d.country == country) if country != "all" else True)].reset_index(drop=True)
            npos = int(s.label.sum())
            if npos < B.MIN_POS:
                continue
            pt = {m: B.mean_ap(s, m) for m in names}
            boot = {m: [] for m in names}
            for w in B.boot_weights(s, a.n_boot, rng):
                for m in names:
                    boot[m].append(B.mean_ap(s, m, w))
            for m in names:
                g = np.array(boot[m]) - np.array(boot["AMW only"])
                rows.append({"setting": setting, "country": country, "model": m, "PR-AUC": pt[m],
                             "PR-AUC 95% low": np.percentile(boot[m], 2.5),
                             "PR-AUC 95% high": np.percentile(boot[m], 97.5),
                             "gain vs AMW only": pt[m] - pt["AMW only"], "gain 95% low": np.percentile(g, 2.5),
                             "gain 95% high": np.percentile(g, 97.5), "P(beats AMW only)": (g > 0).mean(),
                             "positives": npos})
        print(f"scored {setting}", flush=True)
    res = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    res.to_csv(a.out, index=False)
    pd.set_option("display.width", 250, "display.max_columns", 20)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
