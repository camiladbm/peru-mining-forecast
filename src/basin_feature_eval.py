"""
Do extra feature groups improve the Amazon-wide model?

Feature sets (choose with --sets, comma-separated)
  base                 the basin features used in basin_eval.py
  +loss                base + forest loss up to year t (add_forest_loss.py)
  +loss (lag)          base + forest loss up to year t-1 only (excludes clearing in t, part of which may be the
                       mining itself seen earlier by Hansen than by Amazon Mining Watch)
  +quick               base + gold interaction, country indicators, border distance, nearest-river size
                       (add_quick_features.py)
  +quick+loss          +quick + forest loss up to t
  +quick+loss (lag)    +quick + forest loss up to t-1
  +raisg               base + mining concessions and indigenous territories (add_raisg_features.py)
  +raisg+loss (lag)    +raisg + forest loss up to t-1
  +terrain             base + elevation, slope, local relief, flat lowland share (add_terrain_features.py)
  +terrain+loss (lag)  +terrain + forest loss up to t-1
  +history             base + MapBiomas mining history up to t-1 (add_history_features.py)
  +history+loss (lag)  +history + forest loss up to t-1
  history only         MapBiomas mining history up to t-1 alone, no Amazon Mining Watch features
                       (labels are still Amazon Mining Watch)

Same rolling design as basin_eval.py (feature years 2020..2024, train on years < t). Three settings:
  all cells / never-mined cells   models trained on all cells of the basin (pooled)
  inside ring                     models trained on cells within 10 km of existing mining
Metric: PR-AUC (mean over test years). Paired bootstrap over cells: gain of each model over the same model
type with base features, for the whole basin and each country with >= 10 positives.

Run from the repository root (after add_forest_loss.py and add_quick_features.py):
  python src/basin_feature_eval.py                                   # forest loss
      -> results/basin/forest_loss_results.csv
  python src/basin_feature_eval.py --sets "base,+quick,+quick+loss,+quick+loss (lag)" \
      --out results/basin/quick_features_results.csv
  python src/basin_feature_eval.py --sets "base,+raisg,+raisg+loss (lag)" --out results/basin/raisg_results.csv
  python src/basin_feature_eval.py --sets "base,+terrain,+terrain+loss (lag)" --out results/basin/terrain_results.csv
  python src/basin_feature_eval.py --sets "base,+history,+history+loss (lag)" --out results/basin/history_feature_results.csv
  python src/basin_feature_eval.py --sets "base,+history,history only" --out results/basin/history_only_results.csv
"""
import argparse
import os

import numpy as np
import pandas as pd

import basin_eval as B
import panel_io
import rolling_eval as R

LOSS = ["loss_ha_t", "loss_ha_3yr", "loss_10km_ha_t", "loss_10km_ha_3yr", "loss_ha_cum"]
LOSS_LAG = [c + "_lag" for c in LOSS]
QUICK = ["near_mining_x_gold", "dist_border_km", "river_order", "river_flow_cms", "river_upland_km2"]
RAISG = ["concession_share", "dist_concession_km", "indigenous_share", "dist_indigenous_km"]
TERRAIN = ["elevation_m", "mean_slope_deg", "local_relief_m", "share_flat_lowland"]
HISTORY = ["mb_share_lag", "mb_share_10km_lag", "mb_dist_mined_km", "mb_years_mined_10km",
           "mb_growth_20km_5yr", "mb_growth_20km_since_2000"]
ALL_SETS = {"base": [], "+loss": LOSS, "+loss (lag)": LOSS_LAG, "+quick": QUICK,
            "+quick+loss": QUICK + LOSS, "+quick+loss (lag)": QUICK + LOSS_LAG,
            "+raisg": RAISG, "+raisg+loss (lag)": RAISG + LOSS_LAG,
            "+terrain": TERRAIN, "+terrain+loss (lag)": TERRAIN + LOSS_LAG,
            "+history": HISTORY, "+history+loss (lag)": HISTORY + LOSS_LAG,
            "history only": HISTORY}
STANDALONE = {"history only"}  # sets used without the base features
SETS = {}  # filled in main(): name -> feature list


def prep(df, cols):
    X = R.prep(df, cols)
    for c in cols:
        if c.startswith(("loss_", "river_flow", "river_upland")) or c == "mb_dist_mined_km":
            X[c] = np.log1p(X[c])
    return X


def add_quick(P, countries):
    P["near_mining_x_gold"] = np.exp(-P.dist_nearest_mining_km / 10) * P.gold_price / 1000
    dummies = []
    for c in countries:
        col = "country_" + c.lower().replace(" ", "_")
        P[col] = (P.country == c).astype(int)
        dummies.append(col)
    return P, dummies


def predict(tr, te):
    for name, cols in SETS.items():
        te[f"Logistic {name}"] = R.logit().fit(prep(tr, cols), tr.label).predict_proba(prep(te, cols))[:, 1]
        te[f"XGBoost {name}"] = R.mono_xgb(cols, tr.label).fit(tr[cols], tr.label).predict_proba(te[cols])[:, 1]
    te["Distance"] = -te.dist_nearest_mining_km
    return te


def score(d, setting, countries, n_boot, rng):
    models = ["Distance"] + [f"{m} {s}" for m in ("Logistic", "XGBoost") for s in SETS]
    rows = []
    for country in ["all"] + countries:
        s = (d if country == "all" else d[d.country == country]).reset_index(drop=True)
        npos = int(s.label.sum())
        if npos < B.MIN_POS:
            continue
        pt = {m: B.mean_ap(s, m) for m in models}
        boot = {m: [] for m in models}
        for w in B.boot_weights(s, n_boot, rng):
            for m in models:
                boot[m].append(B.mean_ap(s, m, w))
        for m in models:
            b = np.array(boot[m])
            kind = m.split(" ")[0]
            ref = "Distance" if kind == "Distance" else f"{kind} base"
            g = b - np.array(boot[ref])
            row = {"setting": setting, "country": country, "model": m, "PR-AUC": pt[m],
                   "PR-AUC 95% low": np.percentile(b, 2.5), "PR-AUC 95% high": np.percentile(b, 97.5),
                   "gain vs base": pt[m] - pt[ref], "gain 95% low": np.percentile(g, 2.5),
                   "gain 95% high": np.percentile(g, 97.5), "P(beats base)": (g > 0).mean(),
                   "cell-years": len(s), "positives": npos}
            if "+quick+" in m and f"{kind} +quick" in boot:  # forest loss on top of the quick features
                gq = b - np.array(boot[f"{kind} +quick"])
                row.update({"gain vs +quick": pt[m] - pt[f"{kind} +quick"],
                            "gain vs +quick 95% low": np.percentile(gq, 2.5),
                            "gain vs +quick 95% high": np.percentile(gq, 97.5)})
            rows.append(row)
        print(f"scored {setting}: {country}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=100)
    ap.add_argument("--sets", default="base,+loss,+loss (lag)")
    ap.add_argument("--out", default="results/basin/forest_loss_results.csv")
    a = ap.parse_args()
    names = [x.strip() for x in a.sets.split(",")]
    quick = any("quick" in n for n in names)

    raisg = any("raisg" in n for n in names)
    terrain = any("terrain" in n for n in names)
    history = any("history" in n for n in names)
    v = 8 if history else 7 if terrain else 6 if raisg else 5 if quick else 4
    src = f"data/basin_mining_grid_panel_v{v}.parquet"
    P = B.add_interactions(panel_io.read(src))
    countries = [c for c in sorted(P.loc[P.label == 1, "country"].unique()) if c != "none"]
    dummies = []
    if quick:
        P, dummies = add_quick(P, countries)
    for n in names:
        SETS[n] = ([] if n in STANDALONE else B.FEATS) + ALL_SETS[n] + (dummies if "quick" in n else [])

    # Diagnostic: how often do never-mined positives already show forest loss in year t?
    f = P[P.year.isin(B.YEARS) & (P.frontier == 1)]
    print("never-mined cells with forest loss in the cell in year t, by label:")
    print(f.groupby("label")[["loss_ha_t", "loss_ha_t_lag"]].agg(lambda s: (s > 0).mean()).round(3))

    pooled, ring = [], []
    for t in B.YEARS:
        tr, te = P[P.year < t], P[P.year == t].copy()
        pooled.append(predict(tr, te))
        inr = P.dist_nearest_mining_km <= B.RING_KM
        ring.append(predict(P[(P.year < t) & inr], P[(P.year == t) & inr].copy()))
        print(f"fold t={t} done", flush=True)
    pooled, ring = pd.concat(pooled).reset_index(drop=True), pd.concat(ring).reset_index(drop=True)

    rng = np.random.default_rng(0)
    rows = score(pooled, "all cells", countries, a.n_boot, rng)
    rows += score(pooled[pooled.frontier == 1], "never-mined cells", countries, a.n_boot, rng)
    rows += score(ring, "inside ring", countries, a.n_boot, rng)
    res = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    res.to_csv(a.out, index=False)
    pd.set_option("display.width", 250, "display.max_columns", 20)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
