"""
Step 9. Do the Peru findings hold across the whole Amazon? Run from the repository root:

  python src/basin_eval.py                 # basin panel (after steps 2-4 with --region basin)
  python src/basin_eval.py --region peru   # same analysis on the Peru panel, as a check

Three parts, all on feature years t = 2020..2024 (new mining in t+1 = 2021..2025):

1. Ring statistics (findings 1-2): for never-mined cells, the share of new mining within RING_KM
   of existing mining, the median distance, and the share of never-mined cell-years the ring covers.
2. Rolling evaluation (findings 3-4): train on years < t, test on t. Models are trained on the
   whole region ("pooled") and, for comparison, on each country alone ("country-only").
   PR-AUC (mean over test years) for all cells and never-mined cells, by country.
3. Inside the ring (finding 3): ring-trained models vs distance and persistence, with the paired
   gain over persistence.

Features are the ones available basin-wide: past mining, mining dynamics, river network and
river distances. Protected areas, poverty and gold geology are Peru-only and are left out,
so pooled-model numbers for Peru are not identical to the README's Peru-only results.

Uncertainty: bootstrap over cells (all years of a cell together). Each draw re-weights cells by
how often they are drawn instead of copying rows, which gives the same estimate faster.

Outputs (results/basin/): ring_stats.csv, rolling_results.csv, ring_results.csv
(with --region peru: peru_panel_ring_stats.csv, ...)
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import panel_io
import rolling_eval as R

RING_KM = 10
YEARS = range(2020, 2025)
RIVERS = ["dist_river_km", "dist_river_10cms_km", "dist_river_100cms_km"]
FEATS = R.HISTORY_FULL + R.DYNAMICS + R.RIVER_NET + RIVERS + ["near_mining_x_river"]
MIN_POS = 10  # report intervals only when a subset has at least this many positives


def add_interactions(p):
    p["near_mining_x_river"] = (np.exp(-p.dist_nearest_mining_km / 10)
                                * np.exp(-p.dist_river_10cms_km / 5))
    return p


def mean_ap(d, m, w=None):
    """PR-AUC averaged over test years; w = optional per-row bootstrap weights."""
    out = []
    for _, ix in d.groupby("year").indices.items():
        y = d.label.values[ix]
        ww = None if w is None else w[ix]
        if (y * (1 if ww is None else ww)).sum() > 0:
            out.append(average_precision_score(y, d[m].values[ix], sample_weight=ww))
    return np.mean(out) if out else np.nan


def boot_weights(d, n_boot, rng):
    """Yield per-row weights for a cell-level bootstrap."""
    codes, uniq = pd.factorize(d.cell_id)
    for _ in range(n_boot):
        draws = rng.multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)))
        yield draws[codes].astype(float)


def ring_stats(P):
    rows = []
    T = P[P.year.isin(YEARS) & (P.frontier == 1)]
    for country, g in [("all", T)] + list(T.groupby("country")):
        pos = g[g.label == 1]
        rows.append({"country": country, "never-mined positives": len(pos),
                     "within ring": int((pos.dist_nearest_mining_km <= RING_KM).sum()),
                     "share within ring": (pos.dist_nearest_mining_km <= RING_KM).mean() if len(pos) else np.nan,
                     "median distance km": pos.dist_nearest_mining_km.median(),
                     "ring share of never-mined cell-years": (g.dist_nearest_mining_km <= RING_KM).mean()})
    return pd.DataFrame(rows)


def fit_predict(tr, te, name):
    te[f"Logistic past mining ({name})"] = (R.logit().fit(R.prep(tr, R.HISTORY), tr.label)
                                           .predict_proba(R.prep(te, R.HISTORY))[:, 1])
    te[f"Logistic all ({name})"] = (R.logit().fit(R.prep(tr, FEATS), tr.label)
                                   .predict_proba(R.prep(te, FEATS))[:, 1])
    te[f"XGBoost all ({name})"] = R.mono_xgb(FEATS, tr.label).fit(tr[FEATS], tr.label).predict_proba(te[FEATS])[:, 1]
    return te


def rolling(P, countries, n_boot, rng):
    parts = []
    for t in YEARS:
        tr, te = P[P.year < t], P[P.year == t].copy()
        te["Baseline: distance"] = -te.dist_nearest_mining_km
        te = fit_predict(tr, te, "pooled")
        local = []
        for c in countries:  # same models trained on one country only
            trc, tec = tr[tr.country == c], te[te.country == c].copy()
            if trc.label.sum() >= MIN_POS:
                local.append(fit_predict(trc, tec, "country-only")[[c for c in tec.columns if "country-only" in c]])
        if local:
            te = te.join(pd.concat(local))
        parts.append(te)
        print(f"rolling fold t={t} done", flush=True)
    d = pd.concat(parts).reset_index(drop=True)
    models = [c for c in d.columns if c.startswith(("Baseline", "Logistic", "XGBoost"))]
    rows = []
    for country in ["all"] + countries:
        for subset in ["all cells", "never-mined cells"]:
            m_ = (d.country == country) if country != "all" else np.ones(len(d), bool)
            if subset == "never-mined cells":
                m_ = m_ & (d.frontier == 1)
            s = d[m_].reset_index(drop=True)
            ms = [m for m in models if s[m].notna().all()]
            npos = int(s.label.sum())
            pt = {m: mean_ap(s, m) for m in ms}
            boot = {m: [] for m in ms}
            if npos >= MIN_POS:
                for w in boot_weights(s, n_boot, rng):
                    for m in ms:
                        boot[m].append(mean_ap(s, m, w))
            base = np.array(boot["Baseline: distance"])
            for m in ms:
                b = np.array(boot[m])
                rows.append({"country": country, "subset": subset, "model": m, "PR-AUC": pt[m],
                             "PR-AUC 95% low": np.percentile(b, 2.5) if len(b) else np.nan,
                             "PR-AUC 95% high": np.percentile(b, 97.5) if len(b) else np.nan,
                             "P(PR-AUC > distance)": (b > base).mean() if len(b) else np.nan,
                             "cell-years": len(s), "positives": npos})
        print(f"rolling scored: {country}", flush=True)
    return pd.DataFrame(rows)


def ring(P, countries, n_boot, rng):
    parts = []
    for t in YEARS:
        in_ring = P.dist_nearest_mining_km <= RING_KM
        tr, te = P[(P.year < t) & in_ring], P[(P.year == t) & in_ring].copy()
        te["Distance"] = -te.dist_nearest_mining_km
        te["Persistence + distance"] = (te.new_mining_t + te.new_mining_within_10km_t * 1e-3
                                        - te.dist_nearest_mining_km * 1e-6)
        te["Logistic (ring-trained)"] = R.logit().fit(R.prep(tr, FEATS), tr.label).predict_proba(R.prep(te, FEATS))[:, 1]
        te["XGBoost (ring-trained)"] = R.mono_xgb(FEATS, tr.label).fit(tr[FEATS], tr.label).predict_proba(te[FEATS])[:, 1]
        parts.append(te)
    d = pd.concat(parts).reset_index(drop=True)
    models = ["Distance", "Persistence + distance", "Logistic (ring-trained)", "XGBoost (ring-trained)"]
    rows = []
    for country in ["all"] + countries:
        s = (d if country == "all" else d[d.country == country]).reset_index(drop=True)
        npos = int(s.label.sum())
        pt = {m: mean_ap(s, m) for m in models}
        boot = {m: [] for m in models}
        if npos >= MIN_POS:
            for w in boot_weights(s, n_boot, rng):
                for m in models:
                    boot[m].append(mean_ap(s, m, w))
        pers = np.array(boot["Persistence + distance"])
        for m in models:
            b = np.array(boot[m])
            ok = len(b) > 0
            ys = [g for _, g in s.groupby("year") if 0 < g.label.sum() < len(g)]
            rows.append({"country": country, "model": m, "PR-AUC": pt[m],
                         "PR-AUC 95% low": np.percentile(b, 2.5) if ok else np.nan,
                         "PR-AUC 95% high": np.percentile(b, 97.5) if ok else np.nan,
                         "ROC-AUC": np.mean([roc_auc_score(g.label, g[m]) for g in ys]) if ys else np.nan,
                         "gain vs persistence": pt[m] - pt["Persistence + distance"],
                         "gain 95% low": np.percentile(b - pers, 2.5) if ok else np.nan,
                         "gain 95% high": np.percentile(b - pers, 97.5) if ok else np.nan,
                         "P(beats persistence)": (b > pers).mean() if ok else np.nan,
                         "cell-years": len(s), "positives": npos, "base rate": s.label.mean()})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", choices=["peru", "basin"], default="basin")
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--parts", default="stats,rolling,ring")
    a = ap.parse_args()
    parts = a.parts.split(",")

    P = add_interactions(panel_io.read(panel_io.PATHS[a.region]["v3"]))
    if "country" not in P:
        P["country"] = "Peru"
    countries = sorted(P.loc[P.label == 1, "country"].unique())
    countries = [c for c in countries if c != "none"]
    os.makedirs("results/basin", exist_ok=True)
    out = lambda n: f"results/basin/{'' if a.region == 'basin' else 'peru_panel_'}{n}.csv"
    rng = np.random.default_rng(0)
    pd.set_option("display.width", 220, "display.max_columns", 20)

    if "stats" in parts:
        st = ring_stats(P)
        st.to_csv(out("ring_stats"), index=False)
        print(st.round(3).to_string(index=False))
    if "rolling" in parts:
        res = rolling(P, countries, a.n_boot, rng)
        res.to_csv(out("rolling_results"), index=False)
        print(res.round(3).to_string(index=False))
    if "ring" in parts:
        res = ring(P, countries, a.n_boot, rng)
        res.to_csv(out("ring_results"), index=False)
        print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
