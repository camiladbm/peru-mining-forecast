# Forecasting New Gold Mining Across the Amazon

Can free public data predict **where new gold mining will appear next year** anywhere in the Amazon?

This is a separate model from the Peru study in [README.md](README.md). It uses the same pipeline, labels and
evaluation design, but covers the whole area mapped by Amazon Mining Watch: 9 countries, 329,480 cells of
5 km × 5 km, 2019–2024, 1,976,880 cell-years.

## Main findings

1. **New mining appears close to existing mining across the Amazon, but less tightly than in Peru.**
   76% of new mining in never-mined cells (1,387 of 1,824) lies within 10 km of existing mining. The median
   distance is 4.5 km. In Peru the share is 90%. In Bolivia it is 36%, with a median distance of 26 km.
2. **The 10 km ring narrows the search much less in some countries.** Basin-wide, the ring covers 3.9% of
   never-mined land. In French Guiana it covers 25% and in Guyana 18%, so in those countries it is a weak filter.
3. **Inside the ring, a model beats simple rules in every country with enough data.** Basin-wide PR-AUC is
   0.771 for XGBoost, against 0.722 for last year's expansion and 0.634 for distance. The gain over last year's
   expansion is +0.048 (95% CI +0.045 to +0.052), and is between +0.02 and +0.08 in each country.
4. **In never-mined cells, models beat distance across the basin, but skill is low.** Basin-wide PR-AUC is
   0.102 against 0.072 for distance (0.106 for XGBoost with all basin features), and the model is ahead in every
   bootstrap draw. The gain is clear in
   Brazil and Venezuela but not significant in the smaller countries. A PR-AUC around 0.1 means most of the
   cells ranked highest still get no new mining.
5. **Training on the whole basin helps Peru slightly, but does not overturn the Peru result.** On exactly
   the same Peruvian cells and labels (grid check below), the basin-trained XGBoost reaches PR-AUC 0.898 on all
   cells, against 0.884 for the best Peru-only model (gain +0.014, 95% CI above zero). On Peru's never-mined cells it
   reaches 0.208 against 0.166 for distance, but the 95% interval of the gain includes zero (−0.017 to +0.092).

## Results

All results come from a rolling evaluation on future years (feature years 2020–2024, so new mining in
2021–2025). Intervals come from a bootstrap over cells with 100 draws. "France" is French Guiana.

### 10 km ring statistics (never-mined cells)

| | Basin | Brazil | Venezuela | Guyana | Peru | Ecuador | Suriname | Bolivia | Fr. Guiana |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Never-mined positives | 1,824 | 1,096 | 169 | 180 | 121 | 84 | 73 | 50 | 44 |
| Share within 10 km | **76%** | 74% | 69% | 87% | 90% | 76% | 93% | 36% | 93% |
| Median distance (km) | 4.5 | 4.5 | 5.2 | 3.9 | 4.4 | 5.6 | 3.9 | 25.8 | 3.7 |
| Ring share of never-mined land | 3.9% | 3.8% | 8.9% | 18% | 1.5% | 3.7% | 7.5% | 1.4% | 25% |

### All cells (PR-AUC, models trained on the whole basin)

| | Distance | Logistic, past mining | Logistic, all features | XGBoost, all features (95% CI) | Positives |
| --- | --- | --- | --- | --- | --- |
| Basin | 0.619 | 0.736 | 0.739 | **0.747** (0.740–0.756) | 16,380 |
| Brazil | 0.573 | 0.693 | 0.696 | **0.701** (0.686–0.714) | 8,141 |
| Guyana | 0.667 | 0.753 | 0.762 | **0.767** (0.744–0.784) | 2,902 |
| Suriname | 0.785 | 0.861 | 0.861 | **0.872** (0.854–0.891) | 1,693 |
| Venezuela | 0.567 | 0.687 | 0.684 | **0.702** (0.674–0.742) | 1,330 |
| Peru | 0.817 | 0.890 | 0.891 | **0.898** (0.876–0.917) | 1,208 |
| French Guiana | 0.436 | 0.592 | 0.607 | **0.613** (0.560–0.662) | 580 |
| Ecuador | 0.640 | **0.676** | 0.674 | 0.668 (0.589–0.746) | 265 |
| Bolivia | 0.486 | 0.613 | 0.611 | **0.619** (0.555–0.706) | 245 |

XGBoost beats distance in every bootstrap draw basin-wide and in each country except Ecuador (94% of draws).
Most of the skill comes from the five past-mining features: XGBoost with all features adds 0.01–0.02 over
logistic regression on past mining alone. Colombia (15 positives) is left out as too small.

### Inside the 10 km ring (PR-AUC)

| | Distance | Last year's expansion + distance | XGBoost, ring-trained | Gain vs last year's expansion (95% CI) |
| --- | --- | --- | --- | --- |
| Basin | 0.634 | 0.722 | **0.771** | +0.048 (+0.045 to +0.052) |
| Brazil | 0.591 | 0.687 | **0.731** | +0.044 (+0.038 to +0.050) |
| Guyana | 0.671 | 0.730 | **0.777** | +0.047 (+0.037 to +0.055) |
| Venezuela | 0.587 | 0.651 | **0.734** | +0.083 (+0.070 to +0.093) |
| Suriname | 0.786 | 0.852 | **0.875** | +0.023 (+0.017 to +0.031) |
| Peru | 0.824 | 0.879 | **0.907** | +0.028 (+0.021 to +0.035) |
| French Guiana | 0.438 | 0.583 | **0.622** | +0.038 (+0.018 to +0.062) |
| Ecuador | 0.685 | 0.652 | **0.732** | +0.080 (+0.057 to +0.115) |
| Bolivia | 0.555 | 0.650 | **0.721** | +0.071 (+0.043 to +0.104) |

### Never-mined cells (PR-AUC, model trained on the whole basin)

| | Distance | Logistic, past mining | P(beats distance) | Positives |
| --- | --- | --- | --- | --- |
| Basin | 0.072 | **0.102** | 1.00 | 1,824 |
| Brazil | 0.079 | **0.103** | 0.99 | 1,096 |
| Venezuela | 0.060 | **0.111** | 0.98 | 169 |
| Guyana | 0.095 | 0.121 | 0.91 | 180 |
| Peru | 0.168 | 0.170 | 0.55 | 121 |
| Ecuador | 0.196 | 0.233 | 0.90 | 84 |
| Suriname | 0.117 | 0.159 | 0.94 | 73 |
| Bolivia | 0.016 | 0.023 | 0.87 | 50 |
| French Guiana | 0.069 | 0.117 | 0.96 | 44 |

### Grid check: basin model vs Peru-only models on identical Peruvian cells

The basin grid is aligned with the Peru grid. All 38,493 Peruvian cells match exactly, and labels agree on
99.999% of cell-years. All models are scored on the Peru study's own cells and labels.

| | All cells | Never-mined cells | Never-mined gain vs distance (95% CI) |
| --- | --- | --- | --- |
| Distance | 0.817 | 0.166 | — |
| Best Peru-only model | 0.884 | 0.153 | −0.013 |
| Basin-trained logistic, basin features | 0.890 | **0.210** | +0.043 (−0.020 to +0.102) |
| Basin-trained XGBoost, basin features | **0.898** | 0.208 | +0.042 (−0.017 to +0.092) |

### Adding forest loss (Hansen Global Forest Change v1.13)

Five features per cell and year: loss in the cell in year t and over t−2..t, the same within 10 km, and
total loss since 2001. A lagged version uses only loss up to t−1. Clearing in year t may be the mining
itself, seen by Hansen before Amazon Mining Watch flags it in t+1, so the lagged version measures real
forecasting and the difference between the two measures earlier detection.

78% of never-mined cells that get new mining already show forest loss in year t, against 44% of those that
don't (67% against 44% with the lag).

PR-AUC, models trained on the whole basin (gain vs the same model without forest loss, 95% CI):

| Setting | Base (XGBoost) | + loss up to t | + loss up to t−1 only |
| --- | --- | --- | --- |
| All cells | 0.747 | 0.751 (+0.004, +0.002 to +0.006) | 0.744 (−0.003) |
| Inside ring | 0.771 | 0.780 (+0.009, +0.007 to +0.010) | 0.772 (+0.001, n.s.) |
| Never-mined cells | 0.106 | **0.126** (+0.020, +0.013 to +0.026) | 0.114 (+0.008, +0.003 to +0.014) |

Never-mined cells by country (XGBoost, + loss up to t): Brazil +0.023, Venezuela +0.025,
French Guiana +0.048 (all with 95% CI above zero); Guyana +0.032 (CI just touches zero); Peru −0.023 (n.s.). Logistic regression gains little from these
features; the gain appears only with XGBoost.

**Reading:** more than half of the gain on never-mined cells (+0.020 to +0.008) disappears when year-t loss is excluded. Forest loss
mostly helps detect new mining sooner, not predict it. The remaining forecasting gain (+0.008) is small but
significant, mainly in Brazil (+0.010). Earlier detection is still useful for patrols, but it is a different claim
from forecasting. For operational use, Hansen's yearly data arrives months after the year ends, so near-real-time
alerts (GLAD, RADD) would be the practical source.

### Adding quick-win features

Five more features plus one indicator per country: closeness to mining × gold price, distance to an
international land border (Natural Earth), and the Strahler order, mean flow and drainage area of the nearest
river reach (HydroRIVERS).

PR-AUC, XGBoost trained on the whole basin (gain vs base features, 95% CI):

| Setting | Base | + quick | + quick + loss up to t | + quick + loss up to t−1 only |
| --- | --- | --- | --- | --- |
| All cells | 0.747 | 0.744 (−0.003) | 0.749 (+0.002, n.s.) | 0.744 (−0.003) |
| Inside ring | 0.771 | 0.770 (0.000) | 0.779 (+0.008, +0.007 to +0.010) | 0.771 (0.000) |
| Never-mined cells | 0.106 | 0.112 (+0.006, +0.000 to +0.011) | **0.132** (+0.026, +0.018 to +0.033) | 0.121 (+0.015, +0.008 to +0.022) |

**Reading:** the quick wins alone add almost nothing. They help a little on never-mined cells and slightly
lower PR-AUC elsewhere; with logistic regression they lower all-cells PR-AUC by 0.009. Combined with forest
loss, they give the best model for never-mined cells (0.132, against 0.072 for distance). The forecasting-only
version (loss up to t−1) reaches 0.121, about twice the gain from lagged forest loss alone (+0.015 against +0.008).
By country, the forecasting-only gain is significant in Brazil (+0.018) and Venezuela (+0.026). No feature set
improves Peru's never-mined cells.

Full tables: `results/basin/ring_stats.csv`, `results/basin/rolling_results.csv`,
`results/basin/ring_results.csv`, `results/basin/grid_check.csv`, `results/basin/forest_loss_results.csv`,
`results/basin/quick_features_results.csv`.

## Method

- **Unit, label, rolling design, models:** as in the Peru study (see [README.md](README.md)).
- **Country:** the country of each cell center, from Natural Earth borders.
- **Features:** only those available basin-wide. These are past mining, mining dynamics, the river network,
  distance to rivers of three sizes, and a mining × river interaction (27 features).
- **Left out:** the Peru-only features (SERNANP protected areas, INEI poverty and population, INGEMMET gold
  geology). `near_mining_x_gold` (closeness to mining × gold price) was also left out, although it could be
  computed basin-wide.
- **Pooled and country-only models:** "pooled" models are trained on all countries, "country-only" models on
  one country. Full results for both are in `results/basin/rolling_results.csv`.
- **Grid:** aligned with the Peru grid, so Peruvian cells are identical in both studies.

## How to reproduce

After steps 1–5 of the Peru study (step 1 also downloads the country borders):

```bash
python src/build_grid_dataset.py --region basin    # ~1 min
python src/add_geo_features.py --region basin      # river distances
python src/add_dynamic_features.py --region basin  # ~1 min
python src/basin_eval.py --n-boot 100              # ring statistics, rolling and ring evaluation (~10 min)
python src/basin_grid_check.py                     # basin model vs Peru-only models on Peruvian cells (~10 min)
python src/add_forest_loss.py                      # Hansen forest loss: downloads ~1 GB of tiles
python src/basin_feature_eval.py                   # base vs + forest loss vs + lagged forest loss (~25 min)
python src/add_quick_features.py                   # border distance, nearest-river size
python src/basin_feature_eval.py --sets "base,+quick,+quick+loss,+quick+loss (lag)" \
    --out results/basin/quick_features_results.csv  # quick-win features, alone and with forest loss
```

The basin panels are saved as Parquet in `data/`.

## Limitations

- **Colombia** has only 53 detections in all years, which suggests a gap in detector coverage. It is too small
  to evaluate.
- **Brazil's detections drop sharply in 2024** (4,595 against 8,000–11,000 in earlier years). This may be
  real, for example after enforcement on Yanomami lands from 2023, or may come from a change in the detector.
- **The labels come from a satellite model**, as in the Peru study, so they include legal mining and some
  false positives.
- **There is no basin-wide gold geology**, so the Peru finding that geology adds nothing beyond distance
  cannot be tested here.
- **The bootstrap uses 100 draws** (the Peru study uses 200).
- **Forest loss is counted on ~1 km blocks** assigned to 5 km cells by block center, so cell totals are
  approximate (up to ~20% above the cell area at most).
