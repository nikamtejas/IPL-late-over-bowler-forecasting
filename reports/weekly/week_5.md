# Week 5: random forest

## What was done

- `model.py` (`make train`):
  - A scikit-learn Pipeline: the first step selects the 26 `build_features` columns by name (booleans as 0/1),
    the second is a `RandomForestRegressor` with the squared-error criterion and the seed from `config.yaml`.
    No other feature path is used.
  - Grid search over `max_depth` [4, 6, 8, unlimited] x `n_estimators` [200, 500] x `min_samples_leaf`
    [20, 50, 100] (24 settings, from `config.yaml`). Each setting is fitted on the three expanding
    validation folds and ranked by mean validation MAE. Ties go to the simpler setting.
    Every setting and its MAE per fold is in `reports/grid_results.csv`.
  - The best setting is refitted on train + validation (2008-2024, 5,361 rows) and saved to
    `models/random_forest.joblib`. `models/random_forest.json` records the feature list, the parameters,
    the SHA-256 of `config.yaml`, the training seasons and the scikit-learn version. `load_model()` refuses
    to load if the feature list, config or scikit-learn version differs.
  - `reports/validation_model.json`: validation MAE of baseline A, baseline B and the forest per fold, by
    over (15-20) and overall. It also scores the same forest setting given only baseline B's five
    scoreboard columns, to show where the gain comes from.
- Chart `reports/figures/validation_mae_by_over.png` (A, B and the forest for each over and overall).
- `schemas.py`: a CSV writer/reader validated like the Parquet tables, the grid-results schema and the
  keys of the two new JSON files.
- Tests: 71 pass (6 new). They cover every setting scored on every fold, the CSV round trip, no forest ever
  fitted on a test match (every fit is recorded and checked), every validation row scored once, identical
  predictions after reloading, refusal to load after a config change, and deterministic training.
- **The test set was not opened.** All rows come from `splits.fold_rows` / `splits.development_rows`.

## Results: validation MAE (runs per over)

Best setting: `max_depth` 4, 500 trees, `min_samples_leaf` 20.

| fold | validate on | A: bowler history | B: scoreboard | Random forest |
|---|---|---|---|---|
| 1 | 2022 | 3.93 | 3.91 | **3.80** |
| 2 | 2023 | 4.23 | 4.09 | **3.94** |
| 3 | 2024 | 4.53 | 4.31 | **4.07** |
| **mean of folds** | | 4.23 | 4.10 | **3.93** |

By over (all validation rows pooled):

| over | rows | A | B | Random forest |
|---|---|---|---|---|
| 15 | 204 | 3.69 | 3.64 | 3.61 |
| 16 | 201 | 4.42 | 4.30 | 4.29 |
| 17 | 193 | 4.10 | 3.84 | 3.82 |
| 18 | 185 | 4.18 | 4.06 | 3.90 |
| 19 | 170 | 4.36 | 4.11 | 3.69 |
| 20 | 140 | 4.76 | 4.85 | 4.37 |

**The forest beats both baselines in every fold**, by 0.17 runs per over on average against B and
0.30 against A.

## What the gain comes from

The same forest given only the five scoreboard columns scores **3.94**. With all 26 features it scores
**3.93**. So almost all of the gain over baseline B (0.16 of 0.17) comes from modelling the scoreboard
non-linearly, not from player history. Adding bowler and batter history improves the forest by only
**0.009** runs per over.

The gain is largest in overs 19 and 20. There, a chase often ends partway through the over once the
target is reached, so few runs are needed and few are scored. A forest learns that cap from `runs_needed`.
A Poisson regression (a smooth, log-linear curve) and a bowler's average can't.

On validation, then, the answer to the research question so far is: **match context helps a lot, but
mostly through the scoreboard, not through who is bowling.** Week 6 tests this once on the held-out
seasons, with bootstrap intervals and permutation importance.

## Observations

- The grid is flat: the 24 settings range from 3.934 to 3.950. The chosen setting is the shallowest, which
  fits a noisy 6-ball label with weak per-player signal.
- The forest under-predicts less than the baselines (mean prediction 9.1-9.5 against actual 9.5-9.9), but
  it still under-predicts by 0.3-0.5 runs per over. It picks up some of the rise in scoring through
  `target` and `runs_scored`, which are higher in recent seasons.
- Validation error still grows each season (3.80, 3.94, 4.07).

## Decisions to review

1. **Grid values.** The settings were chosen in advance and left as they were after the results; the
   flat grid suggests that widening it would not matter.
2. **Scoreboard-only comparison.** It was added because it answers the research question directly.
   It is reported, not used to choose the model.
3. **The forest predicts the mean** (squared error) and is scored by MAE, as the plan specifies. A
   median-based model would match MAE better, but it was not tried, to keep the comparison with the plan.
4. **The model file is not committed** (`models/` is in `.gitignore`); `make train` rebuilds it in about
   90 seconds with identical predictions (fixed seed).

## Next steps (week 6)

`evaluate.py --final`: one run on the 2025-2026 test seasons. Test MAE for A, B and the forest overall, by over,
by low vs normal history and for overs where the chase ended. Whole-match bootstrap intervals for
MAE(RF) - MAE(A) and MAE(RF) - MAE(B), permutation importance, the 10 biggest misses and `reports/results.json`.
