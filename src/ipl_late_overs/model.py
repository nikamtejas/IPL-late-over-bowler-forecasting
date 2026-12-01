"""Stage: train. Random forest on the build_features matrix, tuned on the validation folds only.

1. Grid search: every setting in config model.random_forest.grid is fitted on each expanding
   validation fold; the setting with the lowest mean validation MAE over folds wins
   (ties go to the simpler setting: fewer trees, larger leaves, shallower trees).
2. The winning setting is refitted on train + validation and saved with joblib, together with
   the feature list and the config.yaml hash it was trained under.
3. Validation MAE of baseline A, baseline B and the forest, per fold and by over (15-20), plus
   the same forest setting given only baseline B's scoreboard columns. That last comparison shows
   how much of the forest's gain comes from player history rather than a non-linear scoreboard.

The test seasons are never read: rows come only from splits.fold_rows / splits.development_rows.
"""

from __future__ import annotations

import itertools
import logging

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from . import baselines, config, features, schemas, splits

log = logging.getLogger(__name__)

PARAM_NAMES = ("max_depth", "n_estimators", "min_samples_leaf")


def select_features(X: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """First pipeline step: the model's columns, in a fixed order, as floats (booleans -> 0/1)."""
    missing = [c for c in columns if c not in X.columns]
    assert not missing, f"feature columns missing: {missing}"
    return X[columns].astype(float).to_numpy()


def pipeline(params: dict, columns: list[str] | None = None) -> Pipeline:
    """The forest on every build_features column (or on `columns`, for the scoreboard-only comparison)."""
    c = config.load_config()["model"]["random_forest"]
    return Pipeline([
        ("features", FunctionTransformer(select_features, kw_args={"columns": columns or features.feature_columns()})),
        ("rf", RandomForestRegressor(criterion=c["criterion"], n_jobs=c["n_jobs"],
                                     random_state=config.load_config()["seed"], **params)),
    ])


def grid_settings() -> list[dict]:
    g = config.load_config()["model"]["random_forest"]["grid"]
    return [dict(zip(PARAM_NAMES, v)) for v in itertools.product(*(g[p] for p in PARAM_NAMES))]


def _label(df: pd.DataFrame) -> np.ndarray:
    return df["label_runs_in_over"].to_numpy(dtype=float)


def grid_search(X: pd.DataFrame) -> tuple[pd.DataFrame, dict, dict[int, np.ndarray]]:
    """(grid table, best params, best setting's validation predictions per fold)."""
    fold_data = list(splits.fold_rows(X))
    rows, preds = [], {}
    for params in grid_settings():
        row, p = dict(params), {}
        for f, tr, va in fold_data:
            assert tr["season"].max() < va["season"].min(), "fold trains on the future"
            p[f.fold] = pipeline(params).fit(tr, _label(tr)).predict(va)
            row[f"mae_fold_{f.fold}"] = baselines.mae(_label(va), p[f.fold])
        row["mean_mae"] = float(np.mean([row[f"mae_fold_{f.fold}"] for f, _, _ in fold_data]))
        rows.append(row)
        preds[tuple(params.values())] = p
        log.info("%s -> mean validation MAE %.4f", params, row["mean_mae"])
    grid = pd.DataFrame(rows)
    # Tie-break toward the simpler model. Unlimited depth (None) counts as deepest.
    order = grid.assign(_depth=grid["max_depth"].fillna(np.inf)).sort_values(
        ["mean_mae", "n_estimators", "min_samples_leaf", "_depth"], ascending=[True, True, False, True])
    grid = grid.loc[order.index].reset_index(drop=True)
    grid["rank"] = np.arange(1, len(grid) + 1)
    best = {p: (None if pd.isna(grid.loc[0, p]) else int(grid.loc[0, p])) for p in PARAM_NAMES}
    return grid, best, preds[tuple(best.values())]


def compare(X: pd.DataFrame, best: dict, rf_preds: dict[int, np.ndarray]) -> dict:
    """Validation MAE of A, B and the forest: per fold, pooled by over, and overall."""
    cols = baselines.baseline_b_features()
    fold_rows, pooled = [], []
    for f, tr, va in splits.fold_rows(X):
        b = baselines.baseline_b().fit(tr[cols].astype(float), _label(tr))
        y = _label(va)
        pa, pb, prf = baselines.baseline_a(va), b.predict(va[cols].astype(float)), rf_preds[f.fold]
        psb = pipeline(best, columns=cols).fit(tr, _label(tr)).predict(va)
        assert len(prf) == len(va)
        fold_rows.append({
            "fold": f.fold, "validation_season": f.validation_season, "validation_rows": len(va),
            "mae_baseline_a": baselines.mae(y, pa), "mae_baseline_b": baselines.mae(y, pb),
            "mae_random_forest": baselines.mae(y, prf), "mae_random_forest_scoreboard_only": baselines.mae(y, psb),
            "mean_label": float(y.mean()), "mean_pred_random_forest": float(prf.mean()),
        })
        pooled.append(pd.DataFrame({"over_number": va["over_number"].to_numpy(), "y": y, "a": pa, "b": pb, "rf": prf, "sb": psb}))
    pooled = pd.concat(pooled, ignore_index=True)
    val_seasons = [f.validation_season for f in splits.folds()]
    assert len(pooled) == int(splits.development_rows(X)["season"].isin(val_seasons).sum()), \
        "every validation row must be scored exactly once"
    err = lambda d, k: float(np.mean(np.abs(d["y"] - d[k])))  # noqa: E731
    by_over = [{"over_number": int(n), "rows": len(d), "mean_label": float(d["y"].mean()),
                "mae_baseline_a": err(d, "a"), "mae_baseline_b": err(d, "b"), "mae_random_forest": err(d, "rf"),
                "mae_random_forest_scoreboard_only": err(d, "sb")}
               for n, d in pooled.groupby("over_number")]
    models = {"baseline_a": "a", "baseline_b": "b", "random_forest": "rf", "random_forest_scoreboard_only": "sb"}
    m = {k: float(np.mean([r[f"mae_{k}"] for r in fold_rows])) for k in models}
    best_baseline = min(("baseline_a", "baseline_b"), key=m.get)
    summary = {
        **{f"mean_fold_mae_{k}": v for k, v in m.items()},
        **{f"pooled_mae_{k}": err(pooled, c) for k, c in models.items()},
        "best_baseline": best_baseline,
        "random_forest_minus_best_baseline": m["random_forest"] - m[best_baseline],
        "gain_from_non_scoreboard_features": m["random_forest_scoreboard_only"] - m["random_forest"],
        "random_forest_beats_both_baselines": bool(m["random_forest"] < min(m["baseline_a"], m["baseline_b"])),
        "folds_where_random_forest_beats_both": int(sum(r["mae_random_forest"] < min(r["mae_baseline_a"], r["mae_baseline_b"]) for r in fold_rows)),
    }
    return {"best_params": best, "folds": fold_rows, "by_over": by_over, "summary": summary}


def train_final(X: pd.DataFrame, best: dict) -> tuple[Pipeline, dict]:
    """Refit the chosen setting on train + validation (never test) and describe it."""
    dev = splits.development_rows(X)
    model = pipeline(best).fit(dev, _label(dev))
    meta = {
        "model_file": config.path("model").name,
        "features": features.feature_columns(),
        "params": best,
        "config_sha256": config.config_hash(),
        "trained_on": {"seasons": sorted(int(s) for s in dev["season"].unique()), "rows": len(dev),
                       "matches": int(dev["match_id"].nunique())},
        "sklearn_version": sklearn.__version__,
    }
    return model, meta


def save_model(model: Pipeline, meta: dict) -> None:
    p = config.path("model")
    p.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, p)
    schemas.write_json(meta, schemas.MODEL_META_KEYS, config.path("model_meta"))


def load_model() -> tuple[Pipeline, dict]:
    """The saved forest. Fails if it was trained on other features or under another config.yaml."""
    meta = schemas.read_json(config.path("model_meta"), schemas.MODEL_META_KEYS)
    assert meta["features"] == features.feature_columns(), "saved model uses a different feature list; run `make train`"
    assert meta["config_sha256"] == config.config_hash(), "config.yaml changed since the model was trained; run `make train`"
    assert meta["sklearn_version"] == sklearn.__version__, f"model saved with scikit-learn {meta['sklearn_version']}"
    return joblib.load(config.path("model")), meta


def main() -> None:
    X = schemas.read_table(config.path("features"), schemas.FEATURES)
    grid, best, rf_preds = grid_search(X)
    schemas.write_csv(grid, schemas.grid_results_schema(len(splits.folds())), config.path("grid_results"))
    res = compare(X, best, rf_preds)
    schemas.write_json(res, schemas.VALIDATION_MODEL_KEYS, config.path("validation_model"))
    model, meta = train_final(X, best)
    save_model(model, meta)
    s = res["summary"]
    log.info("best %s; mean validation MAE A %.3f  B %.3f  RF %.3f", best, s["mean_fold_mae_baseline_a"],
             s["mean_fold_mae_baseline_b"], s["mean_fold_mae_random_forest"])
    log.info("saved %s (trained on %d rows)", config.path("model").relative_to(config.REPO_ROOT), meta["trained_on"]["rows"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    main()
