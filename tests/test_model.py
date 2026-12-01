"""Random forest stage on the fixture matches: grid search, saving/reloading, and no test rows.

Same temporary split as test_splits_baselines.py (train 2008-2018, validate 2019 and 2022,
test 2023), with a tiny grid so the tests run in seconds.
"""

import numpy as np
import pytest
import yaml

from ipl_late_overs import config, features, history, model, overs, schemas, splits


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    c = yaml.safe_load(config.config_path().read_text())
    c["splits"] = {"train_seasons": list(range(2008, 2019)), "validation_seasons": [2019, 2022], "test_seasons": [2023]}
    c["model"]["random_forest"].update(grid={"max_depth": [2, None], "n_estimators": [5], "min_samples_leaf": [2]}, n_jobs=1)
    for key in ("splits", "model", "model_meta", "grid_results", "validation_model"):
        c["paths"][key] = str(tmp_path / config.load_config()["paths"][key].split("/")[-1])
    p = tmp_path / "config.yaml"
    p.write_text(yaml.safe_dump(c))
    monkeypatch.setenv(config.CONFIG_ENV_VAR, str(p))
    return p


@pytest.fixture
def X(fixture_tables, cfg):
    t = fixture_tables
    kept, chase, _ = overs.select_chases(t["matches"], t["deliveries"])
    late, loads = overs.build_late_overs(kept, chase)
    hist = history.build_history(t["matches"], t["deliveries"], late)
    hist["late_over_bowler_loads"] = loads
    X = features.build_features(late, hist)
    schemas.write_json(splits.build_splits(t["matches"], late), schemas.SPLITS_KEYS, config.path("splits"))
    return X


@pytest.fixture
def fitted_on(monkeypatch):
    """Record the match_ids of every frame any forest is fitted on."""
    seen, real = [], model.pipeline

    def spy(*args, **kwargs):
        p = real(*args, **kwargs)
        fit = p.fit
        p.fit = lambda Xf, y: (seen.append(set(Xf["match_id"])), fit(Xf, y))[1]
        return p

    monkeypatch.setattr(model, "pipeline", spy)
    return seen


def test_grid_scores_every_setting_on_every_fold(X):
    grid, best, preds = model.grid_search(X)
    assert len(grid) == len(model.grid_settings()) == 2
    folds = [f"mae_fold_{f.fold}" for f in splits.folds()]
    assert np.allclose(grid["mean_mae"], grid[folds].mean(axis=1))
    assert grid["mean_mae"].is_monotonic_increasing and list(grid["rank"]) == [1, 2]
    assert best == {k: (None if np.isnan(grid.loc[0, k]) else int(grid.loc[0, k])) for k in model.PARAM_NAMES}
    assert set(preds) == {f.fold for f in splits.folds()}
    # the CSV round-trips through its schema, including the unlimited-depth (null) row
    schema = schemas.grid_results_schema(len(folds))
    schemas.write_csv(grid, schema, config.path("grid_results"))
    back = schemas.read_csv(config.path("grid_results"), schema)
    assert back["max_depth"].isna().sum() == 1 and np.allclose(back["mean_mae"], grid["mean_mae"])


def test_no_forest_is_ever_fitted_on_test_rows(X, fitted_on):
    test_ids = set(splits.load_splits()["test_match_ids"])
    assert test_ids
    _, best, preds = model.grid_search(X)
    model.compare(X, best, preds)
    _, meta = model.train_final(X, best)
    assert fitted_on and all(not (ids & test_ids) for ids in fitted_on)
    assert not set(meta["trained_on"]["seasons"]) & set(config.load_config()["splits"]["test_seasons"])
    assert meta["trained_on"]["rows"] == len(splits.development_rows(X))


def test_compare_covers_every_validation_row(X):
    _, best, preds = model.grid_search(X)
    res = model.compare(X, best, preds)
    schemas.write_json(res, schemas.VALIDATION_MODEL_KEYS, config.path("validation_model"))
    val = X[X["season"].isin(config.load_config()["splits"]["validation_seasons"])]
    assert sum(r["rows"] for r in res["by_over"]) == sum(r["validation_rows"] for r in res["folds"]) == len(val)
    for r in res["folds"]:
        va = val[val["season"] == r["validation_season"]]
        assert r["mae_random_forest"] == pytest.approx(np.abs(va["label_runs_in_over"] - preds[r["fold"]]).mean())
    s = res["summary"]
    assert s["random_forest_beats_both_baselines"] == (s["mean_fold_mae_random_forest"] < min(
        s["mean_fold_mae_baseline_a"], s["mean_fold_mae_baseline_b"]))


def test_reloaded_model_predicts_identically(X):
    m, meta = model.train_final(X, {"max_depth": 3, "n_estimators": 5, "min_samples_leaf": 2})
    model.save_model(m, meta)
    loaded, meta2 = model.load_model()
    assert meta2["features"] == features.feature_columns()
    assert meta2["config_sha256"] == config.config_hash()
    np.testing.assert_array_equal(loaded.predict(X), m.predict(X))
    # column order in the input frame does not matter; the pipeline selects by name
    np.testing.assert_array_equal(loaded.predict(X[X.columns[::-1]]), m.predict(X))


def test_load_model_refuses_after_config_change(X, cfg, monkeypatch):
    m, meta = model.train_final(X, {"max_depth": 3, "n_estimators": 5, "min_samples_leaf": 2})
    model.save_model(m, meta)
    changed = cfg.parent / "changed.yaml"
    changed.write_text(cfg.read_text() + "\n# edited\n")
    monkeypatch.setenv(config.CONFIG_ENV_VAR, str(changed))
    with pytest.raises(AssertionError, match="config.yaml changed"):
        model.load_model()


def test_training_is_deterministic(X):
    params = {"max_depth": None, "n_estimators": 5, "min_samples_leaf": 2}
    a, _ = model.train_final(X, params)
    b, _ = model.train_final(X, params)
    np.testing.assert_array_equal(a.predict(X), b.predict(X))
