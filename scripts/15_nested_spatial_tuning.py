"""Nested spatial tuning of LightGBM (10 km blocks).

Outer loop: 5-fold spatial block CV. Inside each outer training part, LightGBM is tuned with Optuna (up to 40 trials,
at most 6 minutes per fold) scored by 3-fold spatial block CV on the training blocks only; trial 0 is the setting tuned
on the random split. Each outer test fold is predicted with the setting tuned for it, and compared with the setting
tuned on the random split and with the starting setting.

Output: RESULTS_DIR/nested_spatial.csv, RESULTS_DIR/nested_fold_params.csv
"""
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold

from common import DEFAULT_LGBM, RESULTS_DIR, SEED, TARGETS, blocks_km, fit_predict, lightgbm_settings, load_model_data, metrics

BLOCK_SIZES = [10]
TRIALS, MIN_PER_FOLD, INNER_FOLDS = 40, 6, 3
d, X, P, _ = load_model_data()


def suggest(trial):
    return dict(
        n_estimators=trial.suggest_int("n_estimators", 200, 2500, step=100),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
        num_leaves=trial.suggest_int("num_leaves", 8, 255, log=True),
        max_depth=trial.suggest_categorical("max_depth", [-1, 4, 6, 8, 10, 12]),
        min_child_samples=trial.suggest_int("min_child_samples", 5, 200, log=True),
        subsample=trial.suggest_float("subsample", 0.5, 1.0), subsample_freq=1,
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.3, 1.0),
        reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 30.0, log=True),
        reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
        k_nb=trial.suggest_categorical("k_nb", [5, 10, 15, 20, 30]),
    )


def nested(t, km):
    import optuna
    warnings.filterwarnings("ignore")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    y = d[t].to_numpy(float)
    idx = np.arange(len(y))
    g = blocks_km(P, km)
    rand = lightgbm_settings(t)
    oof_nested, oof_rand, oof_start = np.zeros(len(y)), np.zeros(len(y)), np.zeros(len(y))
    fold_rows = []
    for f, (tr, te) in enumerate(GroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(idx, y, g)):
        inner = list(GroupKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=SEED).split(tr, y[tr], g[tr]))

        def objective(trial):
            prm, sc = suggest(trial), []
            for i, (a, b) in enumerate(inner):
                sc.append(r2_score(y[tr[b]], fit_predict("LightGBM", prm, X, P, y, tr[a], tr[b], n_jobs=5)))
                trial.report(np.mean(sc), i)
                if trial.should_prune():
                    raise optuna.TrialPruned()
            return np.mean(sc)

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED + f),
                                    pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=1))
        study.enqueue_trial({k: v for k, v in rand.items() if k != "subsample_freq"})
        t0 = time.time()
        study.optimize(objective, n_trials=TRIALS, timeout=MIN_PER_FOLD * 60)
        best = {**study.best_params, "subsample_freq": 1}
        oof_nested[te] = fit_predict("LightGBM", best, X, P, y, tr, te, n_jobs=5)
        oof_rand[te] = fit_predict("LightGBM", rand, X, P, y, tr, te, n_jobs=5)
        oof_start[te] = fit_predict("LightGBM", DEFAULT_LGBM, X, P, y, tr, te, n_jobs=5)
        fold_rows.append({"target": t, "block_km": km, "fold": f, "inner_R2": study.best_value, "trials": len(study.trials),
                          "minutes": (time.time() - t0) / 60, **{f"p_{k}": v for k, v in best.items()}})
    res = [{"target": t, "block_km": km, "settings": s, **metrics(y, p)}
           for s, p in [("starting setting", oof_start), ("tuned on random split", oof_rand), ("nested spatial tuning", oof_nested)]]
    return res, fold_rows


if __name__ == "__main__":
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = Parallel(n_jobs=4)(delayed(nested)(t, km) for km in BLOCK_SIZES for t in TARGETS)
    n7 = pd.DataFrame([r for res, _ in out for r in res])
    n7.to_csv(RESULTS_DIR / "nested_spatial.csv", index=False)
    pd.DataFrame([r for _, fr in out for r in fr]).to_csv(RESULTS_DIR / "nested_fold_params.csv", index=False)
    print(n7.pivot_table(index=["block_km", "settings"], columns="target", values="R2")[TARGETS].round(3).to_string())
