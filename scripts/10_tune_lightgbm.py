"""Tune LightGBM (80 Optuna trials per nutrient, 5-fold inner CV on the 70 % training part of the seed-42 split).

Trial 0 is the conventional starting setting (common.DEFAULT_LGBM; reg_alpha 0.001 because its range is logarithmic).
The number of LRS neighbours k is part of the search. TPE sampler (seed 42), median pruner (10 start-up trials).
The selected settings are scored on the 30 % test part.

Output: RESULTS_DIR/lightgbm_tuning/<target>.json, trials_<target>.csv, summary.csv
The settings used in the paper are in settings/lightgbm/.
"""
import json
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, train_test_split

from common import DEFAULT_LGBM, RESULTS_DIR, SEED, TARGETS, fit_predict, load_model_data, metrics

N_TRIALS, INNER_FOLDS, FIT_THREADS = 80, 5, 5
OUT = RESULTS_DIR / "lightgbm_tuning"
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


def tune(target):
    import optuna
    warnings.filterwarnings("ignore")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    y = d[target].to_numpy(float)
    tr, te = train_test_split(np.arange(len(y)), test_size=0.30, random_state=SEED)
    folds = list(KFold(INNER_FOLDS, shuffle=True, random_state=SEED).split(tr))

    def objective(trial):
        prm, scores = suggest(trial), []
        for i, (a, b) in enumerate(folds):
            scores.append(r2_score(y[tr[b]], fit_predict("LightGBM", prm, X, P, y, tr[a], tr[b], n_jobs=FIT_THREADS)))
            trial.report(np.mean(scores), i)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return np.mean(scores)

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=1))
    study.enqueue_trial({**{k: v for k, v in DEFAULT_LGBM.items() if k != "subsample_freq"}, "reg_alpha": 1e-3})
    t0 = time.time()
    study.optimize(objective, n_trials=N_TRIALS)
    best = {**study.best_params, "subsample_freq": 1}
    out = {"target": target, "model": "LightGBM", "n_trials": N_TRIALS, "inner_folds": INNER_FOLDS,
           "inner_cv_R2_start": study.trials[0].value, "inner_cv_R2_best": study.best_value, "best_params": best,
           "minutes": (time.time() - t0) / 60}
    for name, prm in [("start", DEFAULT_LGBM), ("tuned", best)]:
        out[f"test_{name}"] = metrics(y[te], fit_predict("LightGBM", prm, X, P, y, tr, te, n_jobs=FIT_THREADS))
    study.trials_dataframe().to_csv(OUT / f"trials_{target}.csv", index=False)
    json.dump(out, open(OUT / f"{target}.json", "w"), indent=2, default=float)
    return out


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    res = Parallel(n_jobs=4)(delayed(tune)(t) for t in TARGETS)
    rows = [{"target": r["target"], "setting": s, **{f"test_{k}": v for k, v in r[f"test_{s}"].items()}}
            for r in res for s in ["start", "tuned"]]
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "summary.csv", index=False)
    print(summary.round(3).to_string(index=False))
