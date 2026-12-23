"""Five algorithms under the seven validation designs.

Random forest, XGBoost, CatBoost and an MLP are tuned with the same budget as LightGBM: 80 Optuna trials per nutrient,
5-fold inner CV on the 70 % training part of the seed-42 split, TPE sampler (seed 42), median pruner (10 start-up
trials, 1 warm-up step). Trial 0 is a starting setting (settings/benchmark_start/). k is part of every search.
Every algorithm is then evaluated under the seven designs (common.DESIGNS); LightGBM uses settings/lightgbm/.

XGBoost and CatBoost run on a CUDA GPU (add --cpu to run them on the CPU; results can differ slightly).
Studies are stored in SQLite files, so an interrupted run continues where it stopped.

Usage : python 12_compare_algorithms.py                    # tune, then evaluate
        python 12_compare_algorithms.py --paper-settings   # evaluate the settings of the paper (settings/benchmark_tuned/)
Output: RESULTS_DIR/algorithms/tuning_<model>_<t>.json, eval_<model>_<t>.csv, all_models_7designs.csv
"""
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, train_test_split

if "--cpu" in sys.argv:
    os.environ["SHC_CPU_ONLY"] = "1"
from common import DESIGNS, RESULTS_DIR, SEED, SETTINGS_DIR, TARGETS, evaluate_design, fit_predict, lightgbm_settings, load_model_data

PAPER = "--paper-settings" in sys.argv
N_TRIALS, INNER_FOLDS = 80, 5
OUT = RESULTS_DIR / "algorithms"
FNAME = {"Random Forest": "Random_Forest", "XGBoost": "XGBoost", "CatBoost": "CatBoost", "MLP": "MLP", "LightGBM": "LightGBM"}
d, X, P, _ = load_model_data()
Y = {t: d[t].to_numpy(float) for t in TARGETS}


def suggest_model(name, trial):
    k = trial.suggest_categorical("k_nb", [5, 10, 15, 20, 30])
    if name == "Random Forest":
        p = dict(n_estimators=trial.suggest_int("n_estimators", 200, 500, step=100),
                 max_features=trial.suggest_float("max_features", 0.2, 0.7),
                 min_samples_leaf=trial.suggest_int("min_samples_leaf", 2, 20, log=True),
                 max_depth=trial.suggest_categorical("max_depth", [None, 15, 25]))
    elif name == "XGBoost":
        p = dict(n_estimators=trial.suggest_int("n_estimators", 200, 1500, step=100),
                 learning_rate=trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
                 max_depth=trial.suggest_int("max_depth", 3, 8),
                 min_child_weight=trial.suggest_float("min_child_weight", 1, 50, log=True),
                 subsample=trial.suggest_float("subsample", 0.5, 1.0),
                 colsample_bytree=trial.suggest_float("colsample_bytree", 0.3, 1.0),
                 reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 30.0, log=True),
                 reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True))
    elif name == "CatBoost":
        p = dict(iterations=trial.suggest_int("iterations", 300, 1500, step=100),
                 learning_rate=trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
                 depth=trial.suggest_int("depth", 4, 8),
                 l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 1, 30, log=True),
                 random_strength=trial.suggest_float("random_strength", 0.0, 2.0),
                 bagging_temperature=trial.suggest_float("bagging_temperature", 0.0, 1.0))
    else:  # MLP
        p = dict(hidden=trial.suggest_categorical("hidden", ["64-32", "128-64", "256-128", "128-64-32"]),
                 alpha=trial.suggest_float("alpha", 1e-5, 1e-2, log=True),
                 learning_rate_init=trial.suggest_float("learning_rate_init", 1e-4, 1e-2, log=True),
                 batch_size=trial.suggest_categorical("batch_size", [64, 128, 256]))
    return {**p, "k_nb": k}


def tune(name, target, n_jobs):
    import optuna
    from threadpoolctl import threadpool_limits
    warnings.filterwarnings("ignore")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    f_json = OUT / f"tuning_{FNAME[name]}_{target}.json"
    if f_json.exists():
        return
    y = Y[target]
    tr, _ = train_test_split(np.arange(len(y)), test_size=0.30, random_state=SEED)
    folds = list(KFold(INNER_FOLDS, shuffle=True, random_state=SEED).split(tr))

    def objective(trial):
        prm, sc = suggest_model(name, trial), []
        with threadpool_limits(n_jobs):
            for i, (a, b) in enumerate(folds):
                sc.append(r2_score(y[tr[b]], fit_predict(name, prm, X, P, y, tr[a], tr[b], n_jobs=n_jobs)))
                trial.report(np.mean(sc), i)
                if trial.should_prune():
                    raise optuna.TrialPruned()
        return np.mean(sc)

    storage = f"sqlite:///{(OUT / f'optuna_{FNAME[name]}_{target}.db').as_posix()}"
    study = optuna.create_study(study_name=f"{name}_{target}", storage=storage, load_if_exists=True, direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=SEED),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=1))
    if len(study.trials) == 0:
        study.enqueue_trial(json.load(open(SETTINGS_DIR / "benchmark_start" / f"{FNAME[name]}_{target}.json"))["best_params"])
    st = optuna.trial.TrialState
    done = lambda: sum(t.state in (st.COMPLETE, st.PRUNED) for t in study.trials)
    while done() < N_TRIALS:
        study.optimize(objective, n_trials=1)
    out = {"model": name, "target": target, "n_trials": N_TRIALS, "inner_folds": INNER_FOLDS,
           "trials_complete": sum(t.state == st.COMPLETE for t in study.trials),
           "trials_pruned": sum(t.state == st.PRUNED for t in study.trials),
           "inner_cv_R2_trial0": study.trials[0].value, "inner_cv_R2_best": study.best_value,
           "best_trial": study.best_trial.number, "best_params": study.best_params}
    json.dump(out, open(f_json, "w"), indent=2, default=str)
    print(f"{time.strftime('%H:%M')} tuned {name} {target}: inner R2 {out['inner_cv_R2_trial0']:.4f} -> {study.best_value:.4f}", flush=True)


def evaluate(name, target, n_jobs):
    import optuna
    from threadpoolctl import threadpool_limits
    warnings.filterwarnings("ignore")
    f_csv = OUT / f"eval_{FNAME[name]}_{target}.csv"
    if f_csv.exists():
        return
    if name == "LightGBM":
        prm = lightgbm_settings(target)
    else:
        src = SETTINGS_DIR / "benchmark_tuned" if PAPER else OUT
        bp = json.load(open(src / (f"{FNAME[name]}_{target}.json" if PAPER else f"tuning_{FNAME[name]}_{target}.json")))["best_params"]
        prm = suggest_model(name, optuna.trial.FixedTrial(bp))
    with threadpool_limits(n_jobs):
        rows = [{"model": name, "target": target, "design": ds, **evaluate_design(name, prm, X, P, Y[target], ds, n_jobs=n_jobs)}
                for ds in DESIGNS]
    pd.DataFrame(rows).to_csv(f_csv, index=False)
    print(f"{time.strftime('%H:%M')} evaluated {name} {target}", flush=True)


def gpu_lane(t):
    for name in ["XGBoost", "CatBoost"]:
        if not PAPER:
            tune(name, t, 1)
    for name in ["XGBoost", "CatBoost"]:
        evaluate(name, t, 1)


def cpu_lane(name, t, n_jobs):
    if not PAPER:
        tune(name, t, n_jobs)
    evaluate(name, t, n_jobs)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    jobs = ([delayed(gpu_lane)(t) for t in TARGETS] + [delayed(cpu_lane)("Random Forest", t, 4) for t in TARGETS]
            + [delayed(cpu_lane)("MLP", t, 1) for t in TARGETS] + [delayed(evaluate)("LightGBM", t, 1) for t in TARGETS])
    Parallel(n_jobs=len(jobs), backend="loky")(jobs)
    res = pd.concat([pd.read_csv(f) for f in sorted(OUT.glob("eval_*.csv"))], ignore_index=True)
    res.to_csv(OUT / "all_models_7designs.csv", index=False)
    for t in TARGETS:
        print(f"--- {t}: R2")
        print(res[res.target == t].pivot_table(index="model", columns="design", values="R2")[DESIGNS].round(3).to_string())
    print(f"Done in {(time.time() - t0) / 3600:.1f} h")
