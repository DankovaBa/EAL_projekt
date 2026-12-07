"""Bayesovská optimalizace pomocí Optuna TPE na jednotkovém simplexu."""
import numpy as np
import optuna
from evaluation import SIGNS, to_simplex

optuna.logging.set_verbosity(optuna.logging.WARNING)


def optuna_tpe(evaluator, rng, n_startup_trials=20, holdout_seeds=None):
    k = len(evaluator.seeds)
    if evaluator.remaining < k:
        raise ValueError('Nedostatečný rozpočet.')
    sampler_seed = int(rng.integers(0, 2**31 - 1))
    sampler = optuna.samplers.TPESampler(seed=sampler_seed, n_startup_trials=n_startup_trials)
    study = optuna.create_study(direction='maximize', sampler=sampler)

    best_weights, best_score = None, -np.inf
    history = []
    holdout_n = len(holdout_seeds) if holdout_seeds is not None else 0

    while evaluator.remaining - holdout_n >= k:
        trial = study.ask()
        u = np.array([trial.suggest_float(f'u{i}', 0.0, 1.0) for i in range(8)], dtype=float)
        w = to_simplex(u) * SIGNS
        score = float(evaluator.evaluate(w)[0])
        study.tell(trial, score)
        if score > best_score:
            best_weights, best_score = w.copy(), score
        history.append((evaluator.used, score, best_score))

    if holdout_seeds is not None and len(holdout_seeds) <= evaluator.remaining and best_weights is not None:
        best_score = float(evaluator.evaluate(best_weights, seeds_override=holdout_seeds)[0])
    return best_weights, best_score, history
