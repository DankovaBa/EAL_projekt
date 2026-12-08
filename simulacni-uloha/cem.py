"""Cross-Entropy Method (CEM) s diagonálním normálním rozdělením na simplexu."""
import numpy as np
from evaluation import SIGNS, to_simplex


def cem(evaluator, rng, population_size=10, elite_fraction=0.3,
        alpha=0.7, min_std=0.015, return_mean=False, holdout_seeds=None):
    if (population_size < 2 or not 0 < elite_fraction <= 1
            or not 0 < alpha <= 1 or not 0 < min_std <= 0.3):
        raise ValueError('Neplatné nastavení CEM.')
    k = len(evaluator.seeds)
    if evaluator.remaining < k:
        raise ValueError('Nedostatečný rozpočet.')
    mean = np.full(8, 1.0 / 8.0)
    std = np.full(8, 0.12)
    best_weights, best_score = None, -np.inf
    history = []
    holdout_n = len(holdout_seeds) if holdout_seeds is not None else 0
    gen = 0
    while evaluator.remaining - holdout_n >= k:
        n = min(population_size, (evaluator.remaining - holdout_n) // k)
        u = to_simplex(rng.normal(mean, std, size=(n, 8)))
        weights = u * SIGNS
        start = evaluator.used
        scores = evaluator.evaluate(weights)
        for i, (w, score) in enumerate(zip(weights, scores)):
            if score > best_score:
                best_weights, best_score = w.copy(), float(score)
            history.append((start + (i + 1) * k, float(score), best_score))
        # Aktualizace distribuce z nejlepších jedinců na simplexu.
        if n >= 2:
            elite_count = min(n, max(2, int(np.ceil(elite_fraction * n))))
            elite = u[np.argsort(-scores, kind='stable')[:elite_count]]
            noise = max(min_std, 0.08 * (0.85 ** gen))
            mean = to_simplex((1 - alpha) * mean + alpha * elite.mean(axis=0))
            std = np.maximum(noise, (1 - alpha) * std + alpha * elite.std(axis=0))
        gen += 1
    if return_mean:
        mean_weights = to_simplex(mean) * SIGNS
        if holdout_seeds is not None and len(holdout_seeds) <= evaluator.remaining:
            mean_score = float(evaluator.evaluate(mean_weights, seeds_override=holdout_seeds)[0])
        else:
            mean_score = best_score
        return mean_weights, mean_score, history
    return best_weights, best_score, history
