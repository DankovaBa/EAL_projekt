"""Referenční optimalizační metoda: náhodné hledání na jednotkovém simplexu."""
import numpy as np
from evaluation import SIGNS, to_simplex


def random_search(evaluator, rng, batch_size=5, holdout_seeds=None):
    if batch_size < 1 or evaluator.remaining < len(evaluator.seeds):
        raise ValueError('Nedostatečný rozpočet nebo neplatná dávka.')
    best_weights, best_score = None, -np.inf
    history = []
    k = len(evaluator.seeds)
    holdout_n = len(holdout_seeds) if holdout_seeds is not None else 0
    while evaluator.remaining - holdout_n >= k:
        n = min(batch_size, (evaluator.remaining - holdout_n) // k)
        # Rovnoměrné vzorkování na jednotkovém simplexu (Dirichlet) se znaménky.
        candidates = to_simplex(rng.exponential(1.0, size=(n, 8))) * SIGNS
        start = evaluator.used
        scores = evaluator.evaluate(candidates)
        for i, (weights, score) in enumerate(zip(candidates, scores)):
            if score > best_score:
                best_weights, best_score = weights.copy(), float(score)
            history.append((start + (i + 1) * k, float(score), best_score))
    if holdout_seeds is not None and len(holdout_seeds) <= evaluator.remaining and best_weights is not None:
        best_score = float(evaluator.evaluate(best_weights, seeds_override=holdout_seeds)[0])
    return best_weights, best_score, history
