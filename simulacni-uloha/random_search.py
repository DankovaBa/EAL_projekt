"""Referenční optimalizační metoda: náhodné hledání."""
import numpy as np


def random_search(evaluator, rng, batch_size=5):
    if batch_size < 1 or evaluator.remaining < len(evaluator.seeds):
        raise ValueError('Nedostatečný rozpočet nebo neplatná dávka.')
    best_weights, best_score = None, -np.inf
    history = []
    k = len(evaluator.seeds)
    while evaluator.remaining >= k:
        n = min(batch_size, evaluator.remaining // k)
        # Předpokládaná znaménka: odměna za erodované buňky,
        # penalizace ostatních rysů. Jde o volbu vyhledávacího prostoru.
        candidates = -rng.uniform(0, 1, size=(n, 8))
        candidates[:, 1] *= -1
        start = evaluator.used
        scores = evaluator.evaluate(candidates)
        for i, (weights, score) in enumerate(zip(candidates, scores)):
            if score > best_score:
                best_weights, best_score = weights.copy(), float(score)
            history.append((start + (i + 1) * k, float(score), best_score))
    return best_weights, best_score, history
