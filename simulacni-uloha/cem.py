"""Cross-Entropy Method (CEM) s diagonálním normálním rozdělením."""
import numpy as np


def cem(evaluator, rng, population_size=10, elite_fraction=0.3,
        alpha=0.6, min_std=0.05):
    if (population_size < 2 or not 0 < elite_fraction <= 1
            or not 0 < alpha <= 1 or not 0 < min_std <= 0.3):
        raise ValueError('Neplatné nastavení CEM.')
    k = len(evaluator.seeds)
    if evaluator.remaining < k:
        raise ValueError('Nedostatečný rozpočet.')
    # Optimalizujeme velikosti vah; znaménka i rozsah odpovídají Random Search.
    signs = np.array([-1, 1, -1, -1, -1, -1, -1, -1])
    mean = np.full(8, 0.5)
    std = np.full(8, 0.3)
    best_weights, best_score = None, -np.inf
    history = []
    while evaluator.remaining >= k:
        n = min(population_size, evaluator.remaining // k)
        candidates = np.clip(rng.normal(mean, std, size=(n, 8)), 0, 1)
        weights = candidates * signs
        start = evaluator.used
        scores = evaluator.evaluate(weights)
        for i, (w, score) in enumerate(zip(weights, scores)):
            if score > best_score:
                best_weights, best_score = w.copy(), float(score)
            history.append((start + (i + 1) * k, float(score), best_score))
        # Aktualizace distribuce z nejlepších jedinců této generace.
        if n >= 2:
            elite_count = min(n, max(2, int(np.ceil(elite_fraction * n))))
            elite = candidates[np.argsort(-scores, kind='stable')[:elite_count]]
            mean = (1 - alpha) * mean + alpha * elite.mean(axis=0)
            std = np.maximum(min_std, (1 - alpha) * std + alpha * elite.std(axis=0))
    return best_weights, best_score, history
