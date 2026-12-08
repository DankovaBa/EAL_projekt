"""CMA-ES s plnou kovarianční maticí, odrazem na [0,1] a projekcí na simplex."""
import numpy as np
from evaluation import SIGNS, to_simplex


def reflect_unit(x):
    """Odraz libovolných reálných hodnot do intervalu [0,1]."""
    return 1.0 - np.abs(np.mod(x, 2.0) - 1.0)


def cma_es(evaluator, rng, population_size=10, sigma=0.25, return_mean=False, holdout_seeds=None):
    if population_size < 2 or not np.isfinite(sigma) or sigma <= 0:
        raise ValueError('Neplatné nastavení CMA-ES.')
    k = len(evaluator.seeds)
    if evaluator.remaining < k:
        raise ValueError('Nedostatečný rozpočet.')
    d = 8
    mean = np.full(d, 1.0 / d)
    C = np.eye(d)
    p_c = np.zeros(d)
    p_s = np.zeros(d)
    mu = population_size // 2
    weights = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    weights /= weights.sum()
    mu_eff = 1.0 / np.sum(weights**2)
    c_c = (4 + mu_eff / d) / (d + 4 + 2 * mu_eff / d)
    c_s = (mu_eff + 2) / (d + mu_eff + 5)
    c1 = 2 / ((d + 1.3)**2 + mu_eff)
    c_mu = min(1 - c1, 2 * (mu_eff - 2 + 1 / mu_eff) / ((d + 2)**2 + mu_eff))
    damping = 1 + 2 * max(0, np.sqrt((mu_eff - 1) / (d + 1)) - 1) + c_s
    chi = np.sqrt(d) * (1 - 1 / (4*d) + 1 / (21*d*d))
    best_w, best_score = None, -np.inf
    history = []
    generation = 0
    holdout_n = len(holdout_seeds) if holdout_seeds is not None else 0
    while evaluator.remaining - holdout_n >= k:
        n = min(population_size, (evaluator.remaining - holdout_n) // k)
        # Symetrická pozitivně definitní kovariance (numerická ochrana).
        eig, B = np.linalg.eigh((C + C.T) / 2)
        eig = np.maximum(eig, 1e-12)
        root = (B * np.sqrt(eig)) @ B.T
        invroot = (B * (1 / np.sqrt(eig))) @ B.T
        C = (B * eig) @ B.T
        y = rng.normal(size=(n, d)) @ root.T
        x = mean + sigma * y
        # Hranice řešíme odrazem a projekcí na simplex; adaptace probíhá v latentním prostoru.
        candidates = to_simplex(reflect_unit(x)) * SIGNS
        start = evaluator.used
        scores = evaluator.evaluate(candidates)
        for i, (w, score) in enumerate(zip(candidates, scores)):
            if score > best_score:
                best_w, best_score = w.copy(), float(score)
            history.append((start + (i + 1)*k, float(score), best_score))
        # Neúplná generace už neaktualizuje distribuci; úplná vždy posune střed.
        if n < population_size:
            break
        elite = y[np.argsort(-scores, kind='stable')[:mu]]
        y_w = weights @ elite
        mean += sigma * y_w
        if (evaluator.remaining - holdout_n) < k:
            break
        generation += 1
        p_s = (1 - c_s)*p_s + np.sqrt(c_s*(2-c_s)*mu_eff) * (invroot @ y_w)
        h_s = (np.linalg.norm(p_s) / np.sqrt(1 - (1-c_s)**(2*generation)) / chi
               < 1.4 + 2/(d+1))
        p_c = (1-c_c)*p_c + float(h_s)*np.sqrt(c_c*(2-c_c)*mu_eff)*y_w
        rank_mu = (elite.T * weights) @ elite
        C = ((1-c1-c_mu)*C + c1*(np.outer(p_c,p_c)
             + (1-float(h_s))*c_c*(2-c_c)*C) + c_mu*rank_mu)
        sigma *= np.exp((c_s/damping)*(np.linalg.norm(p_s)/chi - 1))
    if return_mean:
        mean_weights = to_simplex(reflect_unit(mean)) * SIGNS
        if holdout_seeds is not None and len(holdout_seeds) <= evaluator.remaining:
            mean_score = float(evaluator.evaluate(mean_weights, seeds_override=holdout_seeds)[0])
        else:
            mean_score = best_score
        return mean_weights, mean_score, history
    return best_w, best_score, history
