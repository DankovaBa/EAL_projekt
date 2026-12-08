"""LP relaxation and rounding experiment for the Cajal target."""
from __future__ import annotations

import csv
import json
import time

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, eye, hstack
from PIL import Image

from reseni import (DATA_DIR, OUT_DIR, SCALE, SIGMA, exact_mae, geometry,
                    gaussian_blur, make_sparse_coverage, render_full)


def run_lp_experiment(par: dict) -> dict:
    started = time.perf_counter()
    motif = "cajal"
    n, p = par["N_px"], par["pocet_hrebiku"]
    alpha, kmax = par["kryti_nite_alfa"], par["K_max_niti"]
    c, radius, nails, chords = geometry(n, p, par["min_rozestup_hrebiku"])

    target_hi = 1 - np.asarray(Image.open(DATA_DIR / "cil-cajal.png").convert("L"), np.float32) / 255
    side = n // SCALE
    target_coarse = target_hi.reshape(side, SCALE, side, SCALE).mean(axis=(1, 3))
    yy, xx = np.mgrid[:side, :side]
    coarse_mask = ((xx + .5) * SCALE - c) ** 2 + ((yy + .5) * SCALE - c) ** 2 <= radius ** 2
    target_vec = target_coarse[coarse_mask].astype(np.float64)
    yy_hi, xx_hi = np.mgrid[:n, :n]
    full_mask = (xx_hi - c) ** 2 + (yy_hi - c) ** 2 <= radius ** 2
    target_blurred = gaussian_blur(target_hi, SIGMA)

    print("[LP] pripravujem riedku maticu a riesim relaxaciu Cajalovho obrazu...", flush=True)
    data, cols, indptr = make_sparse_coverage(chords, nails, n, alpha, SCALE, coarse_mask)
    A = csr_matrix((data.astype(np.float64), cols, indptr), shape=(len(chords), target_vec.size))
    # Variables are x (chord weights), u and v (positive/negative L1 residuals).
    m, q = target_vec.size, len(chords)
    equality = hstack((A.T, -eye(m, format="csr"), eye(m, format="csr")), format="csr")
    cardinality = hstack((csr_matrix(np.ones((1, q))), csr_matrix((1, 2 * m))), format="csr")
    objective = np.r_[np.zeros(q), np.ones(2 * m)]
    bounds = [(0.0, 1.0)] * q + [(0.0, None)] * (2 * m)
    lp = linprog(objective, A_ub=cardinality, b_ub=np.array([kmax]),
                 A_eq=equality, b_eq=target_vec, bounds=bounds, method="highs-ipm")
    if not lp.success:
        raise RuntimeError(f"LP relaxation failed: {lp.message}")
    weights = lp.x[:q]
    frac_tol = 1e-6
    fractional = (weights > frac_tol) & (weights < 1 - frac_tol)

    # Two transparent roundings: threshold at 0.5, and keep the largest rounded-count weights.
    threshold_ids = np.flatnonzero(weights >= .5)
    if threshold_ids.size > kmax:
        threshold_ids = threshold_ids[np.argsort(weights[threshold_ids])[-kmax:]]
    rounded_count = min(kmax, int(np.rint(weights.sum())))
    top_ids = np.argsort(weights)[-rounded_count:] if rounded_count else np.array([], dtype=int)

    random_ids = np.random.default_rng(0).choice(q, size=kmax, replace=False)
    choices = {
        "random_2000": random_ids,
        "lp_threshold_0_5": threshold_ids,
        "lp_top_round_sum": top_ids,
    }
    # Read the saved chord list so this script measures the exact same greedy solution.
    pair_to_id = {pair: j for j, pair in enumerate(chords)}
    with (OUT_DIR / "cajal_tetivy.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))[1:]
    choices["greedy_exhaustive"] = np.array([pair_to_id[(int(r[1]), int(r[2]))] for r in rows], dtype=int)

    rounding = {}
    for name, ids in choices.items():
        image = render_full(ids, chords, nails, n, alpha)
        rounding[name] = {"pocet_niti": int(len(ids)),
                          "mae_po_rozmazani": exact_mae(image, target_blurred, full_mask)}

    result = {
        "motiv": motif,
        "model_lp": "min ||A w - d||_1, 0<=w<=1, sum(w)<=K; aditivni kryti bez saturace",
        "rastr": f"{side}x{side}", "pocet_tetiv": q, "pocet_pixelu_v_kruhu": m,
        "K_max": kmax, "lp_status": lp.message, "lp_objektivni_mae_suma": float(lp.fun),
        "suma_w": float(weights.sum()), "fractionality_tolerance": frac_tol,
        "zlomkove_w": int(fractional.sum()), "nenulove_w": int((weights > frac_tol).sum()),
        "zaokrouhleni_a_full_resolution_score": rounding,
        "cas_lp_s": time.perf_counter() - started,
    }
    (OUT_DIR / "cajal_lp_relaxace.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    with (OUT_DIR / "cajal_lp_zaokrouhleni.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(("metoda", "pocet_niti", "MAE_po_rozmazani_sigma_1"))
        for name, item in rounding.items():
            writer.writerow((name, item["pocet_niti"], f"{item['mae_po_rozmazani']:.8f}"))
    print(f"[LP] zlomkove w={int(fractional.sum())}/{q}, suma w={weights.sum():.3f}, "
          f"threshold={len(threshold_ids)} niti, topK={len(top_ids)} niti; {lp.message}", flush=True)
    for name, item in rounding.items():
        print(f"[LP] {name}: nite={item['pocet_niti']}, full MAE={item['mae_po_rozmazani']:.5f}", flush=True)
    return result


if __name__ == "__main__":
    parameters = json.loads((DATA_DIR / "parametry.json").read_text(encoding="utf-8"))
    run_lp_experiment(parameters)
