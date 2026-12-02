"""Řešič black-box soutěže.

Řešení stojí na dvou přehledných stavebních blocích:
1. ``_bfgs`` – klasická kvazi-Newtonova metoda BFGS s odhadem gradientu pomocí
   konečných diferencí (v jedné rychlé dávce ``f.batch``) a půlením kroku.
2. ``_parabolicky_krok`` – proložení 1D paraboly třemi body (x_i - h, x_i, x_i + h)
   podél vybraných souřadnicových os.

Použití podle dimenze úlohy:
- f2 (dim = 2, mnoho lokálních minim):
    Rovnoměrná mřížka 10×10 s malým náhodným posunem pokryje prostor [-5, 5]^2,
    a z nejlepších nalezených bodů postupně spouštíme lokální doběh BFGS.
- f20 (dim = 20, špatně podmíněné natočené údolí):
    Opakovaný BFGS z náhodných startů, který si ze změn gradientů sám sestaví
    aproximaci inverzního Hessiánu a sjede přímo po dně natočeného údolí.
- f2000 (dim = 2000, vysoká dimenze s malým počtem klíčových proměnných):
    Screening všech souřadnic pomocí 1D paraboly (krok h = 2.5) odhalí ~15–20
    silně aktivních proměnných a zároveň přiblíží ~1980 slabých separabilních
    souřadnic k jejich minimu. Po jednom lokálním zpřesnění slabých souřadnic
    (h = 0.5) běží ve zbytku rozpočtu Multi-start BFGS pouze na aktivních osách.
"""

import numpy as np


def _bfgs(f, x_start, lower, upper, idx=None, fx=None, max_evals=None, h=3e-8):
    """Kvazi-Newtonova metoda BFGS na podmnožině souřadnic ``idx``."""
    x = np.clip(np.array(x_start, dtype=float), lower, upper)
    if idx is None:
        idx = np.arange(f.dim)
    m = len(idx)
    limit = f.budget if max_evals is None else min(f.budget, f.evaluations + max_evals)

    if fx is None:
        if f.evaluations >= limit:
            return x, np.inf
        fx = float(f(x))

    def odhad_gradientu(bod, f_bod):
        if limit - f.evaluations < m:
            return None
        # Dopředná diference v jedné dávce; u horní meze krok otočíme dovnitř krabice
        kroky = np.where(bod[idx] + h <= upper[idx], h, -h)
        X_okol = np.tile(bod, (m, 1))
        X_okol[np.arange(m), idx] += kroky
        return (f.batch(X_okol) - f_bod) / kroky

    g = odhad_gradientu(x, fx)
    if g is None:
        return x, fx

    jednotkova = np.eye(m)
    H = jednotkova.copy()  # počáteční aproximace inverzního Hessiánu

    while f.evaluations < limit and np.linalg.norm(g) > 1e-9:
        smer = -H @ g
        if np.dot(smer, g) >= 0.0:  # pojistka: směr musí být klesající
            H = jednotkova.copy()
            smer = -g

        # Omezení maximální délky kroku, aby line search nepřeskakoval celé údolí
        max_slozka = np.max(np.abs(smer))
        if max_slozka > 2.5:
            smer = smer * (2.5 / max_slozka)

        # Jednoduchý backtracking line search (půlení kroku)
        krok_prijat = False
        alpha = 1.0
        for _ in range(12):
            if f.evaluations >= limit:
                break
            x_novy = x.copy()
            x_novy[idx] = np.clip(x[idx] + alpha * smer, lower[idx], upper[idx])
            if np.allclose(x_novy[idx], x[idx], atol=1e-13):
                break
            f_novy = float(f(x_novy))
            if f_novy < fx:
                krok_prijat = True
                break
            alpha *= 0.5

        if not krok_prijat:
            break

        g_novy = odhad_gradientu(x_novy, f_novy)
        if g_novy is None:
            x, fx = x_novy, f_novy
            break

        # Klasická BFGS aktualizace matice H ze změny polohy (s) a gradientu (y)
        s = x_novy[idx] - x[idx]
        y = g_novy - g
        sy = float(np.dot(s, y))
        if sy > 1e-12 * np.linalg.norm(s) * np.linalg.norm(y):
            rho = 1.0 / sy
            V = jednotkova - rho * np.outer(s, y)
            H = V @ H @ V.T + rho * np.outer(s, s)

        x, fx, g = x_novy, f_novy, g_novy

    return x, fx


def _parabolicky_krok(f, x, idx, h, lower, upper):
    """Proloží 1D parabolu v bodech (x_i - h, x_i, x_i + h) pro souřadnice ``idx``."""
    xc = x.copy()
    xc[idx] = np.clip(x[idx], lower[idx] + h, upper[idx] - h)
    fc = float(f(xc))

    m = len(idx)
    Xp = np.tile(xc, (m, 1))
    Xm = np.tile(xc, (m, 1))
    Xp[np.arange(m), idx] += h
    Xm[np.arange(m), idx] -= h
    fp = f.batch(Xp)
    fm = f.batch(Xm)

    # První a druhá centrální diference -> vrchol paraboly x_i - g_i / d_i
    g = (fp - fm) / (2.0 * h)
    d = (fp - 2.0 * fc + fm) / (h * h)
    vrchol = np.clip(xc[idx] - g / np.maximum(d, 1e-8), lower[idx], upper[idx])
    nej_ze_tri = np.select(
        [fm < np.minimum(fc, fp), fp < np.minimum(fc, fm)],
        [xc[idx] - h, xc[idx] + h],
        default=xc[idx],
    )

    x_novy = xc.copy()
    x_novy[idx] = np.where(d > 1e-8, vrchol, nej_ze_tri)
    return x_novy, fc, fp, fm


def solve(f, rng_seed: int) -> np.ndarray:
    rng = np.random.default_rng(rng_seed)
    lower = np.asarray(f.lower, dtype=float)
    upper = np.asarray(f.upper, dtype=float)

    if f.dim == 2:
        # 1) Průzkum: mřížka až 10×10 s mírným náhodným posunem uvnitř buněk
        g_n = int(min(10, max(2, int(np.sqrt(max(4, f.budget // 3))))))
        hrany = np.linspace(lower[0], upper[0], g_n + 1)
        sirka = hrany[1] - hrany[0]
        stredy = hrany[:-1] + 0.5 * sirka
        gx, gy = np.meshgrid(stredy, stredy, indexing="ij")
        mrizka = np.column_stack([gx.ravel(), gy.ravel()])
        posun = rng.uniform(-0.2 * sirka, 0.2 * sirka, size=mrizka.shape)
        X_init = np.clip(mrizka + posun, lower, upper)[: f.budget]
        Y_init = f.batch(X_init)

        # 2) Zpřesnění: lokální BFGS z nejlepších bodů mřížky (přeskakujeme blízké jamky)
        navstivena_minima = []
        for i in np.argsort(Y_init):
            if f.budget - f.evaluations < 4:
                break
            start = X_init[i]
            if any(np.linalg.norm(start - m_bod) < 0.65 for m_bod in navstivena_minima):
                continue
            x_min, _ = _bfgs(f, start, lower, upper, fx=float(Y_init[i]), max_evals=55)
            navstivena_minima.append(x_min)

        while f.budget - f.evaluations >= 6:
            _bfgs(f, rng.uniform(lower, upper), lower, upper, max_evals=50)

    elif f.dim <= 50:
        # Natočené špatně podmíněné údolí: opakovaný BFGS z náhodných startů
        while f.budget - f.evaluations > f.dim + 2:
            start = rng.uniform(0.5 * lower, 0.5 * upper)
            _bfgs(f, start, lower, upper)

    else:
        # Vysoká dimenze: pro velmi malý testovací rozpočet použijeme náhodné dávky
        if f.budget < 2 * f.dim + 10:
            while f.evaluations < f.budget:
                n = min(100, f.budget - f.evaluations)
                f.batch(rng.uniform(lower, upper, size=(n, f.dim)))
            return np.asarray(f.best_x)

        # 1) Screening všech 2000 os + hrubé nastavení slabých souřadnic (4001 evals)
        vse = np.arange(f.dim)
        x, f0, fp, fm = _parabolicky_krok(f, np.zeros(f.dim), vse, 2.5, lower, upper)

        citlivost = np.maximum(np.abs(fp - f0), np.abs(fm - f0)) + np.abs(fp - fm)
        serazena = np.sort(citlivost)[::-1]
        prah = 10.0 * serazena[min(50, f.dim - 1)]
        aktivni = np.where(citlivost > prah)[0]
        if len(aktivni) < 5 or len(aktivni) > 60:
            aktivni = np.argsort(citlivost)[::-1][:25]
        slabe = np.setdiff1d(vse, aktivni)

        # 2) Jedno lokální zpřesnění slabých separabilních souřadnic (~3960 evals)
        if f.budget - f.evaluations > 2 * len(slabe) + 4000:
            x, _, _, _ = _parabolicky_krok(f, x, slabe, 0.5, lower, upper)

        # 3) Multi-start BFGS pouze na ~15–20 aktivních souřadnicích (~12 000 evals)
        _bfgs(f, x, lower, upper, idx=aktivni, max_evals=2000, h=1e-7)
        while f.budget - f.evaluations > len(aktivni) + 5:
            start = x.copy()
            start[aktivni] = rng.uniform(0.75 * lower[aktivni], 0.75 * upper[aktivni])
            _bfgs(f, start, lower, upper, idx=aktivni, max_evals=1800, h=1e-7)

    # Pojistka pro extrémně malý rozpočet v testech, pokud ještě neproběhlo vyhodnocení
    if f.best_x is None and f.evaluations < f.budget:
        n = min(10, f.budget - f.evaluations)
        f.batch(rng.uniform(lower, upper, size=(n, f.dim)))

    return np.asarray(f.best_x)
