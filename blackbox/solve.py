"""Řešič black-box soutěže.

Strategie kombinuje úsporné vzorkování prostoru s metodami druhého řádu:
1. ``_lhs`` a ``_hex_mrizka`` – rovnoměrné pokrytí prostoru (Latin Hypercube
   ve vyšší dimenzi a voštinová šestiúhelníková mřížka ve 2D).
2. ``_newton_2d`` – tlumená 2D Newtonova metoda s přesným konečně-diferenčním
   Hessiánem (5 vyhodnocení na krok) a kvadratickou konvergencí.
3. ``_bfgs`` – kvazi-Newtonova metoda BFGS na vybrané podmnožině souřadnic
   s kvadratickou interpolací délky kroku při line searchi.
4. ``_parabolicky_krok`` a ``_secny_krok`` – 1D parabolická aproximace a metoda
   sečen pro hromadnou optimalizaci separabilních souřadnic ve vysoké dimenzi.
"""

import numpy as np


def _lhs(rng, n_bodu: int, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """Latin Hypercube Sampling – v každé ose pokryje všechny intervaly rovnoměrně."""
    dim = len(lower)
    X = np.empty((n_bodu, dim), dtype=float)
    hrany = np.linspace(0.0, 1.0, n_bodu + 1)
    for j in range(dim):
        vzorky = rng.uniform(hrany[:-1], hrany[1:])
        rng.shuffle(vzorky)
        X[:, j] = lower[j] + vzorky * (upper[j] - lower[j])
    return X


def _hex_mrizka(rng, n_radku: int, n_sloupcu: int, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """Voštinová (šestiúhelníková) mřížka ve 2D se symetrickým přesazením řádků."""
    dx = (upper[0] - lower[0]) / n_sloupcu
    dy = (upper[1] - lower[1]) / n_radku
    faze = int(rng.integers(0, 2))
    body = []
    for r in range(n_radku):
        y = lower[1] + (r + 0.5) * dy
        posun_x = 0.75 if (r + faze) % 2 == 1 else 0.25
        for c in range(n_sloupcu):
            body.append([lower[0] + (c + posun_x) * dx, y])
    mrizka = np.array(body, dtype=float)
    jemny_sum = rng.uniform(-0.15, 0.15, size=mrizka.shape) * np.array([dx, dy])
    return np.clip(mrizka + jemny_sum, lower, upper)


def _newton_2d(f, x_start, lower, upper, fx=None, max_evals=42, h=1e-4):
    """Tlumená 2D Newtonova metoda s regularizací vlastních čísel Hessiánu."""
    x = np.clip(np.array(x_start, dtype=float), lower, upper)
    limit = min(f.budget, f.evaluations + max_evals)
    if fx is None:
        if f.evaluations >= limit:
            return x, np.inf
        fx = float(f(x))

    for _ in range(10):
        if limit - f.evaluations < 6:
            break
        xc = np.clip(x, lower + 2.0 * h, upper - 2.0 * h)
        f0 = fx if np.array_equal(xc, x) else float(f(xc))
        if limit - f.evaluations < 5:
            break

        # 5 bodů stačí pro centrální gradient i plný 2×2 Hessián
        okolni_body = np.array([
            [xc[0] + h, xc[1]],
            [xc[0] - h, xc[1]],
            [xc[0], xc[1] + h],
            [xc[0], xc[1] - h],
            [xc[0] + h, xc[1] + h],
        ])
        v = f.batch(okolni_body)
        g = np.array([(v[0] - v[1]) / (2.0 * h), (v[2] - v[3]) / (2.0 * h)])
        if np.linalg.norm(g) < 1e-9:
            break

        H = np.array([
            [(v[0] - 2.0 * f0 + v[1]) / (h * h), (v[4] - v[0] - v[2] + f0) / (h * h)],
            [(v[4] - v[0] - v[2] + f0) / (h * h), (v[2] - 2.0 * f0 + v[3]) / (h * h)],
        ])
        # Překlopení záporných vlastních čísel zajistí klesající směr i mimo konvexní dno
        vlastni_c, vektory = np.linalg.eigh(H)
        vlastni_c = np.maximum(np.abs(vlastni_c), 1.0)
        smer = -vektory @ ((vektory.T @ g) / vlastni_c)
        delka = np.linalg.norm(smer)
        if delka > 1.5:
            smer *= 1.5 / delka

        prijat = False
        fx_pred = fx
        for alpha in (1.0, 0.5, 0.2, 0.05):
            if f.evaluations >= limit:
                break
            xn = np.clip(xc + alpha * smer, lower, upper)
            if np.allclose(xn, x, atol=1e-13):
                break
            fn = float(f(xn))
            if fn < fx:
                x, fx = xn, fn
                prijat = True
                break
        if not prijat or (fx_pred - fx < 1e-12 and np.linalg.norm(smer) < 1e-5):
            break

    return x, fx


def _bfgs(f, x_start, lower, upper, idx=None, fx=None, max_evals=None, h=3e-8, quad_ls=True):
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
        kroky = np.where(bod[idx] + h <= upper[idx], h, -h)
        X_okol = np.tile(bod, (m, 1))
        X_okol[np.arange(m), idx] += kroky
        return (f.batch(X_okol) - f_bod) / kroky

    g = odhad_gradientu(x, fx)
    if g is None:
        return x, fx

    jednotkova = np.eye(m)
    H = jednotkova.copy()

    while f.evaluations < limit and np.linalg.norm(g) > 1e-9:
        smer = -H @ g
        dg_smer = float(np.dot(smer, g))
        if dg_smer >= 0.0:
            H = jednotkova.copy()
            smer = -g
            dg_smer = -float(np.dot(g, g))

        max_slozka = np.max(np.abs(smer))
        if max_slozka > 2.5:
            meritko = 2.5 / max_slozka
            smer = smer * meritko
            dg_smer *= meritko

        # Line search s volitelnou kvadratickou interpolací minima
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
            if quad_ls:
                jmenovatel = 2.0 * (f_novy - fx - dg_smer * alpha)
                if jmenovatel > 1e-12 and dg_smer < 0.0:
                    alpha = float(np.clip((-dg_smer * alpha * alpha) / jmenovatel, 0.1 * alpha, 0.5 * alpha))
                else:
                    alpha *= 0.5
            else:
                alpha *= 0.5

        if not krok_prijat:
            break

        g_novy = odhad_gradientu(x_novy, f_novy)
        if g_novy is None:
            x, fx = x_novy, f_novy
            break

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
    return x_novy, xc[idx], g, fc, fp, fm


def _secny_krok(f, x, idx, t_pred, g_pred, delta, lower, upper):
    """Jeden vektorizovaný krok 1D metody sečen pro g_i(t) = 0 (stojí 1 + |idx| vyhodnocení)."""
    m = len(idx)
    if f.budget - f.evaluations < m + 1:
        return x, t_pred, g_pred

    fb = float(f(x))
    kroky = np.where(x[idx] + delta <= upper[idx], delta, -delta)
    X_okol = np.tile(x, (m, 1))
    X_okol[np.arange(m), idx] += kroky
    g_akt = (f.batch(X_okol) - fb) / kroky

    t_akt = x[idx].copy()
    dt = t_akt - t_pred
    dg = g_akt - g_pred
    platne = (dt * dg > 0.0) & (np.abs(dg) > 1e-13)
    posun = np.where(platne, -g_akt * dt / np.where(platne, dg, 1.0), 0.0)
    posun = np.clip(posun, -1.5, 1.5)

    x_novy = x.copy()
    x_novy[idx] = np.clip(t_akt + posun, lower[idx], upper[idx])
    return x_novy, t_akt, g_akt


def solve(f, rng_seed: int) -> np.ndarray:
    rng = np.random.default_rng(rng_seed)
    lower = np.asarray(f.lower, dtype=float)
    upper = np.asarray(f.upper, dtype=float)

    if f.dim == 2:
        if f.budget < 25:
            f.batch(_lhs(rng, f.budget, lower, upper))
            return np.asarray(f.best_x)

        # 1) Voštinová (šestiúhelníková) mřížka 9×9 (81 bodů) + rychlý 2D Newton na top jamkách
        g_n = int(min(9, max(3, int(np.sqrt(f.budget // 3)))))
        X_hex = _hex_mrizka(rng, g_n, g_n, lower, upper)[: f.budget]
        Y_hex = f.batch(X_hex)
        vyhodnocene = list(X_hex)
        navstivena_minima = []

        for idx_b in np.argsort(Y_hex)[:4]:
            if f.budget - f.evaluations < 7:
                break
            start = X_hex[idx_b]
            if any(np.linalg.norm(start - m_bod) < 0.65 for m_bod in navstivena_minima):
                continue
            x_min, _ = _newton_2d(f, start, lower, upper, fx=float(Y_hex[idx_b]))
            navstivena_minima.append(x_min)
            vyhodnocene.append(x_min)

        # 2) Adaptivní Maximin doplnění neprozkoumaných míst (nejdál od dosavadních bodů)
        if f.budget - f.evaluations >= 35:
            kandidati = rng.uniform(lower, upper, size=(400, 2))
            existujici = np.array(vyhodnocene)
            vybrane = []
            for _ in range(18):
                vzdalenosti = np.min(
                    np.linalg.norm(kandidati[:, None, :] - existujici[None, :, :], axis=2),
                    axis=1,
                )
                bod = kandidati[int(np.argmax(vzdalenosti))]
                vybrane.append(bod)
                existujici = np.vstack([existujici, bod])
            X_diry = np.array(vybrane)
            Y_diry = f.batch(X_diry)
            X_vse = np.vstack([X_hex, X_diry])
            Y_vse = np.concatenate([Y_hex, Y_diry])
        else:
            X_vse, Y_vse = X_hex, Y_hex

        for idx_b in np.argsort(Y_vse):
            if f.budget - f.evaluations < 7:
                break
            start = X_vse[idx_b]
            if any(np.linalg.norm(start - m_bod) < 0.6 for m_bod in navstivena_minima):
                continue
            x_min, _ = _newton_2d(f, start, lower, upper, fx=float(Y_vse[idx_b]))
            navstivena_minima.append(x_min)

    elif f.dim <= 50:
        # Latin Hypercube vzorek nízko v údolí + BFGS s kvadratickou interpolací kroku
        n_lhs = min(25, max(1, f.budget // 20))
        X_init = _lhs(rng, n_lhs, 0.5 * lower, 0.5 * upper)
        Y_init = f.batch(X_init)

        for idx_s in np.argsort(Y_init):
            if f.budget - f.evaluations <= f.dim + 2:
                break
            _bfgs(f, X_init[idx_s], lower, upper, fx=float(Y_init[idx_s]), quad_ls=True)

        while f.budget - f.evaluations > f.dim + 2:
            _bfgs(f, rng.uniform(0.5 * lower, 0.5 * upper), lower, upper, quad_ls=True)

    else:
        if f.budget < 2 * f.dim + 10:
            while f.evaluations < f.budget:
                n = min(100, f.budget - f.evaluations)
                f.batch(rng.uniform(lower, upper, size=(n, f.dim)))
            return np.asarray(f.best_x)

        # 1) Parabolický screening všech 2000 os (h = 2.5) a detekce aktivního podprostoru
        vse = np.arange(f.dim)
        x, _, _, f0, fp, fm = _parabolicky_krok(f, np.zeros(f.dim), vse, 2.5, lower, upper)

        citlivost = np.maximum(np.abs(fp - f0), np.abs(fm - f0)) + np.abs(fp - fm)
        poradi_os = np.argsort(citlivost)[::-1]
        prah = 10.0 * citlivost[poradi_os[min(50, f.dim - 1)]]
        aktivni = poradi_os[citlivost[poradi_os] > prah]
        if len(aktivni) < 5 or len(aktivni) > 60:
            aktivni = poradi_os[:25]
        slabe = poradi_os[citlivost[poradi_os] <= prah]

        # 2) Lokální parabolické zpřesnění slabých os (h = 0.5) + uložení sklonu pro metodu sečen
        m1, m2 = min(1000, len(slabe)), min(450, len(slabe))
        rezerva_secny = 0
        if f.budget - f.evaluations > 2 * len(slabe) + 5000:
            x, t_pred, g_pred, _, _, _ = _parabolicky_krok(f, x, slabe, 0.5, lower, upper)
            rezerva_secny = m1 + m2 + 10

        # 3) Basin Hopping + BFGS na aktivních osách (střídá lokální skoky kolem best_x a restarty)
        strop = f.budget - rezerva_secny
        _bfgs(f, x, lower, upper, idx=aktivni, max_evals=min(1500, strop - f.evaluations),
              h=1e-7, quad_ls=False)
        krok_bh = 0
        while strop - f.evaluations > len(aktivni) + 5:
            start = x.copy()
            if krok_bh % 3 != 2 and f.best_x is not None:
                nej_akt = np.asarray(f.best_x, dtype=float)[aktivni]
                meritko = 1.2 if krok_bh % 3 == 0 else 2.0
                start[aktivni] = np.clip(
                    nej_akt + rng.normal(0.0, meritko, size=len(aktivni)),
                    lower[aktivni], upper[aktivni],
                )
            else:
                start[aktivni] = rng.uniform(0.75 * lower[aktivni], 0.75 * upper[aktivni])
            krok_bh += 1
            _bfgs(f, start, lower, upper, idx=aktivni, max_evals=min(1300, strop - f.evaluations),
                  h=1e-7, quad_ls=False)

        # 4) Závěrečné superlineární dočištění nejcitlivějších slabých os metodou sečen
        if rezerva_secny > 0 and f.best_x is not None:
            x_nej = np.asarray(f.best_x, dtype=float).copy()
            x_nej, tp1, gp1 = _secny_krok(
                f, x_nej, slabe[:m1], t_pred[:m1], g_pred[:m1], 1e-3, lower, upper
            )
            if f.budget - f.evaluations >= m2 + 2:
                x_nej, _, _ = _secny_krok(
                    f, x_nej, slabe[:m2], tp1[:m2], gp1[:m2], 2e-4, lower, upper
                )
            if f.budget - f.evaluations >= 1:
                f(x_nej)

    if f.best_x is None and f.evaluations < f.budget:
        n = min(10, f.budget - f.evaluations)
        f.batch(rng.uniform(lower, upper, size=(n, f.dim)))

    return np.asarray(f.best_x)
