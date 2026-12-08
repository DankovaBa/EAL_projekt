"""Optimalizační metody pro úlohu B09 – Evoluce autíček.

Obsahuje:
- nahodne_hledani: rovnoměrné náhodné vzorkování (baseline)
- ga_evoluce: genetický algoritmus ve dvou režimech:
    * "strukturalni" – segmentové křížení paprsků, párové křížení kol (úhel + poloměr)
      a kruhová adaptivní mutace úhlů modulo 2*pi
    * "naivni" – ablace s uniformním křížením po číslech a lineárním ořezem úhlů
- cmaes_evoluce: CMA-ES v normalizovaném prostoru s rozvinutými (cyklickými) úhly kol
- memeticky_ga_evoluce: Paretův memetický GA (vzdálenost + rychlost, hybridní inicializace
  lehkého rozvoru a víceškálové řídké lokální doladění) pro překonání bariéry 200 m
- zhodnot_na_tratich: vyhodnocení genomu na sadě tratí (např. neviděné seedy 1..10)
"""

from __future__ import annotations

import multiprocessing as mp
from typing import Sequence

import cma
import numpy as np

from auticka import (
    DELKA_GENOMU,
    MEZE,
    POCET_KOL,
    POCET_PAPRSKU,
    nahodny_genom,
    oriz,
    simuluj,
)


def _eval_single(args: tuple[np.ndarray, int]) -> float:
    """Worker funkce pro paralelní simulaci na jedné trati (bezpečná pro spawn)."""
    genom, seed = args
    return float(simuluj(genom, seed=int(seed)))


def _eval_multi(args: tuple[np.ndarray, tuple[int, ...]]) -> float:
    """Worker funkce pro průměrnou vzdálenost přes více tratí."""
    genom, seeds = args
    return float(np.mean([simuluj(genom, seed=int(s)) for s in seeds]))


def _eval_speed_single(args: tuple[np.ndarray, int]) -> tuple[float, float]:
    """Worker vracející (vzdálenost, průměrnou rychlost postupu k nejzazšímu bodu)."""
    genom, seed = args
    d, z = simuluj(genom, seed=int(seed), zaznam=True)
    if d <= 1.0 or len(z["t"]) < 2:
        return float(d), 0.0
    xs = z["karoserie"][:, 0] - z["karoserie"][0, 0]
    idx = int(np.argmax(xs >= max(0.0, d - 0.15)))
    t_reach = max(1.0, float(z["t"][idx]))
    return float(d), float(d) / t_reach


def _eval_speed_multi(args: tuple[np.ndarray, tuple[int, ...]]) -> tuple[float, float]:
    """Worker vracející průměrné (vzdálenost, rychlost) přes více tratí."""
    genom, seeds = args
    res = [_eval_speed_single((genom, int(s))) for s in seeds]
    return float(np.mean([r[0] for r in res])), float(np.mean([r[1] for r in res]))


def vyhodnot_davku(
    genomy: Sequence[np.ndarray],
    seeds: int | Sequence[int] = 0,
    pool: mp.pool.Pool | None = None,
) -> np.ndarray:
    """Vyhodnotí dávku genomů paralelně (je-li dodán Pool) na jedné či více tratích."""
    if isinstance(seeds, (int, np.integer)):
        ulohy = [(np.asarray(g, dtype=float), int(seeds)) for g in genomy]
        worker = _eval_single
    else:
        seeds_tuple = tuple(int(s) for s in seeds)
        ulohy = [(np.asarray(g, dtype=float), seeds_tuple) for g in genomy]
        worker = _eval_multi

    if pool is not None and len(ulohy) > 1:
        vysledky = pool.map(worker, ulohy)
    else:
        vysledky = [worker(u) for u in ulohy]
    return np.asarray(vysledky, dtype=float)


def _pocet_sim_na_jedince(seeds: int | Sequence[int]) -> int:
    return 1 if isinstance(seeds, (int, np.integer)) else len(seeds)


def _zaznam_generace(
    gen_idx: int,
    genomy: list[np.ndarray],
    vzdalenosti: np.ndarray,
    nejlepsi_genom: np.ndarray,
    nejlepsi_d: float,
    sim_celkem: int,
) -> dict:
    return {
        "gen": gen_idx,
        "genomy": [np.asarray(g, dtype=float).copy() for g in genomy],
        "vzdalenosti": vzdalenosti.copy(),
        "nejlepsi_d": float(nejlepsi_d),
        "nejlepsi_v_gen": float(np.max(vzdalenosti)),
        "median_d": float(np.median(vzdalenosti)),
        "nejlepsi_genom": nejlepsi_genom.copy(),
        "sim_celkem": int(sim_celkem),
    }


def nahodne_hledani(
    rozpocet: int = 1600,
    pop_size: int = 40,
    seeds: int | Sequence[int] = 0,
    rng_seed: int = 42,
    pool: mp.pool.Pool | None = None,
) -> dict:
    """Náhodné hledání jako srovnávací baseline při stejném rozpočtu simulací."""
    rng = np.random.default_rng(rng_seed)
    cena = _pocet_sim_na_jedince(seeds)
    max_jedincu = max(1, rozpocet // cena)

    historie = []
    konv_evals = []
    konv_best = []
    nejlepsi_d = -1.0
    nejlepsi_genom = nahodny_genom(rng)

    vyhodnoceno = 0
    gen_idx = 0
    while vyhodnoceno < max_jedincu:
        n_davka = min(pop_size, max_jedincu - vyhodnoceno)
        genomy = [nahodny_genom(rng) for _ in range(n_davka)]
        d = vyhodnot_davku(genomy, seeds=seeds, pool=pool)

        for g, val in zip(genomy, d):
            vyhodnoceno += 1
            if val > nejlepsi_d:
                nejlepsi_d = float(val)
                nejlepsi_genom = g.copy()
            konv_evals.append(vyhodnoceno * cena)
            konv_best.append(nejlepsi_d)

        historie.append(
            _zaznam_generace(gen_idx, genomy, d, nejlepsi_genom, nejlepsi_d, vyhodnoceno * cena)
        )
        gen_idx += 1

    return {
        "metoda": "Náhodné hledání",
        "generace": historie,
        "konvergence_evals": konv_evals,
        "konvergence_best": konv_best,
        "nejlepsi_genom": nejlepsi_genom,
        "nejlepsi_d": float(nejlepsi_d),
        "rozpocet_pouzity": vyhodnoceno * cena,
    }


def _turnaj(vzdalenosti: np.ndarray, rng: np.random.Generator, k: int = 3) -> int:
    k = min(k, len(vzdalenosti))
    kandidati = rng.choice(len(vzdalenosti), size=k, replace=False)
    return int(kandidati[int(np.argmax(vzdalenosti[kandidati]))])


def _kriz_strukturalni(
    r1: np.ndarray, r2: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Strukturní křížení: úsekové na paprscích + párové (úhel, poloměr) na kolech."""
    d1, d2 = r1.copy(), r2.copy()

    # 1) Karoserie: souvislý kruhový úsek sousedních paprsků od rodiče 2 do rodiče 1 a naopak
    start = int(rng.integers(0, POCET_PAPRSKU))
    delka = int(rng.integers(1, POCET_PAPRSKU))
    idx_paprsky = [(start + k) % POCET_PAPRSKU for k in range(delka)]
    d1[idx_paprsky] = r2[idx_paprsky]
    d2[idx_paprsky] = r1[idx_paprsky]

    # 2) Kola: seřadit podle úhlu v každém rodiči a dědit vždy celý pár (úhel, poloměr)
    u_slice = slice(POCET_PAPRSKU, POCET_PAPRSKU + POCET_KOL)
    p_slice = slice(POCET_PAPRSKU + POCET_KOL, DELKA_GENOMU)
    o1 = np.argsort(r1[u_slice])
    o2 = np.argsort(r2[u_slice])
    u1, p1 = r1[u_slice][o1], r1[p_slice][o1]
    u2, p2 = r2[u_slice][o2], r2[p_slice][o2]

    maska = rng.random(POCET_KOL) < 0.5
    d1[u_slice] = np.where(maska, u1, u2)
    d1[p_slice] = np.where(maska, p1, p2)
    d2[u_slice] = np.where(maska, u2, u1)
    d2[p_slice] = np.where(maska, p2, p1)
    return d1, d2


def _kriz_naivni(
    r1: np.ndarray, r2: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Naivní uniformní křížení po jednotlivých číslech (rozbíjí páry i sousedství)."""
    maska = rng.random(DELKA_GENOMU) < 0.5
    d1 = np.where(maska, r1, r2)
    d2 = np.where(maska, r2, r1)
    return d1, d2


def _mutuj_strukturalni(
    g: np.ndarray, skála: float, rng: np.random.Generator
) -> np.ndarray:
    """Adaptivní Gaussova mutace s kruhovým wrappingem úhlů kol modulo 2*pi."""
    out = g.copy()
    rozsah = MEZE[:, 1] - MEZE[:, 0]

    # Paprsky a poloměry kol
    for i in list(range(POCET_PAPRSKU)) + list(range(POCET_PAPRSKU + POCET_KOL, DELKA_GENOMU)):
        if rng.random() < 0.28:
            if rng.random() < 0.05:
                out[i] = rng.uniform(MEZE[i, 0], MEZE[i, 1])
            else:
                out[i] += rng.normal(0.0, skála * rozsah[i])

    # Úhly kol: kruhová mutace bez umělé stěny na 0 / 2*pi
    for i in range(POCET_PAPRSKU, POCET_PAPRSKU + POCET_KOL):
        if rng.random() < 0.30:
            if rng.random() < 0.06:
                out[i] = rng.uniform(0.0, 2.0 * np.pi)
            else:
                out[i] += rng.normal(0.0, skála * 2.0 * np.pi)

    return oriz(out)


def _mutuj_naivni(
    g: np.ndarray, skála: float, rng: np.random.Generator
) -> np.ndarray:
    """Naivní mutace s lineárním ořezem úhlů na [0, 2*pi] místo modulo."""
    out = g.copy()
    rozsah = MEZE[:, 1] - MEZE[:, 0]
    for i in range(DELKA_GENOMU):
        if rng.random() < 0.28:
            out[i] += rng.normal(0.0, skála * rozsah[i])
    return np.clip(out, MEZE[:, 0], MEZE[:, 1])


def ga_evoluce(
    rozpocet: int = 1600,
    pop_size: int = 40,
    rezim: str = "strukturalni",
    seeds: int | Sequence[int] = 0,
    rng_seed: int = 42,
    pool: mp.pool.Pool | None = None,
) -> dict:
    """Genetický algoritmus (rezim: 'strukturalni' nebo 'naivni')."""
    if rezim not in {"strukturalni", "naivni"}:
        raise ValueError(f"Neznámý režim GA: {rezim}")

    rng = np.random.default_rng(rng_seed)
    cena = _pocet_sim_na_jedince(seeds)
    elita_n = 2
    n_generaci = max(1, rozpocet // (pop_size * cena))

    populace = [nahodny_genom(rng) for _ in range(pop_size)]
    historie = []
    konv_evals = []
    konv_best = []
    nejlepsi_d = -1.0
    nejlepsi_genom = populace[0].copy()
    vyhodnoceno = 0

    for gen_idx in range(n_generaci):
        d = vyhodnot_davku(populace, seeds=seeds, pool=pool)
        for g, val in zip(populace, d):
            vyhodnoceno += 1
            if val > nejlepsi_d:
                nejlepsi_d = float(val)
                nejlepsi_genom = g.copy()
            konv_evals.append(vyhodnoceno * cena)
            konv_best.append(nejlepsi_d)

        historie.append(
            _zaznam_generace(gen_idx, populace, d, nejlepsi_genom, nejlepsi_d, vyhodnoceno * cena)
        )

        if gen_idx == n_generaci - 1:
            break

        # Adaptivní škála mutace: od 0.20 do 0.04
        progres = gen_idx / max(1, n_generaci - 1)
        skala = 0.20 * (0.20 ** progres)

        poradi = np.argsort(-d)
        nova_pop = [populace[int(i)].copy() for i in poradi[:elita_n]]

        while len(nova_pop) < pop_size:
            i1 = _turnaj(d, rng, k=3)
            i2 = _turnaj(d, rng, k=3)
            r1, r2 = populace[i1], populace[i2]

            if rng.random() < 0.75:
                if rezim == "strukturalni":
                    c1, c2 = _kriz_strukturalni(r1, r2, rng)
                else:
                    c1, c2 = _kriz_naivni(r1, r2, rng)
            else:
                c1, c2 = r1.copy(), r2.copy()

            if rezim == "strukturalni":
                c1 = _mutuj_strukturalni(c1, skala, rng)
                c2 = _mutuj_strukturalni(c2, skala, rng)
            else:
                c1 = _mutuj_naivni(c1, skala, rng)
                c2 = _mutuj_naivni(c2, skala, rng)

            nova_pop.append(c1)
            if len(nova_pop) < pop_size:
                nova_pop.append(c2)

        populace = nova_pop

    nazev = "GA (strukturní + kruhový)" if rezim == "strukturalni" else "GA (naivní ablace)"
    return {
        "metoda": nazev,
        "generace": historie,
        "konvergence_evals": konv_evals,
        "konvergence_best": konv_best,
        "nejlepsi_genom": nejlepsi_genom,
        "nejlepsi_d": float(nejlepsi_d),
        "rozpocet_pouzity": vyhodnoceno * cena,
    }


def _odraz_01(x: np.ndarray) -> np.ndarray:
    """Zrcadlový odraz souřadnic do intervalu [0, 1]."""
    y = np.mod(x, 2.0)
    return np.where(y > 1.0, 2.0 - y, y)


def _u_na_genom(u: np.ndarray) -> np.ndarray:
    """Převede latentní vektor u v R^14 na genom: paprsky a poloměry zrcadlí, úhly balí mod 1."""
    u = np.asarray(u, dtype=float)
    z = np.empty(DELKA_GENOMU, dtype=float)
    idx_lin = list(range(POCET_PAPRSKU)) + list(range(POCET_PAPRSKU + POCET_KOL, DELKA_GENOMU))
    z[idx_lin] = _odraz_01(u[idx_lin])
    idx_ang = slice(POCET_PAPRSKU, POCET_PAPRSKU + POCET_KOL)
    z[idx_ang] = np.mod(u[idx_ang], 1.0)
    g = MEZE[:, 0] + z * (MEZE[:, 1] - MEZE[:, 0])
    return oriz(g)


def cmaes_evoluce(
    rozpocet: int = 1600,
    pop_size: int = 20,
    seeds: int | Sequence[int] = 0,
    rng_seed: int = 42,
    pool: mp.pool.Pool | None = None,
) -> dict:
    """CMA-ES v normalizovaném prostoru s volným cyklickým obalením úhlů kol."""
    cena = _pocet_sim_na_jedince(seeds)
    max_jedincu = max(pop_size, rozpocet // cena)
    n_generaci = max(1, max_jedincu // pop_size)

    u0 = np.full(DELKA_GENOMU, 0.5)
    opts = {
        "popsize": pop_size,
        "seed": int(rng_seed),
        "verbose": -9,
        "verb_log": 0,
        "maxiter": n_generaci,
    }
    es = cma.CMAEvolutionStrategy(u0, 0.28, opts)

    historie = []
    konv_evals = []
    konv_best = []
    nejlepsi_d = -1.0
    nejlepsi_genom = _u_na_genom(u0)
    vyhodnoceno = 0

    for gen_idx in range(n_generaci):
        kandidati_u = es.ask()
        genomy = [_u_na_genom(u) for u in kandidati_u]
        d = vyhodnot_davku(genomy, seeds=seeds, pool=pool)

        # CMA-ES minimalizuje -> předáme zápornou vzdálenost
        es.tell(kandidati_u, (-d).tolist())

        for g, val in zip(genomy, d):
            vyhodnoceno += 1
            if val > nejlepsi_d:
                nejlepsi_d = float(val)
                nejlepsi_genom = g.copy()
            konv_evals.append(vyhodnoceno * cena)
            konv_best.append(nejlepsi_d)

        historie.append(
            _zaznam_generace(gen_idx, genomy, d, nejlepsi_genom, nejlepsi_d, vyhodnoceno * cena)
        )
        if es.stop():
            break

    return {
        "metoda": "CMA-ES (rozvinuté úhly)",
        "generace": historie,
        "konvergence_evals": konv_evals,
        "konvergence_best": konv_best,
        "nejlepsi_genom": nejlepsi_genom,
        "nejlepsi_d": float(nejlepsi_d),
        "rozpocet_pouzity": vyhodnoceno * cena,
    }


def _sample_lehky_rozvor(rng: np.random.Generator) -> np.ndarray:
    """Fyzikálně informovaný vzorek: lehká karoserie s dlouhým rozvorem a většími koly."""
    g = np.zeros(DELKA_GENOMU, dtype=float)
    g[:POCET_PAPRSKU] = rng.uniform(0.20, 0.38, POCET_PAPRSKU)
    a0 = int(rng.integers(0, 4))
    a1 = (a0 + 4) % POCET_PAPRSKU
    g[a0] = rng.uniform(1.25, 1.60)
    g[a1] = rng.uniform(1.25, 1.60)
    if rng.random() < 0.45:
        g[(a0 + int(rng.choice([1, 2, 6, 7]))) % POCET_PAPRSKU] = rng.uniform(0.3, 0.9)
    u0 = a0 * np.pi / 4.0
    u1 = a1 * np.pi / 4.0
    g[8] = u0 + rng.normal(0.0, 0.20)
    g[9] = u1 + rng.normal(0.0, 0.20)
    g[10] = (u1 if rng.random() < 0.6 else u0) + rng.normal(0.0, 0.55)
    g[11] = rng.uniform(0.55, 0.90)
    g[12] = rng.uniform(0.65, 0.90)
    g[13] = rng.uniform(0.15, 0.65)
    return oriz(g)


def memeticky_ga_evoluce(
    rozpocet: int = 4800,
    pop_size: int = 48,
    seeds: int | Sequence[int] = 0,
    rng_seed: int = 44,
    pool: mp.pool.Pool | None = None,
) -> dict:
    """Paretův memetický GA (vzdálenost + rychlost) s víceškálovým lokálním doladěním."""
    rng = np.random.default_rng(rng_seed)
    span = MEZE[:, 1] - MEZE[:, 0]
    cena = _pocet_sim_na_jedince(seeds)
    n_generaci = max(1, rozpocet // (pop_size * cena))

    # Hybridní inicializace: polovina rovnoměrná z MEZE, polovina lehký dlouhý rozvor
    populace = [
        _sample_lehky_rozvor(rng) if i < pop_size // 2 else nahodny_genom(rng)
        for i in range(pop_size)
    ]

    historie = []
    konv_evals = []
    konv_best = []
    nejlepsi_d = -1.0
    nejlepsi_genom = populace[0].copy()
    vyhodnoceno = 0
    elites: list[tuple[np.ndarray, float, float]] = []

    def vyber_elity(polozky: list[tuple[np.ndarray, float, float]]) -> list[tuple[np.ndarray, float, float]]:
        el: list[tuple[np.ndarray, float, float]] = []

        def pridej_unikatni(serazene, limit: int, prah: float) -> None:
            pridano = 0
            for it in serazene:
                if all(np.linalg.norm((it[0] - u[0]) / span) > prah for u in el):
                    el.append(it)
                    pridano += 1
                if pridano >= limit:
                    break

        pridej_unikatni(sorted(polozky, key=lambda e: -e[1]), 8, 0.008)
        prah_d = max(40.0, 0.72 * max(e[1] for e in polozky))
        rychli = [e for e in polozky if e[1] >= prah_d]
        pridej_unikatni(sorted(rychli, key=lambda e: -e[2]), 5, 0.015)
        pridej_unikatni(sorted(polozky, key=lambda e: -(e[1] + 6.0 * e[2])), 4, 0.015)
        return el

    for gen_idx in range(n_generaci):
        if isinstance(seeds, (int, np.integer)):
            ulohy = [(np.asarray(g, dtype=float), int(seeds)) for g in populace]
            worker = _eval_speed_single
        else:
            seeds_tuple = tuple(int(s) for s in seeds)
            ulohy = [(np.asarray(g, dtype=float), seeds_tuple) for g in populace]
            worker = _eval_speed_multi

        if pool is not None and len(ulohy) > 1:
            res = pool.map(worker, ulohy)
        else:
            res = [worker(u) for u in ulohy]

        d = np.asarray([r[0] for r in res], dtype=float)
        v = np.asarray([r[1] for r in res], dtype=float)

        for g, val in zip(populace, d):
            vyhodnoceno += 1
            if val > nejlepsi_d:
                nejlepsi_d = float(val)
                nejlepsi_genom = g.copy()
            konv_evals.append(vyhodnoceno * cena)
            konv_best.append(nejlepsi_d)

        historie.append(
            _zaznam_generace(gen_idx, populace, d, nejlepsi_genom, nejlepsi_d, vyhodnoceno * cena)
        )

        kandidati = elites + [
            (populace[i].copy(), float(d[i]), float(v[i])) for i in range(pop_size)
        ]
        elites = vyber_elity(kandidati)

        if gen_idx == n_generaci - 1:
            break

        nova_pop = [elites[0][0].copy()]
        if len(elites) > 1:
            nova_pop.append(elites[1][0].copy())

        # Víceškálové řídké lokální sondy kolem rozmanitých Paretových elit
        for e in elites[: min(8, len(elites))]:
            for sc in (0.001, 0.008, 0.035):
                if len(nova_pop) >= pop_size:
                    break
                c = e[0].copy()
                n_m = int(rng.choice([1, 1, 2, 2, 3, 4]))
                idx_m = rng.choice(DELKA_GENOMU, size=n_m, replace=False)
                for ii in idx_m:
                    if POCET_PAPRSKU <= ii < POCET_PAPRSKU + POCET_KOL:
                        c[ii] += rng.normal(0.0, sc * 2.0 * np.pi)
                    else:
                        c[ii] += rng.normal(0.0, sc * span[ii])
                nova_pop.append(oriz(c))

        # Strukturní křížení elit + občasní čerství jedinci pro udržení diverzity
        while len(nova_pop) < pop_size:
            if rng.random() < 0.08:
                nova_pop.append(
                    _sample_lehky_rozvor(rng) if rng.random() < 0.5 else nahodny_genom(rng)
                )
                continue
            r1 = elites[int(rng.integers(len(elites)))][0]
            r2 = elites[int(rng.integers(len(elites)))][0]
            c = r1.copy()
            if rng.random() < 0.75:
                st = int(rng.integers(POCET_PAPRSKU))
                ln = int(rng.integers(1, POCET_PAPRSKU))
                for k in range(ln):
                    c[(st + k) % POCET_PAPRSKU] = r2[(st + k) % POCET_PAPRSKU]
                u_sl = slice(POCET_PAPRSKU, POCET_PAPRSKU + POCET_KOL)
                p_sl = slice(POCET_PAPRSKU + POCET_KOL, DELKA_GENOMU)
                o1, o2 = np.argsort(r1[u_sl]), np.argsort(r2[u_sl])
                mw = rng.random(POCET_KOL) < 0.5
                c[u_sl] = np.where(mw, r1[u_sl][o1], r2[u_sl][o2])
                c[p_sl] = np.where(mw, r1[p_sl][o1], r2[p_sl][o2])
            sc = float(rng.choice([0.003, 0.018, 0.06, 0.16]))
            n_m = int(rng.choice([1, 2, 3, 5]))
            idx_m = rng.choice(DELKA_GENOMU, size=n_m, replace=False)
            for ii in idx_m:
                if POCET_PAPRSKU <= ii < POCET_PAPRSKU + POCET_KOL:
                    c[ii] += rng.normal(0.0, sc * 2.0 * np.pi)
                else:
                    c[ii] += rng.normal(0.0, sc * span[ii])
            nova_pop.append(oriz(c))

        populace = nova_pop[:pop_size]

    return {
        "metoda": "GA memetický (rychlost + lokální doladění)",
        "generace": historie,
        "konvergence_evals": konv_evals,
        "konvergence_best": konv_best,
        "nejlepsi_genom": nejlepsi_genom,
        "nejlepsi_d": float(nejlepsi_d),
        "rozpocet_pouzity": vyhodnoceno * cena,
    }


def zhodnot_na_tratich(
    genom: np.ndarray,
    seedy: Sequence[int],
    pool: mp.pool.Pool | None = None,
) -> np.ndarray:
    """Vyhodnotí jeden genom na seznamu různých tratí (seedů)."""
    ulohy = [(np.asarray(genom, dtype=float), int(s)) for s in seedy]
    if pool is not None and len(ulohy) > 1:
        return np.asarray(pool.map(_eval_single, ulohy), dtype=float)
    return np.asarray([_eval_single(u) for u in ulohy], dtype=float)
