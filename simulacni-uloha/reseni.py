"""Simulační úloha S05 – Tetris: váhy, které vydrží i na nových hrách.

Spuštění z kořene repozitáře:
    uv run python simulacni-uloha/reseni.py
Zkrácený běh (pro rychlé ověření kódu):
    uv run python simulacni-uloha/reseni.py --rychle

Optimalizuje 8 vah lineárního vyhodnocení desky Tetrisu (6x12, max 500 dílků)
při přísném rozpočtu 1000 odehraných her na jeden běh optimalizace.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mplconfig"))

import cma
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from scipy import stats

optuna.logging.set_verbosity(optuna.logging.WARNING)

ZDE = Path(__file__).resolve().parent
VYSTUPY = ZDE / "vystupy"
RESENI = VYSTUPY / "reseni.json"
sys.path.insert(0, str(ZDE))  # simulator.py ze stejné složky i při importu z testu

ROZPOCET = 1000
SEEDY = list(range(10))
TOL = 1e-9

# Disjunktní rozsahy seedů (žádný překryv mezi trénováním, kontrolou a turnajem):
# - trénovací seedy běhu s: [s * 100_000, s * 100_000 + 99_999]  (pro s < 100 vždy < 10_000_000)
# - nezávislá kontrola:    [10_000_000, 10_000_000 + N_KONTROLA)
# - ověřovací turnaj:      [20_000_000, 20_000_000 + N_TURNAJ)
TR_BLOK = 100_000
KONTROLA_OFFSET = 10_000_000
TURNAJ_OFFSET = 20_000_000
N_KONTROLA = 500
N_FINAL = 1000
N_TURNAJ = 1000

# Váhy z literatury pro srovnání (pořadí odpovídá simulator.NAZVY_RYSU)
DELLACHERIE_VAHY = np.array([-1.0, 1.0, -1.0, -1.0, -4.0, -1.0, 0.0, 0.0], dtype=float)
BCTS_VAHY = np.array([-12.63, 6.60, -9.22, -19.77, -13.08, -10.49, -1.61, -24.04], dtype=float)
NAZVY_RYSU = [
    "vyska_dopadu",
    "erodovane",
    "prechody_radku",
    "prechody_sloupcu",
    "diry",
    "studny",
    "hloubka_der",
    "radky_s_dirami",
]


def nacti_simulator():
    """Vrátí modul simulator.py."""
    if not (ZDE / "simulator.py").exists():
        raise FileNotFoundError("rozbalte archiv úlohy do simulacni-uloha/ (chybí simulator.py)")
    import simulator

    return simulator


def kontrolni_seedy(n=N_KONTROLA):
    """Deterministické kontrolní seedy zcela disjunktní od trénovacích i turnajových."""
    return np.arange(KONTROLA_OFFSET, KONTROLA_OFFSET + n, dtype=int)


def turnajove_seedy(n=N_TURNAJ):
    """Deterministické seedy simulovaného turnaje (třetí nezávislá sada)."""
    return np.arange(TURNAJ_OFFSET, TURNAJ_OFFSET + n, dtype=int)


def je_pripustne(x):
    """Ověří, že ``x`` je konečný 8prvkový vektor vah s nenulovou normou."""
    try:
        arr = np.asarray(x, dtype=float)
    except (TypeError, ValueError):
        return False
    if arr.ndim != 1 or arr.shape[0] != 8:
        return False
    if not np.all(np.isfinite(arr)):
        return False
    return float(np.linalg.norm(arr)) > 1e-12


def normalizuj_vahy(x):
    """Převede váhy na jednotkový L2 vektor (využívá pozitivní škálovací invariance)."""
    arr = np.asarray(x, dtype=float).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12 or not np.all(np.isfinite(arr)):
        return arr
    return arr / norm


# ---------------------------------------------------------------- (a) co vidí optimalizátor

def vytvor_ucel(sim, seed):
    """Vrátí účelovou funkci pro jeden běh optimalizace (menší = lepší, tj. -průměr řad).

    Každé volání spotřebovává čerstvé seedy z bloku ``[seed * 100_000, (seed + 1) * 100_000)``,
    takže se trénovací hry nikdy nepřekrývají s kontrolou ani s turnajem.
    """
    if seed < 0 or (seed + 1) * TR_BLOK > KONTROLA_OFFSET:
        raise ValueError(f"seed {seed} mimo povolený trénovací rozsah")
    stav = {"dalsi_seed": int(seed) * TR_BLOK}

    def ucel(x, n_her=4, sdilene=True):
        n_her = int(n_her)
        if n_her <= 0:
            raise ValueError("n_her musí být kladné")
        arr = np.asarray(x, dtype=float)
        if arr.ndim == 1:
            if stav["dalsi_seed"] + n_her > (int(seed) + 1) * TR_BLOK:
                raise RuntimeError("vyčerpán vyhrazený blok trénovacích seedů")
            seedy = np.arange(stav["dalsi_seed"], stav["dalsi_seed"] + n_her, dtype=int)
            stav["dalsi_seed"] += n_her
            if not je_pripustne(arr):
                return 0.0
            vysledek = sim.hraj(normalizuj_vahy(arr), seedy)
            return -float(np.mean(vysledek["rady"]))

        if arr.ndim == 2:
            m = arr.shape[0]
            potreba = n_her if sdilene else m * n_her
            if stav["dalsi_seed"] + potreba > (int(seed) + 1) * TR_BLOK:
                raise RuntimeError("vyčerpán vyhrazený blok trénovacích seedů")
            if sdilene:
                baze = np.arange(stav["dalsi_seed"], stav["dalsi_seed"] + n_her, dtype=int)
                stav["dalsi_seed"] += n_her
                seedy_flat = np.tile(baze, m)
            else:
                seedy_flat = np.arange(stav["dalsi_seed"], stav["dalsi_seed"] + m * n_her, dtype=int)
                stav["dalsi_seed"] += m * n_her

            platne = np.array([je_pripustne(row) for row in arr], dtype=bool)
            if not np.any(platne):
                return np.zeros(m, dtype=float)
            norm_arr = np.array([normalizuj_vahy(row) if ok else np.zeros(8) for row, ok in zip(arr, platne)])
            vahy_flat = np.repeat(norm_arr, n_her, axis=0)
            rady = sim.hraj(vahy_flat, seedy_flat)["rady"].reshape(m, n_her)
            hodnoty = -rady.mean(axis=1)
            hodnoty[~platne] = 0.0
            return hodnoty

        raise ValueError("vstup x musí být 1D vektor (8,) nebo 2D dávka (M, 8)")

    ucel._stav = stav  # pro testování ne-úniku seedů
    return ucel


def cena(x, *args, klic=None, **kwargs):
    """Každá odehraná hra stojí 1 jednotku rozpočtu (včetně opakovaných i sdílených her)."""
    n_her = int(kwargs.get("n_her", args[0] if args else 4))
    arr = np.asarray(x, dtype=float)
    if arr.ndim == 2:
        return int(arr.shape[0] * n_her)
    return int(n_her)


# ---------------------------------------------------------------- (b) nezávislá kontrola

def kontrola(x, sim, n_her=N_KONTROLA):
    """Ověří hotové řešení na pevných neviděných hrách mimo rozpočet."""
    if not je_pripustne(x):
        return {
            "hodnota": np.inf,
            "poruseni": 1.0,
            "rady_prumer": 0.0,
            "rady_std": 0.0,
            "rady_se": np.nan,
            "rady_median": 0.0,
            "vyher_podil": 0.0,
        }
    w = normalizuj_vahy(x)
    seedy = kontrolni_seedy(n_her)
    vys = sim.hraj(w, seedy)
    rady = vys["rady"].astype(float)
    dilky = vys["dilky"]
    prumer = float(np.mean(rady))
    std = float(np.std(rady, ddof=1))
    se = float(std / np.sqrt(len(rady)))
    return {
        "hodnota": -prumer,
        "poruseni": 0.0,
        "rady_prumer": prumer,
        "rady_std": std,
        "rady_se": se,
        "rady_median": float(np.median(rady)),
        "vyher_podil": float(np.mean(dilky >= 500)),
    }


# ---------------------------------------------------------------- rozpočet

class RozpocetVycerpan(RuntimeError):
    pass


class Pocitadlo:
    """Obal kolem účelové funkce hlídající rozpočet a průběh konvergence."""

    def __init__(self, fce, rozpocet, cena=lambda x, *a, **k: 1):
        self.fce, self.rozpocet, self.cena = fce, rozpocet, cena
        self.spotreba = {}
        self.prubeh = {}
        self.nejlepsi = {}
        self.zvolene, self.zvolena_hodnota = None, np.nan

    @property
    def spotrebovano(self):
        return sum(self.spotreba.values())

    @property
    def nejlepsi_y(self):
        return self.nejlepsi.get(None, (np.inf, None))[0]

    @property
    def nejlepsi_x(self):
        return self.nejlepsi.get(None, (np.inf, None))[1]

    def zvol(self, x, hodnota=None):
        """Hlásí řešení, za kterým metoda stojí, a odhad jeho hodnoty (menší = lepší)."""
        if hodnota is None:
            hodnota = self.nejlepsi_y if x is self.nejlepsi_x else np.nan
        self.zvolene, self.zvolena_hodnota = copy.deepcopy(x), float(hodnota)

    def __getitem__(self, klic):
        return lambda x, *args, **kwargs: self._volej(klic, x, *args, **kwargs)

    def __call__(self, x, *args, **kwargs):
        return self._volej(None, x, *args, **kwargs)

    def _volej(self, klic, x, *args, **kwargs):
        fce = self.fce if klic is None else self.fce[klic]
        c = self.cena(x, *args, klic=klic, **kwargs)
        zvlast = isinstance(self.rozpocet, dict)
        limit = self.rozpocet[klic] if zvlast else self.rozpocet
        if (self.spotreba.get(klic, 0) if zvlast else self.spotrebovano) + c > limit:
            raise RozpocetVycerpan(f"vyčerpán rozpočet {limit}" + (f" pro {klic}" if zvlast else ""))
        self.spotreba[klic] = self.spotreba.get(klic, 0) + c
        y = fce(x, *args, **kwargs)
        pary = [(x, y)] if np.ndim(y) == 0 else zip(x, np.ravel(y))
        for xi, yi in pary:
            if float(yi) < self.nejlepsi.get(klic, (np.inf,))[0]:
                self.nejlepsi[klic] = (float(yi), copy.deepcopy(xi))
        self.prubeh.setdefault(klic, []).append(
            (self.spotrebovano, self.nejlepsi.get(klic, (np.inf,))[0])
        )
        return y


# ---------------------------------------------------------------- metody optimalizace

def _vyhodnot_zaver(f, rozpocet, kandidat):
    """Všemi zbývajícími hrami uvnitř rozpočtu nestranně odhadne kvalitu finálních vah."""
    n_val = rozpocet - f.spotrebovano
    w = normalizuj_vahy(kandidat)
    if n_val > 0:
        odhad = float(f(w, n_her=n_val))
        f.zvol(w, odhad)
    return w


def optimalizuj_cem(f, rozpocet, seed, k_her=4, pop=14, elite=3, podil_rezervy=0.10, sdilene=True):
    """Noisy Cross-Entropy Method (Szita & Lőrincz) na jednotkové sféře S^7."""
    rng = np.random.default_rng(seed)
    rezerva = max(k_her, int(round(rozpocet * podil_rezervy)))
    limit_hledani = max(pop * k_her, rozpocet - rezerva)

    mu = np.zeros(8, dtype=float)
    sig = np.ones(8, dtype=float)
    alpha = 0.8
    gen = 0

    while f.spotrebovano + pop * k_her <= limit_hledani:
        X = mu + rng.standard_normal((pop, 8)) * sig
        X_n = np.array([normalizuj_vahy(row) for row in X])
        y = f(X_n, n_her=k_her, sdilene=sdilene)

        idx = np.argsort(y)[:elite]
        X_el = X_n[idx]
        mu_new = X_el.mean(axis=0)
        var_new = X_el.var(axis=0)
        noise = max(0.005, 0.10 * (0.80 ** gen))
        mu = normalizuj_vahy((1.0 - alpha) * mu + alpha * mu_new) if gen > 0 else normalizuj_vahy(mu_new)
        sig = np.sqrt((1.0 - alpha) * (sig ** 2) + alpha * (var_new + noise))
        f.zvol(mu, float(np.mean(y[idx])))
        gen += 1

    if not je_pripustne(mu):
        mu = normalizuj_vahy(f.nejlepsi_x)
    return _vyhodnot_zaver(f, rozpocet, mu)


def optimalizuj_cma(f, rozpocet, seed, k_her=4, pop=12, podil_rezervy=0.10, sdilene=True, diagonal=True):
    """CMA-ES (separabilní diagonální odhad kovariance pro krátký rozpočet) s holdout ověřením."""
    rezerva = max(k_her, int(round(rozpocet * podil_rezervy)))
    limit_hledani = max(pop * k_her, rozpocet - rezerva)

    opts = {
        "seed": int(seed) + 1,
        "popsize": pop,
        "verbose": -9,
        "verb_log": 0,
    }
    if diagonal:
        opts["CMA_diagonal"] = True
    es = cma.CMAEvolutionStrategy(np.zeros(8, dtype=float), 1.0, opts)

    while f.spotrebovano + pop * k_her <= limit_hledani:
        X = es.ask()
        X_n = np.array([normalizuj_vahy(row) for row in X])
        y = f(X_n, n_her=k_her, sdilene=sdilene)
        es.tell(X, y)
        w_cur = normalizuj_vahy(es.mean)
        if je_pripustne(w_cur):
            f.zvol(w_cur, float(np.mean(np.sort(y)[: max(2, pop // 3)])))

    w_mean = normalizuj_vahy(es.mean)
    if not je_pripustne(w_mean):
        w_mean = normalizuj_vahy(f.nejlepsi_x)
    return _vyhodnot_zaver(f, rozpocet, w_mean)


def optimalizuj_optuna(f, rozpocet, seed, k_her=4, podil_rezervy=0.10):
    """Bayesovská optimalizace pomocí Optuna TPE se závěrečným ověřením nejlepšího kandidáta."""
    rezerva = max(k_her, int(round(rozpocet * podil_rezervy)))
    limit_hledani = max(k_her, rozpocet - rezerva)

    sampler = optuna.samplers.TPESampler(seed=int(seed), n_startup_trials=20)
    study = optuna.create_study(direction="minimize", sampler=sampler)

    while f.spotrebovano + k_her <= limit_hledani:
        trial = study.ask()
        w_raw = np.array([trial.suggest_float(f"w{i}", -1.0, 1.0) for i in range(8)], dtype=float)
        if not je_pripustne(w_raw):
            w_raw = np.ones(8) / np.sqrt(8.0)
        w = normalizuj_vahy(w_raw)
        y = float(f(w, n_her=k_her))
        study.tell(trial, y)
        if study.best_trial.number == trial.number:
            f.zvol(w, y)

    best_w = normalizuj_vahy([study.best_params[f"w{i}"] for i in range(8)])
    return _vyhodnot_zaver(f, rozpocet, best_w)


def optimalizuj_nahodne(f, rozpocet, seed, k_her=4, podil_rezervy=0.10, sdilene=False):
    """Baseline: rovnoměrné náhodné hledání na jednotkové sféře S^7."""
    rng = np.random.default_rng(seed)
    rezerva = max(k_her, int(round(rozpocet * podil_rezervy)))
    limit_hledani = max(k_her, rozpocet - rezerva)
    n_kandidatu = limit_hledani // k_her

    X_raw = rng.standard_normal((n_kandidatu, 8))
    X = np.array([normalizuj_vahy(row) for row in X_raw])
    y = f(X, n_her=k_her, sdilene=sdilene)
    best_i = int(np.argmin(y))
    best_w = X[best_i]
    f.zvol(best_w, float(y[best_i]))
    return _vyhodnot_zaver(f, rozpocet, best_w)


METODY = {
    "cem": optimalizuj_cem,
    "cma_es": optimalizuj_cma,
    "optuna_tpe": optimalizuj_optuna,
    "random_search": optimalizuj_nahodne,
}


# ---------------------------------------------------------------- (c) srovnání a výběr

def vyber(behy):
    """Vybere běh hlavní metody s mediánovým odhadem ``ucel`` (nikdy podle kontroly)."""
    hlavni = sorted(
        (b for b in behy if b["metoda"] == next(iter(METODY))),
        key=lambda b: np.nan_to_num(b["ucel"], nan=np.inf),
    )
    return hlavni[(len(hlavni) - 1) // 2]


def _do_json(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, (list, tuple)):
        return [_do_json(v) for v in x]
    if isinstance(x, dict):
        return {str(k): _do_json(v) for k, v in x.items()}
    return x


def uloz(x, cesta, sim, **info):
    """Uloží řešení a metadata do JSON."""
    zaznam = dict(reseni=_do_json(x), **{k: _do_json(v) for k, v in info.items()})
    Path(cesta).write_text(json.dumps(zaznam, indent=2, ensure_ascii=False))


def nacti(cesta, sim):
    """Načte uložené řešení jako NumPy vektor vah a slovník metadat."""
    zaznam = json.loads(Path(cesta).read_text())
    return np.asarray(zaznam.pop("reseni"), dtype=float), zaznam


def kvartily(hodnoty):
    """Medián a kvartily; neúspěšné běhy (inf) jsou nejhorší."""
    with np.errstate(invalid="ignore"):
        q1, med, q3 = np.percentile(hodnoty, [25, 50, 75])
    return float(med), float(q1), float(q3)


def _spust_beh(jmeno, metoda_fn, sim, seed, rozpocet=ROZPOCET, n_kontrola=N_KONTROLA):
    f = Pocitadlo(vytvor_ucel(sim, seed), rozpocet, cena=cena)
    try:
        vraceno = metoda_fn(f, rozpocet, seed)
        if vraceno is not None and not np.array_equal(np.asarray(vraceno), np.asarray(f.zvolene)):
            f.zvol(vraceno)
    except RozpocetVycerpan:
        pass
    x = f.zvolene
    if x is None:
        k = dict(hodnota=np.inf, poruseni=np.inf, rady_prumer=0.0, rady_se=np.nan, vyher_podil=0.0)
    else:
        k = kontrola(x, sim, n_her=n_kontrola)
    return dict(
        metoda=jmeno,
        seed=seed,
        spotrebovano=f.spotrebovano,
        ucel=f.zvolena_hodnota,
        ucel_raw=f.nejlepsi_y,
        x=x,
        prubeh=f.prubeh,
        kontrola=k,
        hodnota=k["hodnota"],
        poruseni=k["poruseni"],
    )


# ---------------------------------------------------------------- analýzy a experimenty

def analyza_vlivu_k(sim, seedy, n_kontrola):
    """Experiment 1: Vliv počtu her K na jedno vyhodnocení při pevném rozpočtu 1000."""
    k_hodnoty = [1, 4, 10, 20, 50]
    radky = []
    for k in k_hodnoty:
        konfigy = [
            ("cem", lambda f, r, s, kk=k: optimalizuj_cem(f, r, s, k_her=kk, pop=14 if kk <= 10 else 10, elite=3)),
            ("cma_es", lambda f, r, s, kk=k: optimalizuj_cma(f, r, s, k_her=kk, pop=12 if kk <= 10 else 8)),
            ("random_search", lambda f, r, s, kk=k: optimalizuj_nahodne(f, r, s, k_her=kk)),
        ]
        for jmeno, fn in konfigy:
            behy_k = [_spust_beh(jmeno, fn, sim, s, ROZPOCET, n_kontrola) for s in seedy]
            raw_rady = [-b["ucel_raw"] for b in behy_k]
            zvol_rady = [-b["ucel"] for b in behy_k]
            kon_rady = [b["kontrola"]["rady_prumer"] for b in behy_k]
            radky.append({
                "metoda": jmeno,
                "k_her": k,
                "raw_median": float(np.median(raw_rady)),
                "raw_q1": float(np.percentile(raw_rady, 25)),
                "raw_q3": float(np.percentile(raw_rady, 75)),
                "zvol_median": float(np.median(zvol_rady)),
                "kontrola_median": float(np.median(kon_rady)),
                "kontrola_q1": float(np.percentile(kon_rady, 25)),
                "kontrola_q3": float(np.percentile(kon_rady, 75)),
                "nadhodnoceni_median": float(np.median(np.array(raw_rady) - np.array(kon_rady))),
            })
    df = pd.DataFrame(radky)
    df.to_csv(VYSTUPY / "vliv_k.csv", index=False)
    return df


def analyza_literatury_a_turnaje(vybrany_beh, sim, n_kontrola, n_turnaj):
    """Nezávislá kontrola proti literatuře a ověření slibu pro pořadatele turnaje."""
    w_vybrane = normalizuj_vahy(vybrany_beh["x"])
    seedy_kon = kontrolni_seedy(n_kontrola)
    seedy_tur = turnajove_seedy(n_turnaj)

    kandidati = {
        "Nase_reseni": w_vybrane,
        "BCTS_literatura": normalizuj_vahy(BCTS_VAHY),
        "Dellacherie_literatura": normalizuj_vahy(DELLACHERIE_VAHY),
    }

    rady_kon = {}
    rady_tur = {}
    radky_lit = []
    for nazev, w in kandidati.items():
        vk = sim.hraj(w, seedy_kon)
        vt = sim.hraj(w, seedy_tur)
        rk = vk["rady"].astype(float)
        rt = vt["rady"].astype(float)
        rady_kon[nazev] = rk
        rady_tur[nazev] = rt
        mean_r = float(rk.mean())
        std_r = float(rk.std(ddof=1))
        se_r = float(std_r / np.sqrt(len(rk)))
        t_95_r = float(stats.t.ppf(0.95, df=len(rk) - 1))
        radky_lit.append({
            "model": nazev,
            "kontrola_n": len(rk),
            "kontrola_prumer": mean_r,
            "kontrola_std": std_r,
            "kontrola_se": se_r,
            "kontrola_lcb95": mean_r - t_95_r * se_r,
            "kontrola_median": float(np.median(rk)),
            "kontrola_vyher_podil": float(np.mean(vk["dilky"] >= 500)),
            "turnaj_n": len(rt),
            "turnaj_prumer": float(rt.mean()),
            "turnaj_std": float(rt.std(ddof=1)),
            "turnaj_se": float(rt.std(ddof=1) / np.sqrt(len(rt))),
            "turnaj_median": float(np.median(rt)),
        })

    # Párové srovnání na společných kontrolních hrách včetně 95% párového t-intervalu
    t_975_diff = float(stats.t.ppf(0.975, df=len(seedy_kon) - 1))
    for souper in ["BCTS_literatura", "Dellacherie_literatura"]:
        diff = rady_kon["Nase_reseni"] - rady_kon[souper]
        diff_mean = float(diff.mean())
        se_diff = float(diff.std(ddof=1) / np.sqrt(len(diff)))
        t_stat, p_val = stats.ttest_rel(rady_kon["Nase_reseni"], rady_kon[souper])
        for r in radky_lit:
            if r["model"] == souper:
                r["parovy_rozdil_prumer"] = diff_mean
                r["parovy_rozdil_se"] = se_diff
                r["parovy_ci95_low"] = diff_mean - t_975_diff * se_diff
                r["parovy_ci95_high"] = diff_mean + t_975_diff * se_diff
                r["parovy_t_p"] = float(p_val)

    df_lit = pd.DataFrame(radky_lit)
    df_lit.to_csv(VYSTUPY / "srovnani_literatura.csv", index=False)

    # Analýza slibu pořadateli turnaje
    rk = rady_kon["Nase_reseni"]
    rt = rady_tur["Nase_reseni"]
    mean_k = float(rk.mean())
    std_k = float(rk.std(ddof=1))
    se_k = std_k / np.sqrt(len(rk))
    t_95 = float(stats.t.ppf(0.95, df=len(rk) - 1))
    t_975 = float(stats.t.ppf(0.975, df=len(rk) - 1))

    slib_kon_95 = mean_k - t_95 * se_k
    # Predikční dolní mez pro budoucí konečný turnaj 100 her (zahrnuje i náhodnost turnaje)
    slib_pred_100 = mean_k - 1.645 * std_k * np.sqrt(1.0 / len(rk) + 1.0 / 100.0)

    raw_best = -float(vybrany_beh["ucel_raw"])
    zvol_est = -float(vybrany_beh["ucel"])
    real_tur = float(rt.mean())

    slib_radky = [
        {"zdroj_odhadu": "Raw_nejlepsi_optimalizator (-f.nejlepsi_y)", "hodnota_rad": raw_best, "rozdil_oproti_turnaji": raw_best - real_tur, "dostal_by_srazku": raw_best > real_tur},
        {"zdroj_odhadu": "Interni_holdout_v_rozpoctu (-f.zvol)", "hodnota_rad": zvol_est, "rozdil_oproti_turnaji": zvol_est - real_tur, "dostal_by_srazku": zvol_est > real_tur},
        {"zdroj_odhadu": "Kontrola_bodovy_odhad", "hodnota_rad": mean_k, "rozdil_oproti_turnaji": mean_k - real_tur, "dostal_by_srazku": mean_k > real_tur},
        {"zdroj_odhadu": "Slib_95pct_dolni_mez_prumeru", "hodnota_rad": slib_kon_95, "rozdil_oproti_turnaji": slib_kon_95 - real_tur, "dostal_by_srazku": slib_kon_95 > real_tur},
        {"zdroj_odhadu": "Slib_predikcni_95pct_pro_100_her", "hodnota_rad": slib_pred_100, "rozdil_oproti_turnaji": slib_pred_100 - real_tur, "dostal_by_srazku": slib_pred_100 > real_tur},
        {"zdroj_odhadu": "Skutecny_turnaj_prumer", "hodnota_rad": real_tur, "rozdil_oproti_turnaji": 0.0, "dostal_by_srazku": False},
    ]
    df_slib = pd.DataFrame(slib_radky)
    df_slib.to_csv(VYSTUPY / "turnaj_slib.csv", index=False)

    meta_turnaj = {
        "kontrola_ci95_low": mean_k - t_975 * se_k,
        "kontrola_ci95_high": mean_k + t_975 * se_k,
        "slib_95": slib_kon_95,
        "slib_pred_100": slib_pred_100,
        "turnaj_prumer": real_tur,
        "rady_kon": rady_kon,
        "rady_tur": rady_tur,
    }
    return df_lit, df_slib, meta_turnaj


def vlastni_experiment(vybrany_beh, sim, seedy, n_kontrola):
    """Vlastní experiment: (A) vliv sdílených seedů (CRN) v generaci, (B) ablace rysů a přenos na jinou desku."""
    radky = []

    # (A) CRN vs. nezávislé seedy
    for metoda_nazev, fn_crn, fn_indep in [
        ("cem", lambda f, r, s: optimalizuj_cem(f, r, s, sdilene=True), lambda f, r, s: optimalizuj_cem(f, r, s, sdilene=False)),
        ("cma_es", lambda f, r, s: optimalizuj_cma(f, r, s, sdilene=True), lambda f, r, s: optimalizuj_cma(f, r, s, sdilene=False)),
    ]:
        for rezim, fn in [("CRN_sdilene", fn_crn), ("Nezavisle_seedy", fn_indep)]:
            behy = [_spust_beh(f"{metoda_nazev}_{rezim}", fn, sim, s, ROZPOCET, n_kontrola) for s in seedy]
            for b in behy:
                radky.append({
                    "cast": "A_CRN_vs_nezavisle",
                    "skupina": metoda_nazev,
                    "varianta": rezim,
                    "seed": b["seed"],
                    "hodnota_rady": b["kontrola"]["rady_prumer"],
                    "ucel_raw": -b["ucel_raw"],
                })

    # (B) Ablace jednotlivých rysů na vybraném vektoru vah
    w_base = normalizuj_vahy(vybrany_beh["x"])
    seedy_kon = kontrolni_seedy(N_KONTROLA if n_kontrola >= 300 else n_kontrola)
    rady_base = float(sim.hraj(w_base, seedy_kon)["rady"].mean())
    radky.append({
        "cast": "B_ablace_rysu",
        "skupina": "vsech_8_rysu",
        "varianta": "plny_model",
        "seed": -1,
        "hodnota_rady": rady_base,
        "ucel_raw": 0.0,
    })
    for idx, nazev in enumerate(NAZVY_RYSU):
        w_abl = w_base.copy()
        w_abl[idx] = 0.0
        w_abl = normalizuj_vahy(w_abl)
        rady_abl = float(sim.hraj(w_abl, seedy_kon)["rady"].mean())
        radky.append({
            "cast": "B_ablace_rysu",
            "skupina": nazev,
            "varianta": f"bez_{idx}_{nazev}",
            "seed": idx,
            "hodnota_rady": rady_abl,
            "ucel_raw": rady_abl - rady_base,
        })

    # (C) Přenositelnost vah na užší (5x12) a širší/vyšší (8x16) desku
    desky = [("5x12_uzsi", 5, 12), ("6x12_zakladni", 6, 12), ("8x16_vetsi", 8, 16)]
    modely = {
        "Nase_reseni": w_base,
        "BCTS_literatura": normalizuj_vahy(BCTS_VAHY),
        "Dellacherie_literatura": normalizuj_vahy(DELLACHERIE_VAHY),
    }
    for d_nazev, sirka, vyska in desky:
        for m_nazev, w in modely.items():
            rady_d = float(sim.hraj(w, seedy_kon, sirka=sirka, vyska=vyska)["rady"].mean())
            radky.append({
                "cast": "C_prenos_desky",
                "skupina": d_nazev,
                "varianta": m_nazev,
                "seed": -1,
                "hodnota_rady": rady_d,
                "ucel_raw": 0.0,
            })

    df = pd.DataFrame(radky)
    df.to_csv(VYSTUPY / "experiment_crn_ablace.csv", index=False)
    return df


# ---------------------------------------------------------------- grafy

def vykresli_grafy(behy, df_vliv_k, df_lit, meta_turnaj, df_exp):
    plt.rcParams.update({"figure.dpi": 150, "axes.grid": True, "grid.alpha": 0.25})
    metody_poradi = list(METODY.keys())
    popisky = {"cem": "CEM", "cma_es": "CMA-ES", "optuna_tpe": "Optuna TPE", "random_search": "Random Search"}
    barvy = {"cem": "#1f77b4", "cma_es": "#2ca02c", "optuna_tpe": "#ff7f0e", "random_search": "#7f7f7f"}

    bcts_kon = float(df_lit.loc[df_lit["model"] == "BCTS_literatura", "kontrola_prumer"].iloc[0])
    dell_kon = float(df_lit.loc[df_lit["model"] == "Dellacherie_literatura", "kontrola_prumer"].iloc[0])

    # Obrázek 1: Srovnání metod (Raw vs. Interní holdout vs. Kontrola)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6), sharey=True)
    metriky = [
        ("ucel_raw_rady", "a) Raw nejlepší v ladění\n(-f.nejlepsi_y)"),
        ("ucel_zvol_rady", "b) Interní holdout v rozpočtu\n(-f.zvol)"),
        ("kontrola_rady", f"c) Nezávislá kontrola\n({meta_turnaj['rady_kon']['Nase_reseni'].size} neviděných her)"),
    ]
    for ax, (sloupec, tit) in zip(axes, metriky):
        data = []
        for m in metody_poradi:
            mb = [b for b in behy if b["metoda"] == m]
            if sloupec == "ucel_raw_rady":
                data.append([-b["ucel_raw"] for b in mb])
            elif sloupec == "ucel_zvol_rady":
                data.append([-b["ucel"] for b in mb])
            else:
                data.append([b["kontrola"]["rady_prumer"] for b in mb])
        bp = ax.boxplot(data, tick_labels=[popisky[m] for m in metody_poradi], patch_artist=True, widths=0.55)
        for patch, m in zip(bp["boxes"], metody_poradi):
            patch.set_facecolor(barvy[m])
            patch.set_alpha(0.65)
        for patch in bp["medians"]:
            patch.set_color("black")
            patch.set_linewidth(1.8)
        for idx, vals in enumerate(data, start=1):
            ax.scatter(np.full(len(vals), idx), vals, color="black", s=16, alpha=0.65, zorder=3)
        ax.axhline(bcts_kon, color="#d62728", linestyle="--", linewidth=1.2, label=f"BCTS ({bcts_kon:.1f})")
        ax.axhline(dell_kon, color="#9467bd", linestyle=":", linewidth=1.4, label=f"Dellacherie ({dell_kon:.1f})")
        ax.set_title(tit, fontsize=10.5)
        ax.tick_params(axis="x", rotation=18)
    axes[0].set_ylabel("Průměr smazaných řad na hru")
    axes[2].legend(loc="lower right", fontsize=8.5)
    fig.suptitle("S05: Srovnání metod při rozpočtu 1000 her – nadhodnocení při ladění vs. kontrola", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(VYSTUPY / "obr1_srovnani_metod.png", dpi=200)
    plt.close(fig)

    # Obrázek 2: Konvergence během rozpočtu
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    osa_x = np.linspace(20, ROZPOCET, 50)
    for m in metody_poradi:
        mb = [b for b in behy if b["metoda"] == m]
        mat = []
        for b in mb:
            body = b["prubeh"].get(None, [])
            if not body:
                continue
            xs = np.array([p[0] for p in body], dtype=float)
            ys = -np.array([p[1] for p in body], dtype=float)
            interp_y = np.interp(osa_x, xs, ys, left=ys[0], right=ys[-1])
            mat.append(interp_y)
        if mat:
            mat = np.array(mat)
            med = np.median(mat, axis=0)
            q1 = np.percentile(mat, 25, axis=0)
            q3 = np.percentile(mat, 75, axis=0)
            ax.plot(osa_x, med, label=popisky[m], color=barvy[m], linewidth=2.0)
            ax.fill_between(osa_x, q1, q3, color=barvy[m], alpha=0.18)
    ax.axhline(bcts_kon, color="#d62728", linestyle="--", linewidth=1.2, label=f"BCTS kontrola ({bcts_kon:.1f})")
    ax.axhline(dell_kon, color="#9467bd", linestyle=":", linewidth=1.4, label=f"Dellacherie kontrola ({dell_kon:.1f})")
    ax.set_xlabel("Spotřebovaný rozpočet (odehrané hry)")
    ax.set_ylabel("Nejlepší dosud naměřené skóre v běhu (řady)")
    ax.set_title("Průběh hledání (medián a IQR přes seedy) při rozpočtu 1000 her")
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(VYSTUPY / "obr2_konvergence.png", dpi=200)
    plt.close(fig)

    # Obrázek 3: Vliv K (počet her na jedno vyhodnocení)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5), sharey=True)
    for m in ["cem", "cma_es", "random_search"]:
        sub = df_vliv_k[df_vliv_k["metoda"] == m].sort_values("k_her")
        ks = sub["k_her"].to_numpy()
        ax1.plot(ks, sub["raw_median"], marker="o", color=barvy[m], label=popisky[m], linewidth=2)
        ax2.plot(ks, sub["kontrola_median"], marker="o", color=barvy[m], label=popisky[m], linewidth=2)
        ax2.fill_between(ks, sub["kontrola_q1"], sub["kontrola_q3"], color=barvy[m], alpha=0.16)
    ax1.set_xscale("log")
    ax2.set_xscale("log")
    ax1.set_xticks([1, 4, 10, 20, 50])
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax2.set_xticks([1, 4, 10, 20, 50])
    ax2.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_title("a) Raw nejlepší v optimalizaci (winner's curse pro malé K)")
    ax2.set_title("b) Skutečný výkon na neviděných kontrolních hrách")
    ax1.set_xlabel("Počet her K na jedno vyhodnocení")
    ax2.set_xlabel("Počet her K na jedno vyhodnocení")
    ax1.set_ylabel("Medián řad na hru")
    ax2.axhline(bcts_kon, color="#d62728", linestyle="--", linewidth=1.1, label="BCTS")
    ax2.axhline(dell_kon, color="#9467bd", linestyle=":", linewidth=1.3, label="Dellacherie")
    ax1.legend(loc="upper right", fontsize=8.5)
    ax2.legend(loc="lower right", fontsize=8.5)
    fig.suptitle("Vliv počtu her K na jedno vyhodnocení při pevném rozpočtu 1000 her", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(VYSTUPY / "obr3_vliv_k.png", dpi=200)
    plt.close(fig)

    # Obrázek 4: Srovnání s literaturou a slib pro pořadatele turnaje
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))
    rk = meta_turnaj["rady_kon"]
    labels_lit = ["Naše řešení", "BCTS", "Dellacherie"]
    data_lit = [rk["Nase_reseni"], rk["BCTS_literatura"], rk["Dellacherie_literatura"]]
    bp = ax1.boxplot(data_lit, tick_labels=labels_lit, patch_artist=True, widths=0.5, showmeans=True,
                     meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": "black"})
    for patch, c in zip(bp["boxes"], ["#1f77b4", "#d62728", "#9467bd"]):
        patch.set_facecolor(c)
        patch.set_alpha(0.6)
    ax1.set_ylabel("Smazané řady v jednotlivých hrách")
    ax1.set_title(f"a) Rozdělení skóre na {len(rk['Nase_reseni'])} kontrolních hrách\n(diamant = průměr)")

    df_slib = pd.read_csv(VYSTUPY / "turnaj_slib.csv")
    kratke = [
        "Raw nej. v ladění",
        "Interní holdout",
        "Kontrola průměr",
        "Slib 95% LCB",
        "Pred. mez (100 her)",
        "Skutečný turnaj",
    ]
    vals_s = df_slib["hodnota_rad"].to_numpy()
    cols_s = ["#d62728" if s else "#2ca02c" for s in df_slib["dostal_by_srazku"]]
    cols_s[-1] = "#1f77b4"
    y_pos = np.arange(len(kratke))
    ax2.barh(y_pos, vals_s, color=cols_s, alpha=0.8)
    ax2.axvline(vals_s[-1], color="#1f77b4", linestyle="--", linewidth=1.4, label=f"Turnaj ({vals_s[-1]:.1f})")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(kratke)
    ax2.invert_yaxis()
    ax2.set_xlabel("Očekávaný / dosažený průměr řad")
    ax2.set_title("b) Slib pořadateli vs. skutečný turnaj\n(červená = přešvihnutí a srážka)")
    for i, v in enumerate(vals_s):
        ax2.text(v + 1.5, i, f"{v:.1f}", va="center", fontsize=8.5)
    ax2.set_xlim(0, max(vals_s) * 1.15)
    fig.tight_layout()
    fig.savefig(VYSTUPY / "obr4_turnaj_a_literatura.png", dpi=200)
    plt.close(fig)

    # Obrázek 5: Vlastní experiment (CRN vs nezávislé, ablace rysů, přenos desky)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.5, 4.6))

    sub_a = df_exp[df_exp["cast"] == "A_CRN_vs_nezavisle"]
    skupiny_a = [
        ("cem", "CRN_sdilene", "CEM\nCRN"),
        ("cem", "Nezavisle_seedy", "CEM\nNezáv."),
        ("cma_es", "CRN_sdilene", "CMA\nCRN"),
        ("cma_es", "Nezavisle_seedy", "CMA\nNezáv."),
    ]
    data_a = [sub_a[(sub_a["skupina"] == g) & (sub_a["varianta"] == v)]["hodnota_rady"].to_numpy() for g, v, _ in skupiny_a]
    bp_a = ax1.boxplot(data_a, tick_labels=[l for _, _, l in skupiny_a], patch_artist=True, widths=0.55)
    for patch, c in zip(bp_a["boxes"], ["#1f77b4", "#aec7e8", "#2ca02c", "#98df8a"]):
        patch.set_facecolor(c)
        patch.set_alpha(0.8)
    ax1.set_title("a) Vliv sdílených seedů (CRN)")
    ax1.set_ylabel("Kontrolní průměr řad")

    sub_b = df_exp[(df_exp["cast"] == "B_ablace_rysu") & (df_exp["seed"] >= 0)].sort_values("seed")
    rozdily_b = sub_b["ucel_raw"].to_numpy()
    jmena_b = [f"{i}: {n}" for i, n in enumerate(NAZVY_RYSU)]
    cols_b = ["#d62728" if r < -5 else "#ff7f0e" if r < 0 else "#2ca02c" for r in rozdily_b]
    ax2.barh(np.arange(len(jmena_b)), rozdily_b, color=cols_b, alpha=0.8)
    ax2.axvline(0.0, color="black", linewidth=1)
    ax2.set_yticks(np.arange(len(jmena_b)))
    ax2.set_yticklabels(jmena_b, fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlabel("Změna řad po vynulování rysu")
    ax2.set_title("b) Ablace jednotlivých rysů")

    sub_c = df_exp[df_exp["cast"] == "C_prenos_desky"]
    desky_por = ["5x12_uzsi", "6x12_zakladni", "8x16_vetsi"]
    desky_lab = ["5×12 (užší)", "6×12 (základní)", "8×16 (větší)"]
    x_c = np.arange(len(desky_por))
    sirka_sl = 0.25
    for idx_m, (m_klic, m_lab, col_c) in enumerate([
        ("Nase_reseni", "Naše (6×12)", "#1f77b4"),
        ("BCTS_literatura", "BCTS", "#d62728"),
        ("Dellacherie_literatura", "Dellacherie", "#9467bd"),
    ]):
        vals_c = [float(sub_c[(sub_c["skupina"] == d) & (sub_c["varianta"] == m_klic)]["hodnota_rady"].iloc[0]) for d in desky_por]
        ax3.bar(x_c + (idx_m - 1) * sirka_sl, vals_c, width=sirka_sl, label=m_lab, color=col_c, alpha=0.8)
    ax3.set_xticks(x_c)
    ax3.set_xticklabels(desky_lab, fontsize=9)
    ax3.set_ylabel("Průměr smazaných řad")
    ax3.set_title("c) Přenos vah na jinou desku")
    ax3.legend(loc="upper left", fontsize=8)

    fig.suptitle("Vlastní experiment: redukce šumu (CRN), důležitost rysů a přenositelnost na jiné desky", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(VYSTUPY / "obr5_experiment_crn_ablace.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- hlavní běh

def main(rychle=False):
    t_start = time.time()
    VYSTUPY.mkdir(exist_ok=True)
    sim = nacti_simulator()

    seedy = list(range(3)) if rychle else SEEDY
    n_kontrola = 100 if rychle else N_KONTROLA
    n_final = 100 if rychle else N_FINAL
    n_turnaj = 100 if rychle else N_TURNAJ

    print(f"Spouštím S05 ({'rychlý režim' if rychle else 'plný režim'}: {len(seedy)} seedů, kontrola {n_kontrola} her, finální test {n_final}+{n_turnaj} her)")

    behy = []
    for jmeno, metoda in METODY.items():
        for seed in seedy:
            b = _spust_beh(jmeno, metoda, sim, seed, ROZPOCET, n_kontrola)
            behy.append(b)
            print(
                f"{jmeno:>15} seed {seed}: raw {-b['ucel_raw']:6.2f}, zvol {-b['ucel']:6.2f}, "
                f"kontrola {b['kontrola']['rady_prumer']:6.2f} (SE {b['kontrola']['rady_se']:.2f}), "
                f"spotřeba {b['spotrebovano']}/{ROZPOCET}"
            )

    # Uložení detailů všech běhů a souhrnu přes seedy
    with open(VYSTUPY / "behy_detail.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["metoda", "seed", "spotrebovano", "ucel_raw_rady", "ucel_zvol_rady",
                    "kontrola_rady", "kontrola_se", "vyher_podil", "poruseni"])
        for b in behy:
            w.writerow([
                b["metoda"], b["seed"], b["spotrebovano"],
                -b["ucel_raw"], -b["ucel"], b["kontrola"]["rady_prumer"],
                b["kontrola"]["rady_se"], b["kontrola"]["vyher_podil"], b["poruseni"],
            ])

    with open(VYSTUPY / "souhrn.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["metoda", "behu", "pripustnych", "kontrola_median", "kontrola_q1",
                    "kontrola_q3", "ucel_median", "ucel_raw_median", "kontrola_prumer"])
        for jmeno in METODY:
            mb = [b for b in behy if b["metoda"] == jmeno]
            med, q1, q3 = kvartily([b["hodnota"] for b in mb])
            med_raw = float(np.median([-b["ucel_raw"] for b in mb]))
            med_zvol = float(np.median([-b["ucel"] for b in mb]))
            mean_k = float(np.mean([b["kontrola"]["rady_prumer"] for b in mb]))
            ok = sum(b["poruseni"] <= TOL for b in mb)
            w.writerow([jmeno, len(mb), ok, -med, -q3, -q1, med_zvol, med_raw, mean_k])
            print(
                f"{jmeno:>15}: kontrola medián {-med:6.2f} (Q1 {-q3:6.2f}, Q3 {-q1:6.2f}), "
                f"raw medián {med_raw:6.2f}, holdout medián {med_zvol:6.2f}, přípustných {ok}/{len(mb)}"
            )

    vybrany = vyber(behy)
    if vybrany["x"] is None:
        sys.exit("žádný běh hlavní metody nemá řešení, není co uložit")

    # Nezávislá kontrola literatury a slib pořadateli (1000 + 1000 her)
    df_lit, df_slib, meta_turnaj = analyza_literatury_a_turnaje(vybrany, sim, n_final, n_turnaj)

    # Uložení vybraného řešení (formát kompatibilní s testy)
    uloz(
        vybrany["x"],
        RESENI,
        sim,
        metoda=vybrany["metoda"],
        seed=vybrany["seed"],
        rozpocet=ROZPOCET,
        kontrola=vybrany["kontrola"],
        slib_turnaj_95=meta_turnaj["slib_95"],
        slib_predikce_100=meta_turnaj["slib_pred_100"],
    )
    print(f"\nUloženo vybrané řešení: {vybrany['metoda']}, seed {vybrany['seed']} -> {RESENI}")
    print("Váhy (normalizované):", np.round(normalizuj_vahy(vybrany["x"]), 4).tolist())

    # Další experimenty (vliv K + vlastní experiment)
    n_kontrola_exp = min(n_kontrola, 300)
    print(f"\nSpouštím analýzu vlivu K (kontrola {n_kontrola_exp} her)...")
    df_vliv_k = analyza_vlivu_k(sim, seedy, n_kontrola_exp)
    print(f"Spouštím vlastní experiment (CRN kontrola {n_kontrola_exp} her, ablace rysů a přenos {n_kontrola} her)...")
    df_exp = vlastni_experiment(vybrany, sim, seedy, n_kontrola_exp)

    vykresli_grafy(behy, df_vliv_k, df_lit, meta_turnaj, df_exp)
    print(f"\nHotovo za {time.time() - t_start:.1f} s. Všechny výstupy uloženy v {VYSTUPY}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Řešení simulační úlohy S05 (Tetris)")
    parser.add_argument("--rychle", action="store_true", help="Zkrácený běh pro rychlé ověření")
    args = parser.parse_args()
    main(rychle=args.rychle)
