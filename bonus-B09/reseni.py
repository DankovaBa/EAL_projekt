"""Hlavní spouštěcí skript bonusu B09 – Evoluce autíček.

Spuštění jedním příkazem z kořene repozitáře i ze složky bonus-B09/:
    uv run python bonus-B09/reseni.py
Pro rychlou kontrolu:
    uv run python bonus-B09/reseni.py --quick
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

SLOZKA = Path(__file__).resolve().parent
if str(SLOZKA) not in sys.path:
    sys.path.insert(0, str(SLOZKA))

import numpy as np  # noqa: E402

from auticka import nahodny_genom, simuluj  # noqa: E402
from optimalizace import (  # noqa: E402
    cmaes_evoluce,
    ga_evoluce,
    memeticky_ga_evoluce,
    nahodne_hledani,
    zhodnot_na_tratich,
)
from vizualizace import (  # noqa: E402
    uloz_animaci_evoluce,
    uloz_graf_konvergence,
    uloz_graf_srovnani_aut,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="B09 – Evoluce autíček")
    p.add_argument("--quick", action="store_true", help="Rychlý kontrolní běh s malým rozpočtem")
    p.add_argument(
        "--workers",
        type=int,
        default=min(os.cpu_count() or 4, 8),
        help="Počet paralelních procesů pro simulace",
    )
    return p.parse_args()


def popis_genomu(g: np.ndarray) -> dict:
    return {
        "paprsky_m": [round(float(x), 4) for x in g[:8]],
        "uhly_kol_rad": [round(float(x), 4) for x in g[8:11]],
        "polomery_kol_m": [round(float(x), 4) for x in g[11:14]],
    }


def main() -> None:
    args = parse_args()
    t_start = time.perf_counter()

    if args.quick:
        rozpocet = 160
        pop_ga = 20
        pop_cma = 16
        rozpocet_mem = 320
        pop_mem = 20
        gen_seedy = (0, 101)
        pop_gen = 12
        nevidene_seedy = list(range(1, 6))
    else:
        rozpocet = 1600
        pop_ga = 40
        pop_cma = 20
        rozpocet_mem = 1600
        pop_mem = 48
        gen_seedy = (0, 101, 102)
        pop_gen = 24
        nevidene_seedy = list(range(1, 11))

    vystupy_dir = SLOZKA / "vystupy"
    vystupy_dir.mkdir(parents=True, exist_ok=True)

    # 1) Počáteční stav (stejných 6 náhodných aut jako v ukaz_start.py)
    rng_init = np.random.default_rng(0)
    start_genomy = [nahodny_genom(rng_init) for _ in range(6)]
    start_d = [float(simuluj(g, seed=0)) for g in start_genomy]
    idx_best_start = int(np.argmax(start_d))
    nej_start_genom = start_genomy[idx_best_start]
    nej_start_d = start_d[idx_best_start]

    print(f"=== B09 – Evoluce autíček ({'QUICK' if args.quick else 'PLNÝ BĚH'}, workers={args.workers}) ===")
    print(f"Počáteční stav (ukaz_start.py): {[round(x, 1) for x in start_d]} m | max = {nej_start_d:.1f} m")

    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=max(1, args.workers)) as pool:
        # 2) Hlavní srovnání 4 metod na trati seed=0 při shodném rozpočtu
        ga_str = ga_evoluce(
            rozpocet=rozpocet, pop_size=pop_ga, rezim="strukturalni", seeds=0, rng_seed=42, pool=pool
        )
        cma_res = cmaes_evoluce(
            rozpocet=rozpocet, pop_size=pop_cma, seeds=0, rng_seed=42, pool=pool
        )
        ga_naiv = ga_evoluce(
            rozpocet=rozpocet, pop_size=pop_ga, rezim="naivni", seeds=0, rng_seed=42, pool=pool
        )
        rs_res = nahodne_hledani(
            rozpocet=rozpocet, pop_size=pop_ga, seeds=0, rng_seed=42, pool=pool
        )

        # 3) Další 2 nezávislé běhy strukturního GA pro posouzení konvergence tvaru
        ga_beh2 = ga_evoluce(
            rozpocet=rozpocet, pop_size=pop_ga, rezim="strukturalni", seeds=0, rng_seed=43, pool=pool
        )
        ga_beh3 = ga_evoluce(
            rozpocet=rozpocet, pop_size=pop_ga, rezim="strukturalni", seeds=0, rng_seed=44, pool=pool
        )

        # 4) Generalista trénovaný současně na více tratích
        generalista = ga_evoluce(
            rozpocet=rozpocet,
            pop_size=pop_gen,
            rezim="strukturalni",
            seeds=gen_seedy,
            rng_seed=100,
            pool=pool,
        )

        # 4b) Paretův memetický GA (vzdálenost + rychlost) pro překonání bariéry 200 m
        ga_mem = memeticky_ga_evoluce(
            rozpocet=rozpocet_mem,
            pop_size=pop_mem,
            seeds=0,
            rng_seed=44,
            pool=pool,
        )

        # 5) Vyhodnocení na hlavní trati i neviděných tratích seed=1..10
        hlavni_behy = [ga_str, ga_beh2, ga_beh3]
        nej_ga_beh = max(hlavni_behy, key=lambda r: r["nejlepsi_d"])

        kandidati_eval = [
            ("Start max (ukaz_start)", nej_start_genom),
            ("Náhodné hledání", rs_res["nejlepsi_genom"]),
            ("GA (naivní ablace)", ga_naiv["nejlepsi_genom"]),
            ("CMA-ES (seed=0)", cma_res["nejlepsi_genom"]),
            ("GA strukturní (seed=0)", nej_ga_beh["nejlepsi_genom"]),
            ("GA generalista (multi-seed)", generalista["nejlepsi_genom"]),
            ("GA memetický (>200 m)", ga_mem["nejlepsi_genom"]),
        ]

        srovnani_gen = []
        for nazev, g in kandidati_eval:
            d0 = float(simuluj(g, seed=0))
            d_nev = zhodnot_na_tratich(g, nevidene_seedy, pool=pool)
            srovnani_gen.append(
                {
                    "nazev": nazev,
                    "seed0": d0,
                    "nevidene": [float(v) for v in d_nev],
                    "prumer_nevidene": float(np.mean(d_nev)),
                    "median_nevidene": float(np.median(d_nev)),
                    "min_nevidene": float(np.min(d_nev)),
                    "max_nevidene": float(np.max(d_nev)),
                }
            )

        beh_nevidene = {
            f"beh_{i+1}": [float(v) for v in zhodnot_na_tratich(b["nejlepsi_genom"], nevidene_seedy, pool=pool)]
            for i, b in enumerate(hlavni_behy)
        }

    # Vítěz na hlavní trati (seed=0) pro animaci
    kandidati_vitez = [ga_str, ga_beh2, ga_beh3, cma_res, ga_mem]
    vitez_animace = max(kandidati_vitez, key=lambda r: r["nejlepsi_d"])

    # 6) Statické grafy a GIF animace
    metody_srovnani = [ga_mem, ga_str, cma_res, ga_naiv, rs_res]
    uloz_graf_konvergence(
        metody_srovnani,
        vitez=vitez_animace,
        nejlepsi_start_d=nej_start_d,
        vystup_png=vystupy_dir / "konvergence.png",
    )

    modely_pro_tvar = [
        {"popis": f"Start max\nseed=0: {nej_start_d:.1f} m", "genom": nej_start_genom},
        {
            "popis": f"GA memetický\nseed=0: {ga_mem['nejlepsi_d']:.1f} m",
            "genom": ga_mem["nejlepsi_genom"],
        },
        {
            "popis": f"GA běh 1\nseed=0: {ga_str['nejlepsi_d']:.1f} m",
            "genom": ga_str["nejlepsi_genom"],
        },
        {
            "popis": f"CMA-ES\nseed=0: {cma_res['nejlepsi_d']:.1f} m",
            "genom": cma_res["nejlepsi_genom"],
        },
        {
            "popis": f"GA generalista\nseed=0: {srovnani_gen[5]['seed0']:.1f} m",
            "genom": generalista["nejlepsi_genom"],
        },
    ]
    uloz_graf_srovnani_aut(
        modely_pro_tvar,
        srovnani_generalizace=[
            srovnani_gen[0],
            srovnani_gen[3],
            srovnani_gen[4],
            srovnani_gen[5],
            srovnani_gen[6],
        ],
        vystup_png=vystupy_dir / "srovnani_aut.png",
    )

    gif_info = uloz_animaci_evoluce(
        vitez_animace,
        nejlepsi_start_d=nej_start_d,
        vystup_gif=SLOZKA / "evoluce.gif",
        seed=0,
        rychly_rezim=args.quick,
    )

    # 7) Uložení JSON shrnutí a výpis tabulky
    celkovy_cas = time.perf_counter() - t_start
    souhrn = {
        "rezim": "quick" if args.quick else "plny",
        "rozpocet_na_beh": rozpocet,
        "cas_s": round(celkovy_cas, 2),
        "start_ukaz_start": {
            "vzdalenosti_m": [round(x, 2) for x in start_d],
            "max_m": round(nej_start_d, 2),
            "median_m": round(float(np.median(start_d)), 2),
            "nejlepsi_genom": popis_genomu(nej_start_genom),
        },
        "metody_seed0": [
            {
                "metoda": m["metoda"],
                "nejlepsi_d_m": round(m["nejlepsi_d"], 2),
                "pouzity_rozpocet": m["rozpocet_pouzity"],
                "genom": popis_genomu(m["nejlepsi_genom"]),
            }
            for m in metody_srovnani
        ],
        "nezavisle_behy_ga": [
            {
                "beh": i + 1,
                "seed_rng": 42 + i,
                "seed0_m": round(b["nejlepsi_d"], 2),
                "prumer_nevidene_m": round(float(np.mean(beh_nevidene[f"beh_{i+1}"])), 2),
                "genom": popis_genomu(b["nejlepsi_genom"]),
            }
            for i, b in enumerate(hlavni_behy)
        ],
        "generalizace": srovnani_gen,
        "vitez_animace": vitez_animace["metoda"],
        "gif": {
            "cesta": "evoluce.gif",
            "pocet_snimku": gif_info["pocet_snimku"],
            "vybrane_generace": gif_info["vybrane_generace"],
            "velikost_mb": round(gif_info["velikost_mb"], 2),
        },
    }
    with open(vystupy_dir / "vysledky.json", "w", encoding="utf-8") as f:
        json.dump(souhrn, f, ensure_ascii=False, indent=2)

    print("\n--- Srovnání metod (seed=0 + neviděné tratě) ---")
    print(f"{'Metoda':30s} | {'seed=0':>8s} | {'neviděné průměr':>15s} | {'neviděné medián':>15s}")
    print("-" * 78)
    for r in srovnani_gen:
        print(
            f"{r['nazev']:30s} | {r['seed0']:6.1f} m | {r['prumer_nevidene']:13.1f} m | {r['median_nevidene']:13.1f} m"
        )
    print(
        f"\nHotovo za {celkovy_cas:.1f} s. GIF: {SLOZKA / 'evoluce.gif'} "
        f"({gif_info['pocet_snimku']} snímků, {gif_info['velikost_mb']:.2f} MB)"
    )


if __name__ == "__main__":
    main()
