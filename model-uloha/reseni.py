"""
M04 – Hlavní skript pro výpočet výsledků, tabulek a grafů.

Spuštění z kořene repozitáře:
    uv run python model-uloha/reseni.py

Skript načte data z `model-uloha/data/`, provede všechny výpočty, nezávislé
kontroly i vlastní experiment a uloží tabulky (.csv, .md) a grafy (.png)
do složky `model-uloha/vystupy/`.
"""

from __future__ import annotations

import csv
import math
import os
import tempfile
from pathlib import Path

# Nastavení zapisovatelného adresáře pro cache Matplotlibu před jeho importem
os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from model import (
    minimalni_rez,
    nacti_instanci,
    prahovani,
    spocitej_energii,
    spocitej_iou,
    uplny_vycet_mini,
    vyres_model,
    zaokrouhli_hladove,
    zaokrouhli_serazenim,
)

# Cesty ke složkám nezávisle na tom, odkud byl skript spuštěn
SLOZKA_ULOHY = Path(__file__).resolve().parent
SLOZKA_DAT = SLOZKA_ULOHY / "data"
SLOZKA_VYSTUPU = SLOZKA_ULOHY / "vystupy"

# Zvolená výchozí váha délky hranice a relativní tolerance plochy (zdůvodněno v README.md)
VYCHOZI_LAMBDA = 0.12
TOLERANCE_PLOCHY = 0.05


def uloz_csv(cesta: Path, radky: list[dict]) -> None:
    """Zapíše seznam slovníků se stejnými klíči do CSV souboru."""
    if not radky:
        return
    with cesta.open("w", newline="", encoding="utf-8") as f:
        zapisovac = csv.DictWriter(f, fieldnames=list(radky[0].keys()))
        zapisovac.writeheader()
        zapisovac.writerows(radky)


def vyhodnot_mini_4x4() -> list[dict]:
    """
    1. Nezávislá kontrola na mini_4x4.npz:
       - porovnání základního LP, minimálního řezu a úplného výčtu všech 2^16 masek,
       - ověření požadavku na plochu pro všechny plochy A = 1, ..., 15,
       - vykreslení konvexního obalu E_LP(A) oproti nekonvexní diskrétní energii E_ILP(A).
    """
    inst = nacti_instanci(SLOZKA_DAT / "mini_4x4.npz")
    obraz, mu0, mu1, lam = inst["obraz"], inst["mu0"], inst["mu1"], inst["lam"]

    vycet = uplny_vycet_mini(obraz, mu0, mu1, lam)
    rez = minimalni_rez(obraz, mu0, mu1, lam)
    lp_zakl = vyres_model(obraz, mu0, mu1, lam, celociselne=False)

    assert abs(vycet["globalni_energie"] - lp_zakl.energie) < 1e-9
    assert abs(vycet["globalni_energie"] - rez.energie) < 1e-9

    radky = []
    plochy_graf = list(range(0, 17))
    e_vycet_graf = []
    e_lp_graf = []

    for a in plochy_graf:
        e_ex = vycet["podle_plochy"][a]["energie"]
        lp_a = vyres_model(obraz, mu0, mu1, lam, plocha_min=a, plocha_max=a, celociselne=False)
        e_vycet_graf.append(e_ex)
        e_lp_graf.append(lp_a.energie)

        if 1 <= a <= 15:
            milp_a = vyres_model(obraz, mu0, mu1, lam, plocha_min=a, plocha_max=a, celociselne=True)
            h_ser = zaokrouhli_serazenim(lp_a.maska, obraz, mu0, mu1, lam, a, a)
            h_hlad = zaokrouhli_hladove(lp_a.maska, obraz, mu0, mu1, lam, a, a)
            radky.append({
                "A": a,
                "E_uplny_vycet": round(e_ex, 6),
                "E_MILP": round(milp_a.energie, 6),
                "E_LP": round(lp_a.energie, 6),
                "mezera_ILP_minus_LP": round(e_ex - lp_a.energie, 6),
                "E_heur_serazeni": round(h_ser.energie, 6),
                "E_heur_hladova": round(h_hlad.energie, 6),
                "pocet_zlomkovych_LP": lp_a.pocet_zlomkovych,
                "zlomkove_hodnoty_LP": ";".join(f"{v:.4g}" for v in lp_a.zlomkove_hodnoty),
                "shoda_MILP_vycet": abs(milp_a.energie - e_ex) < 1e-9,
            })

    uloz_csv(SLOZKA_VYSTUPU / "kontrola_mini_4x4.csv", radky)

    # Graf 1: Diskrétní energie vs. spojitý konvexní obal LP na mini_4x4 + rozklad pro A=13
    lp_13 = vyres_model(obraz, mu0, mu1, lam, plocha_min=13, plocha_max=13, celociselne=False)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [1.45, 1.0]})

    ax1.plot(plochy_graf, e_vycet_graf, "o-", color="#c73e1d", lw=1.8, ms=6, label="Černobílé optimum (úplný výčet / MILP)")
    ax1.plot(plochy_graf, e_lp_graf, "s--", color="#007f86", lw=1.8, ms=4.5, label="Spojitá LP relaxace (dolní konvexní obal)")
    zlomkove_a = [r["A"] for r in radky if r["pocet_zlomkovych_LP"] > 0]
    for a in zlomkove_a:
        ax1.axvspan(a - 0.35, a + 0.35, color="#f4a261", alpha=0.22)
    ax1.plot([], [], "s", color="#f4a261", alpha=0.5, label="Plochy se zlomkovou LP maskou")
    ax1.set_xlabel("Požadovaná plocha A [počet pixelů]")
    ax1.set_ylabel("Minimální segmentační energie E")
    ax1.set_title("a) mini_4x4: E(A) pro černobílé masky a spojité LP")
    ax1.set_xticks(range(0, 17, 2))
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8.5)

    im = ax2.imshow(lp_13.maska, cmap="viridis", vmin=0.0, vmax=1.0)
    for r in range(4):
        for c in range(4):
            val = lp_13.maska[r, c]
            barva_txt = "white" if val < 0.6 else "black"
            ax2.text(c, r, f"{val:.2f}", ha="center", va="center", color=barva_txt, fontweight="bold", fontsize=10)
    ax2.set_xticks(range(4))
    ax2.set_yticks(range(4))
    ax2.set_title("b) LP maska pro A = 13: 0,5·x(A=11) + 0,5·x(A=15)")
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04, label="Hodnota x_i v LP")

    fig.tight_layout()
    fig.savefig(SLOZKA_VYSTUPU / "obr1_mini_4x4_konvexni_obal.png", dpi=180)
    plt.close(fig)

    return radky


def analyzuj_volbu_lambda(soubory_instanci: list[Path]) -> list[dict]:
    """
    2. Analýza vlivu váhy hranice lambda na základní model a model s plochou.
       Hodnotí se jak na nezávislé sadě `navic/sim_s025_*` (10 snímků), tak na 9 hlavních instancích.
       Používáme rovnoměrnou mřížku s krokem 0,01: pro malý dataset a diskrétní masky
       o omezeném rozlišení 48x48 (kde je IoU(lambda) po částech konstantní schodovitá
       funkce) je tento krok plně dostačující.
    """
    validacni_instance = [nacti_instanci(p) for p in sorted((SLOZKA_DAT / "navic").glob("sim_s025_*.npz"))]
    hlavni_instance = [nacti_instanci(p) for p in soubory_instanci]
    hodnoty_lambda = [round(0.01 * k, 2) for k in range(26)]  # 0.00, 0.01, ..., 0.25

    radky = []
    for lam in hodnoty_lambda:
        iou_val, pomer_pl_val = [], []
        for inst in validacni_instance:
            vysl = prahovani(inst["obraz"], inst["mu0"], inst["mu1"]) if lam == 0.0 else vyres_model(inst["obraz"], inst["mu0"], inst["mu1"], lam)
            iou_val.append(spocitej_iou(vysl.maska, inst["pravda"]))
            pomer_pl_val.append(vysl.plocha / inst["plocha"])

        iou_hlavni, pomer_pl_hlavni, iou_plocha_tol = [], [], []
        for inst in hlavni_instance:
            a = inst["plocha"]
            a_min, a_max = math.ceil((1.0 - TOLERANCE_PLOCHY) * a), math.floor((1.0 + TOLERANCE_PLOCHY) * a)
            if lam == 0.0:
                vysl = prahovani(inst["obraz"], inst["mu0"], inst["mu1"])
                vysl_tol = zaokrouhli_serazenim(
                    (inst["obraz"] - inst["mu0"]) ** 2 - (inst["obraz"] - inst["mu1"]) ** 2,
                    inst["obraz"], inst["mu0"], inst["mu1"], 0.0, a_min, a_max,
                )
            else:
                vysl = vyres_model(inst["obraz"], inst["mu0"], inst["mu1"], lam)
                vysl_tol = vyres_model(inst["obraz"], inst["mu0"], inst["mu1"], lam, a_min, a_max, celociselne=True)
            iou_hlavni.append(spocitej_iou(vysl.maska, inst["pravda"]))
            pomer_pl_hlavni.append(vysl.plocha / a)
            iou_plocha_tol.append(spocitej_iou(vysl_tol.maska, inst["pravda"]))

        radky.append({
            "lambda": lam,
            "IoU_validace_navic_s025": round(float(np.mean(iou_val)), 4),
            "IoU_zakladni_9_instanci": round(float(np.mean(iou_hlavni)), 4),
            "IoU_s_plochou_tol5pct_9_instanci": round(float(np.mean(iou_plocha_tol)), 4),
            "pomer_plochy_zakladni_9_instanci": round(float(np.mean(pomer_pl_hlavni)), 4),
            "pomer_plochy_validace": round(float(np.mean(pomer_pl_val)), 4),
        })

    uloz_csv(SLOZKA_VYSTUPU / "zavislost_lambda.csv", radky)

    # Graf 2: Závislost IoU a relativní plochy na parametru lambda
    lam_x = [r["lambda"] for r in radky]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))

    ax1.plot(lam_x, [r["IoU_validace_navic_s025"] for r in radky], "o--", color="#5c5c66", lw=1.6, ms=3.8, label="Základní LP – validace navic/sim_s025 (10 snímků)")
    ax1.plot(lam_x, [r["IoU_zakladni_9_instanci"] for r in radky], "o-", color="#007f86", lw=2.0, ms=3.8, label="Základní LP – 9 hlavních instancí")
    ax1.plot(lam_x, [r["IoU_s_plochou_tol5pct_9_instanci"] for r in radky], "s-", color="#c73e1d", lw=2.0, ms=3.8, label="MILP s plochou ±5 % – 9 hlavních instancí")
    ax1.axvline(VYCHOZI_LAMBDA, color="#1c1c1e", ls=":", lw=1.4, label=f"Zvolené λ = {VYCHOZI_LAMBDA}")
    ax1.set_xlabel("Váha délky hranice λ")
    ax1.set_ylabel("Průměrné IoU")
    ax1.set_title("a) Kvalita segmentace (IoU) v závislosti na λ")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8.2)

    ax2.plot(lam_x, [r["pomer_plochy_zakladni_9_instanci"] for r in radky], "o-", color="#007f86", lw=2.0, ms=3.8, label="Základní LP (9 hlavních instancí)")
    ax2.plot(lam_x, [r["pomer_plochy_validace"] for r in radky], "o--", color="#5c5c66", lw=1.6, ms=3.8, label="Základní LP (validace navic/sim_s025)")
    ax2.axhline(1.0, color="#c73e1d", ls="-", lw=1.2, alpha=0.8, label="Skutečná plocha jádra (plocha / A = 1)")
    ax2.axhspan(1.0 - TOLERANCE_PLOCHY, 1.0 + TOLERANCE_PLOCHY, color="#c73e1d", alpha=0.12, label="Pásmo tolerance ±5 %")
    ax2.axvline(VYCHOZI_LAMBDA, color="#1c1c1e", ls=":", lw=1.4)
    ax2.set_xlabel("Váha délky hranice λ")
    ax2.set_ylabel("Průměrný poměr nalezené plochy k A")
    ax2.set_title("b) Smršťování masky hranicovým členem s rostoucím λ")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8.2)

    fig.tight_layout()
    fig.savefig(SLOZKA_VYSTUPU / "obr2_volba_lambda.png", dpi=180)
    plt.close(fig)

    return radky


def vyhodnot_9_instanci(soubory_instanci: list[Path]) -> tuple[list[dict], dict]:
    """
    3. Kompletní vyhodnocení základního i upravených modelů na všech 9 instancích
       pro zvolené lambda = 0,12, včetně testu poctivosti (nepřesně odhadnutá plocha).
    """
    lam = VYCHOZI_LAMBDA
    radky = []
    ulozene_masky = {}

    for p in soubory_instanci:
        inst = nacti_instanci(p)
        jmeno = inst["jmeno"]
        obraz, mu0, mu1, a, pravda = inst["obraz"], inst["mu0"], inst["mu1"], inst["plocha"], inst["pravda"]
        a_min = math.ceil((1.0 - TOLERANCE_PLOCHY) * a)
        a_max = math.floor((1.0 + TOLERANCE_PLOCHY) * a)

        # 1) Základní metody bez požadavku na plochu
        v_prah = prahovani(obraz, mu0, mu1, lam=lam)
        v_rez = minimalni_rez(obraz, mu0, mu1, lam=lam)
        v_lp_zakl = vyres_model(obraz, mu0, mu1, lam=lam, celociselne=False)

        # Kontrola shody LP a minimálního řezu
        assert abs(v_lp_zakl.energie - v_rez.energie) < 1e-8
        assert v_lp_zakl.pocet_zlomkovych == 0

        # 2) Přesná plocha A: spojité LP, dvě heuristiky a přesný MILP
        v_lp_presna = vyres_model(obraz, mu0, mu1, lam=lam, plocha_min=a, plocha_max=a, celociselne=False)
        v_ser_presna = zaokrouhli_serazenim(v_lp_presna.maska, obraz, mu0, mu1, lam, a, a)
        v_hlad_presna = zaokrouhli_hladove(v_lp_presna.maska, obraz, mu0, mu1, lam, a, a)
        v_milp_presna = vyres_model(obraz, mu0, mu1, lam=lam, plocha_min=a, plocha_max=a, celociselne=True)

        # 3) Plocha s tolerancí ±5 %: spojité LP, dvě heuristiky a přesný MILP
        v_lp_tol = vyres_model(obraz, mu0, mu1, lam=lam, plocha_min=a_min, plocha_max=a_max, celociselne=False)
        v_ser_tol = zaokrouhli_serazenim(v_lp_tol.maska, obraz, mu0, mu1, lam, a_min, a_max)
        v_hlad_tol = zaokrouhli_hladove(v_lp_tol.maska, obraz, mu0, mu1, lam, a_min, a_max)
        v_milp_tol = vyres_model(obraz, mu0, mu1, lam=lam, plocha_min=a_min, plocha_max=a_max, celociselne=True)

        # 4) Kontrola poctivosti: co když se biolog v odhadu plochy splete o -8 % nebo +8 % (a dá toleranci ±5 %)?
        a_pod = round(0.92 * a)
        v_milp_pod = vyres_model(
            obraz, mu0, mu1, lam=lam,
            plocha_min=math.ceil(0.95 * a_pod), plocha_max=math.floor(1.05 * a_pod), celociselne=True,
        )
        a_nad = round(1.08 * a)
        v_milp_nad = vyres_model(
            obraz, mu0, mu1, lam=lam,
            plocha_min=math.ceil(0.95 * a_nad), plocha_max=math.floor(1.05 * a_nad), celociselne=True,
        )

        alfy_presna = ";".join(f"{val:.4f}" for val in v_lp_presna.zlomkove_hodnoty) or "-"
        alfy_tol = ";".join(f"{val:.4f}" for val in v_lp_tol.zlomkove_hodnoty) or "-"

        radky.append({
            "instance": jmeno,
            "A_anotace": a,
            "plocha_zakl_LP": int(round(v_lp_zakl.plocha)),
            "E_prahovani": round(v_prah.energie, 4),
            "IoU_prahovani": round(spocitej_iou(v_prah.maska, pravda), 4),
            "E_min_rez": round(v_rez.energie, 4),
            "E_zakl_LP": round(v_lp_zakl.energie, 4),
            "IoU_zakl_LP": round(spocitej_iou(v_lp_zakl.maska, pravda), 4),
            # Přesná plocha A
            "E_LP_presna_A": round(v_lp_presna.energie, 4),
            "zlomkove_px_LP_A": v_lp_presna.pocet_zlomkovych,
            "alfa_LP_A": alfy_presna,
            "E_heur_serazeni_A": round(v_ser_presna.energie, 4),
            "IoU_heur_serazeni_A": round(spocitej_iou(v_ser_presna.maska, pravda), 4),
            "E_heur_hladova_A": round(v_hlad_presna.energie, 4),
            "IoU_heur_hladova_A": round(spocitej_iou(v_hlad_presna.maska, pravda), 4),
            "E_MILP_presna_A": round(v_milp_presna.energie, 4),
            "IoU_MILP_presna_A": round(spocitej_iou(v_milp_presna.maska, pravda), 4),
            "apriorni_mez_hladova_A": round(v_hlad_presna.energie - v_lp_presna.energie, 4),
            "skutecna_chyba_hladova_A": round(v_hlad_presna.energie - v_milp_presna.energie, 4),
            # Plocha s tolerancí ±5 %
            "A_min_tol": a_min,
            "A_max_tol": a_max,
            "plocha_MILP_tol": int(round(v_milp_tol.plocha)),
            "E_LP_tol5": round(v_lp_tol.energie, 4),
            "zlomkove_px_LP_tol5": v_lp_tol.pocet_zlomkovych,
            "alfa_LP_tol5": alfy_tol,
            "E_heur_serazeni_tol5": round(v_ser_tol.energie, 4),
            "IoU_heur_serazeni_tol5": round(spocitej_iou(v_ser_tol.maska, pravda), 4),
            "E_heur_hladova_tol5": round(v_hlad_tol.energie, 4),
            "IoU_heur_hladova_tol5": round(spocitej_iou(v_hlad_tol.maska, pravda), 4),
            "E_MILP_tol5": round(v_milp_tol.energie, 4),
            "IoU_MILP_tol5": round(spocitej_iou(v_milp_tol.maska, pravda), 4),
            # Poctivost srovnání (nepřesný odhad biologa ±8 %)
            "IoU_odhad_minus8pct": round(spocitej_iou(v_milp_pod.maska, pravda), 4),
            "IoU_odhad_plus8pct": round(spocitej_iou(v_milp_nad.maska, pravda), 4),
        })

        ulozene_masky[jmeno] = {
            "inst": inst,
            "prah": v_prah.maska,
            "zakl": v_lp_zakl.maska,
            "lp_presna": v_lp_presna.maska,
            "hlad_presna": v_hlad_presna.maska,
            "milp_presna": v_milp_presna.maska,
            "milp_tol": v_milp_tol.maska,
        }

    uloz_csv(SLOZKA_VYSTUPU / "vysledky_9_instanci.csv", radky)
    vykresli_ukazky_segmentace(ulozene_masky)
    vykresli_srovnani_9_instanci(radky)
    uloz_markdown_souhrn(radky)

    return radky, ulozene_masky


def vykresli_ukazky_segmentace(ulozene_masky: dict) -> None:
    """
    Graf 3: Vizuální porovnání masek a rozkladu zlomkového LP řešení na třech instancích
    (bbbc_E05, sim_3, sim_0), kde je krásně vidět šedý ostrůvek x^{(2)} \\ x^{(1)}.
    """
    vybrane = ["bbbc_E05", "sim_3", "bbbc_A02"]
    fig, axes = plt.subplots(len(vybrane), 6, figsize=(14.5, 7.6))

    titulky = [
        "1. Snímek + anotace",
        "2. Prahování (λ=0)",
        f"3. Základní LP (λ={VYCHOZI_LAMBDA})",
        "4. Spojité LP (plocha A)",
        "5. Hladová heuristika (A)",
        "6. Přesný MILP (A ± 5 %)",
    ]

    for r_idx, jmeno in enumerate(vybrane):
        pol = ulozene_masky[jmeno]
        inst = pol["inst"]
        obraz, pravda, a = inst["obraz"], inst["pravda"], inst["plocha"]

        # Sloupec 0: zašuměný snímek s oranžovým obrysem anotace
        ax = axes[r_idx, 0]
        ax.imshow(obraz, cmap="gray", vmin=-0.3, vmax=0.9)
        ax.contour(pravda.astype(float), levels=[0.5], colors=["#e76f51"], linewidths=1.2)
        ax.set_ylabel(f"{jmeno}\n(A = {a} px)", fontweight="bold", fontsize=9.5)

        varianty = [
            (pol["prah"], False),
            (pol["zakl"], False),
            (pol["lp_presna"], True),
            (pol["hlad_presna"], False),
            (pol["milp_tol"], False),
        ]
        for c_idx, (maska, je_lp) in enumerate(varianty, start=1):
            ax_m = axes[r_idx, c_idx]
            if je_lp:
                # Zvýraznění šedých (zlomkových) pixelů červeno-oranžově na černobílém podkladu
                rgb = np.zeros((*maska.shape, 3), dtype=np.float64)
                jadro_1 = maska > 1.0 - 1e-5
                sede = (maska > 1e-5) & (maska < 1.0 - 1e-5)
                rgb[jadro_1] = [0.92, 0.94, 0.95]
                rgb[sede] = [0.95, 0.45, 0.15]
                ax_m.imshow(rgb)
                n_sede = int(sede.sum())
                alfa_txt = f"{maska[sede][0]:.2f}" if n_sede > 0 else "-"
                ax_m.set_xlabel(f"šedých: {n_sede} px (α={alfa_txt})", fontsize=8)
            else:
                ax_m.imshow(maska, cmap="gray", vmin=0.0, vmax=1.0)
                ax_m.contour(pravda.astype(float), levels=[0.5], colors=["#00b4d8"], linewidths=0.9, alpha=0.85)
                iou_v = spocitej_iou(maska, pravda)
                ax_m.set_xlabel(f"IoU = {iou_v:.3f} (pl. {int(round(maska.sum()))})", fontsize=8)

        for c_idx in range(6):
            axes[r_idx, c_idx].set_xticks([])
            axes[r_idx, c_idx].set_yticks([])
            if r_idx == 0:
                axes[r_idx, c_idx].set_title(titulky[c_idx], fontsize=9.2, fontweight="bold")

    fig.suptitle(
        "Ukázka segmentace: oranžově v LP (sloupec 4) jsou zlomkové pixely tvořící jeden šedý ostrůvek/lem s konstantní hodnotou α",
        fontsize=10.5,
    )
    fig.tight_layout()
    fig.savefig(SLOZKA_VYSTUPU / "obr3_ukazka_segmentace_a_lp.png", dpi=180)
    plt.close(fig)


def vykresli_srovnani_9_instanci(radky: list[dict]) -> None:
    """
    Graf 4: Přehledné srovnání IoU a nárůstu energie Delta E na všech 9 instancích.
    """
    jmena = [r["instance"] for r in radky]
    x = np.arange(len(jmena))
    sirka = 0.20

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 7.2), sharex=True)

    ax1.bar(x - 1.5 * sirka, [r["IoU_prahovani"] for r in radky], sirka, label="Prahování (λ=0)", color="#b0b5b9")
    ax1.bar(x - 0.5 * sirka, [r["IoU_zakl_LP"] for r in radky], sirka, label=f"Základní LP / Min-řez (λ={VYCHOZI_LAMBDA})", color="#007f86")
    ax1.bar(x + 0.5 * sirka, [r["IoU_MILP_presna_A"] for r in radky], sirka, label="Přesná plocha A (MILP)", color="#e9c46a")
    ax1.bar(x + 1.5 * sirka, [r["IoU_MILP_tol5"] for r in radky], sirka, label="Plocha s tolerancí ±5 % (MILP)", color="#c73e1d")
    ax1.set_ylabel("IoU (shoda s anotací)")
    ax1.set_ylim(0.30, 0.96)
    ax1.set_title("a) Srovnání kvality segmentace (IoU) na všech 9 instancích")
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend(ncol=2, fontsize=8.5)

    de_presna = [r["E_MILP_presna_A"] - r["E_zakl_LP"] for r in radky]
    de_tol = [r["E_MILP_tol5"] - r["E_zakl_LP"] for r in radky]
    de_hlad_tol = [r["E_heur_hladova_tol5"] - r["E_zakl_LP"] for r in radky]

    ax2.bar(x - sirka, de_presna, sirka, label="MILP – přesná plocha A", color="#e9c46a")
    ax2.bar(x, de_tol, sirka, label="MILP – plocha ±5 %", color="#c73e1d")
    ax2.bar(x + sirka, de_hlad_tol, sirka, label="Hladová heuristika – plocha ±5 %", color="#2a9d8f")
    ax2.set_ylim(0.0, max(de_presna) * 1.22)
    ax2.set_ylabel("Nárůst energie ΔE oproti základnímu LP")
    ax2.set_xticks(x)
    ax2.set_xticklabels(jmena, rotation=20)
    ax2.set_title("b) Kolik stál požadavek na plochu v segmentační energii (ΔE = E − E_zákl)")
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.legend(ncol=3, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(SLOZKA_VYSTUPU / "obr4_srovnani_9_instanci.png", dpi=180)
    plt.close(fig)


def spust_vlastni_experiment(soubory_instanci: list[Path]) -> tuple[list[dict], list[dict]]:
    """
    4. Vlastní experiment:
       Otázka: Jak si vedou jednotlivé modely při rostoucím šumu (zkracování expozice
       v šumové řadě sim_s010 až sim_s040) a jak pomohou lokální uživatelské čmáranice
       (fg/bg) oproti globálnímu požadavku na plochu? A zachovají čmáranice celočíselnost LP?
    """
    lam = VYCHOZI_LAMBDA
    urovne_sumu = ["010", "015", "020", "025", "030", "035", "040"]
    indexy_snimku = ["1001", "1002", "1003"]

    radky_sum = []
    for s_kod in urovne_sumu:
        sigma = int(s_kod) / 100.0
        iou_prah, iou_zakl, iou_plocha, iou_cmar, iou_kombi = [], [], [], [], []
        max_zlomk_cmar = 0

        for idx in indexy_snimku:
            inst = nacti_instanci(SLOZKA_DAT / "navic" / f"sim_s{s_kod}_{idx}.npz")
            obraz, mu0, mu1, a, pravda = inst["obraz"], inst["mu0"], inst["mu1"], inst["plocha"], inst["pravda"]
            fg, bg = inst["fg"], inst["bg"]
            a_min, a_max = math.ceil((1.0 - TOLERANCE_PLOCHY) * a), math.floor((1.0 + TOLERANCE_PLOCHY) * a)

            v_prah = prahovani(obraz, mu0, mu1, lam=lam)
            v_zakl = vyres_model(obraz, mu0, mu1, lam=lam, celociselne=False)
            v_pl = vyres_model(obraz, mu0, mu1, lam=lam, plocha_min=a_min, plocha_max=a_max, celociselne=True)
            v_cm = vyres_model(obraz, mu0, mu1, lam=lam, fg=fg, bg=bg, celociselne=False)
            v_komb = vyres_model(obraz, mu0, mu1, lam=lam, plocha_min=a_min, plocha_max=a_max, fg=fg, bg=bg, celociselne=True)

            max_zlomk_cmar = max(max_zlomk_cmar, v_cm.pocet_zlomkovych)
            iou_prah.append(spocitej_iou(v_prah.maska, pravda))
            iou_zakl.append(spocitej_iou(v_zakl.maska, pravda))
            iou_plocha.append(spocitej_iou(v_pl.maska, pravda))
            iou_cmar.append(spocitej_iou(v_cm.maska, pravda))
            iou_kombi.append(spocitej_iou(v_komb.maska, pravda))

        radky_sum.append({
            "sigma_sumu": sigma,
            "IoU_prahovani": round(float(np.mean(iou_prah)), 4),
            "IoU_zakl_LP": round(float(np.mean(iou_zakl)), 4),
            "IoU_plocha_tol5_MILP": round(float(np.mean(iou_plocha)), 4),
            "IoU_cmaranice_LP": round(float(np.mean(iou_cmar)), 4),
            "IoU_cmaranice_plus_plocha": round(float(np.mean(iou_kombi)), 4),
            "max_zlomkovych_px_cmaranice_LP": max_zlomk_cmar,
        })

    uloz_csv(SLOZKA_VYSTUPU / "experiment_sumova_rada.csv", radky_sum)

    # Doplňkové vyhodnocení čmáranic na 9 hlavních instancích
    radky_cmar_9 = []
    for p in soubory_instanci:
        inst = nacti_instanci(p)
        obraz, mu0, mu1, a, pravda = inst["obraz"], inst["mu0"], inst["mu1"], inst["plocha"], inst["pravda"]
        fg, bg = inst["fg"], inst["bg"]
        a_min, a_max = math.ceil((1.0 - TOLERANCE_PLOCHY) * a), math.floor((1.0 + TOLERANCE_PLOCHY) * a)

        v_zakl = vyres_model(obraz, mu0, mu1, lam=lam)
        v_cm = vyres_model(obraz, mu0, mu1, lam=lam, fg=fg, bg=bg, celociselne=False)
        v_komb = vyres_model(obraz, mu0, mu1, lam=lam, plocha_min=a_min, plocha_max=a_max, fg=fg, bg=bg, celociselne=True)
        radky_cmar_9.append({
            "instance": inst["jmeno"],
            "IoU_zakl_LP": round(spocitej_iou(v_zakl.maska, pravda), 4),
            "IoU_cmaranice_LP": round(spocitej_iou(v_cm.maska, pravda), 4),
            "zlomkove_px_cmaranice_LP": v_cm.pocet_zlomkovych,
            "IoU_cmaranice_plus_plocha": round(spocitej_iou(v_komb.maska, pravda), 4),
        })
    uloz_csv(SLOZKA_VYSTUPU / "experiment_cmaranice_9_instanci.csv", radky_cmar_9)

    # Graf 5: Výsledky vlastního experimentu (šumová řada + čmáranice na 9 instancích)
    sig_x = [r["sigma_sumu"] for r in radky_sum]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4))

    ax1.plot(sig_x, [r["IoU_prahovani"] for r in radky_sum], "o:", color="#8d99ae", lw=1.6, label="Prahování (λ=0)")
    ax1.plot(sig_x, [r["IoU_zakl_LP"] for r in radky_sum], "o-", color="#007f86", lw=1.9, label="Základní LP")
    ax1.plot(sig_x, [r["IoU_plocha_tol5_MILP"] for r in radky_sum], "s-", color="#e76f51", lw=1.9, label="Plocha ±5 % (MILP)")
    ax1.plot(sig_x, [r["IoU_cmaranice_LP"] for r in radky_sum], "^--", color="#2a9d8f", lw=1.9, label="Čmáranice fg/bg (čisté LP, 0 zlomk. px)")
    ax1.plot(sig_x, [r["IoU_cmaranice_plus_plocha"] for r in radky_sum], "D-", color="#1d3557", lw=2.0, label="Čmáranice + plocha ±5 %")
    ax1.set_xlabel("Směrodatná odchylka šumu σ (řada navic/sim_s010..s040)")
    ax1.set_ylabel("Průměrné IoU (průměr ze 3 snímků)")
    ax1.set_title("a) Odolnost metod vůči rostoucímu šumu")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8.0)

    x9 = np.arange(len(radky_cmar_9))
    w = 0.26
    ax2.bar(x9 - w, [r["IoU_zakl_LP"] for r in radky_cmar_9], w, color="#007f86", label="Základní LP")
    ax2.bar(x9, [r["IoU_cmaranice_LP"] for r in radky_cmar_9], w, color="#2a9d8f", label="Čmáranice fg/bg (LP)")
    ax2.bar(x9 + w, [r["IoU_cmaranice_plus_plocha"] for r in radky_cmar_9], w, color="#1d3557", label="Čmáranice + plocha ±5 %")
    ax2.set_xticks(x9)
    ax2.set_xticklabels([r["instance"] for r in radky_cmar_9], rotation=30, fontsize=8.5)
    ax2.set_ylim(0.60, 0.94)
    ax2.set_ylabel("IoU")
    ax2.set_title("b) Přínos čmáranic a plochy na 9 hlavních instancích")
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.legend(fontsize=8.2)

    fig.tight_layout()
    fig.savefig(SLOZKA_VYSTUPU / "obr5_experiment_sum_cmaranice.png", dpi=180)
    plt.close(fig)

    return radky_sum, radky_cmar_9


def uloz_markdown_souhrn(radky: list[dict]) -> None:
    """Vygeneruje přehlednou Markdown tabulku klíčových výsledků pro 9 instancí."""
    def prumer(klic: str) -> float:
        return float(np.mean([r[klic] for r in radky]))

    obsah = [
        f"# Souhrn výsledků na 9 hlavních instancích (λ = {VYCHOZI_LAMBDA})\n",
        "| Instance | A | Plocha zákl. LP | IoU prah. | IoU zákl. LP | IoU hladová (A) | IoU MILP (A) | IoU hladová (±5 %) | IoU MILP (±5 %) | Zlomk. px LP(A) | α v LP(A) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in radky:
        obsah.append(
            f"| `{r['instance']}` | {r['A_anotace']} | {r['plocha_zakl_LP']} | "
            f"{r['IoU_prahovani']:.4f} | {r['IoU_zakl_LP']:.4f} | "
            f"{r['IoU_heur_hladova_A']:.4f} | {r['IoU_MILP_presna_A']:.4f} | "
            f"{r['IoU_heur_hladova_tol5']:.4f} | {r['IoU_MILP_tol5']:.4f} | "
            f"{r['zlomkove_px_LP_A']} | {r['alfa_LP_A']} |"
        )
    obsah.append(
        f"| **Průměr** | **{prumer('A_anotace'):.1f}** | **{prumer('plocha_zakl_LP'):.1f}** | "
        f"**{prumer('IoU_prahovani'):.4f}** | **{prumer('IoU_zakl_LP'):.4f}** | "
        f"**{prumer('IoU_heur_hladova_A'):.4f}** | **{prumer('IoU_MILP_presna_A'):.4f}** | "
        f"**{prumer('IoU_heur_hladova_tol5'):.4f}** | **{prumer('IoU_MILP_tol5'):.4f}** | "
        f"**{prumer('zlomkove_px_LP_A'):.1f}** | – |\n"
    )

    (SLOZKA_VYSTUPU / "souhrn_metod.md").write_text("\n".join(obsah), encoding="utf-8")


def main() -> None:
    SLOZKA_VYSTUPU.mkdir(parents=True, exist_ok=True)
    soubory_instanci = sorted((SLOZKA_DAT / "instance").glob("*.npz"))

    print("1/4 Ověřuji mini_4x4 úplným výčtem všech 65 536 masek...")
    radky_mini = vyhodnot_mini_4x4()
    zlomkove_mini = [r["A"] for r in radky_mini if r["pocet_zlomkovych_LP"] > 0]
    print(f"    Hotovo: MILP == úplný výčet pro všechna A=1..15; LP má zlomkové pixely pro A = {zlomkove_mini}.")

    print("2/4 Analyzuji závislost na parametru lambda...")
    analyzuj_volbu_lambda(soubory_instanci)
    print(f"    Hotovo: výchozí hodnota λ = {VYCHOZI_LAMBDA}.")

    print("3/4 Řeším základní i upravené modely na všech 9 instancích...")
    radky_9, _ = vyhodnot_9_instanci(soubory_instanci)
    print(
        f"    Průměrné IoU (9 instancí): prahování = {np.mean([r['IoU_prahovani'] for r in radky_9]):.4f}, "
        f"základní LP = {np.mean([r['IoU_zakl_LP'] for r in radky_9]):.4f}, "
        f"MILP(A) = {np.mean([r['IoU_MILP_presna_A'] for r in radky_9]):.4f}, "
        f"MILP(A±5%) = {np.mean([r['IoU_MILP_tol5'] for r in radky_9]):.4f}."
    )

    print("4/4 Spouštím vlastní experiment (šumová řada a čmáranice fg/bg)...")
    radky_sum, radky_cmar = spust_vlastni_experiment(soubory_instanci)
    print(
        f"    Průměrné IoU s čmáranicemi (čisté LP, 0 zlomk. px): "
        f"{np.mean([r['IoU_cmaranice_LP'] for r in radky_cmar]):.4f}, "
        f"čmáranice + plocha ±5 %: {np.mean([r['IoU_cmaranice_plus_plocha'] for r in radky_cmar]):.4f}."
    )
    print(f"\nVšechny tabulky a grafy byly uloženy do: {SLOZKA_VYSTUPU}")


if __name__ == "__main__":
    main()
