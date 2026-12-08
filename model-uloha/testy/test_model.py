"""
Automatizované testy pro úlohu M04 – Segmentace jader.

Spuštění z kořene repozitáře:
    uv run pytest model-uloha
"""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path
import numpy as np
import pytest

ULOHA = Path(__file__).resolve().parents[1]
if str(ULOHA) not in sys.path:
    sys.path.insert(0, str(ULOHA))

from model import (
    VysledekModelu,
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

SLOZKA_DAT = ULOHA / "data"


def zkontroluj_cernobile_reseni(
    vysledek: VysledekModelu,
    obraz: np.ndarray,
    mu0: float,
    mu1: float,
    lam: float,
    plocha_min: int | None = None,
    plocha_max: int | None = None,
    kontrola_lokalniho_optima: bool = False,
) -> None:
    """
    Nezávislý audit černobílého řešení:
      1. Ověří, že maska má správný rozměr a obsahuje výhradně hodnoty 0 a 1.
      2. Ověří souhlas energie hlášené řešičem s nezávislým výpočtem spocitej_energii().
      3. Ověří splnění omezení na plochu [plocha_min, plocha_max], je-li zadáno.
      4. Volitelně (pro neomezenou úlohu) ověří nutnou podmínku optima: překlopení
         žádného jednotlivého pixelu nesmí snížit celkovou energii.
    """
    maska = vysledek.maska
    assert maska.shape == obraz.shape, "Nesouhlasí tvar výsledné masky."

    unikatni = np.unique(np.round(maska, 6))
    assert set(unikatni.tolist()).issubset({0.0, 1.0}), (
        f"Maska není černobílá, obsahuje zlomkové hodnoty: {unikatni}"
    )

    skutecna_e = spocitej_energii(maska, obraz, mu0, mu1, lam)
    assert math.isclose(vysledek.energie, skutecna_e, abs_tol=1e-6), (
        f"Nahlášená energie {vysledek.energie} nesouhlasí s nezávislým přepočtem {skutecna_e}."
    )
    assert math.isclose(vysledek.energie_resice, skutecna_e, abs_tol=1e-4), (
        f"Energie řešiče {vysledek.energie_resice} se liší od skutečné energie {skutecna_e} "
        "(pravděpodobně chybná účelová funkce nebo chybějící hrany v modelu)."
    )

    plocha = int(round(float(maska.sum())))
    if plocha_min is not None:
        assert plocha >= plocha_min, f"Plocha masky {plocha} je menší než požadované minimum {plocha_min}."
    if plocha_max is not None:
        assert plocha <= plocha_max, f"Plocha masky {plocha} překračuje požadované maximum {plocha_max}."

    if kontrola_lokalniho_optima:
        # Nutná podmínka globálního minima neomezené úlohy: 1-pixelové okolí v Hammingově vzdálenosti
        vyska, sirka = obraz.shape
        for r in range(vyska):
            for c in range(sirka):
                kopie = maska.copy()
                kopie[r, c] = 1.0 - kopie[r, c]
                e_soused = spocitej_energii(kopie, obraz, mu0, mu1, lam)
                assert e_soused >= skutecna_e - 1e-9, (
                    f"Řešení není optimální: překlopení pixelu {(r, c)} sníží energii "
                    f"ze {skutecna_e:.6f} na {e_soused:.6f}."
                )


def test_nezavisla_energie_na_znamych_tvarech():
    """Ověří ručně spočitatelnou datovou a hranicovou energii na jednoduché mřížce."""
    obraz = np.zeros((6, 6), dtype=np.float64)
    # Čtverec 2x2 uprostřed mřížky 6x6 má 4 pixely jádra a přesně 8 hraničních hran
    maska = np.zeros((6, 6), dtype=np.float64)
    maska[2:4, 2:4] = 1.0

    mu0, mu1, lam = 0.0, 1.0, 0.25
    # Datová cena: 32 pixelů pozadí stojí 0, 4 pixely jádra (s jasem 0) stojí 4 * (0 - 1)^2 = 4.0
    # Hranicová cena: 8 hran * 0.25 = 2.0 -> celkem 6.0
    assert math.isclose(spocitej_energii(maska, obraz, mu0, mu1, lam), 6.0, abs_tol=1e-12)


def test_prahovani_odpovida_nulove_lambda():
    """Pro lambda = 0 musí základní LP vrátit přesně masku prostého prahování."""
    inst = nacti_instanci(SLOZKA_DAT / "instance" / "sim_0.npz")
    v_prah = prahovani(inst["obraz"], inst["mu0"], inst["mu1"], lam=0.0)
    v_lp = vyres_model(inst["obraz"], inst["mu0"], inst["mu1"], lam=0.0, celociselne=False)

    assert math.isclose(v_prah.energie, v_lp.energie, abs_tol=1e-9)
    assert np.array_equal(v_prah.maska, v_lp.maska)


def test_mini_4x4_uplny_vycet_a_vsechny_plochy():
    """
    Nezávislá kontrola na mini_4x4.npz:
      - základní LP == minimální řez == úplný výčet všech 65 536 masek,
      - pro každou plochu A = 1..15 dá MILP totéž minimum jako úplný výčet,
      - LP je dolní mezí (E_LP <= E_ILP) a jeho vrcholové řešení má nejvýše jednu šedou hodnotu.
    """
    inst = nacti_instanci(SLOZKA_DAT / "mini_4x4.npz")
    obraz, mu0, mu1, lam = inst["obraz"], inst["mu0"], inst["mu1"], inst["lam"]

    vycet = uplny_vycet_mini(obraz, mu0, mu1, lam)
    v_rez = minimalni_rez(obraz, mu0, mu1, lam)
    v_lp = vyres_model(obraz, mu0, mu1, lam, celociselne=False)

    zkontroluj_cernobile_reseni(v_rez, obraz, mu0, mu1, lam, kontrola_lokalniho_optima=True)
    zkontroluj_cernobile_reseni(v_lp, obraz, mu0, mu1, lam, kontrola_lokalniho_optima=True)
    assert math.isclose(vycet["globalni_energie"], v_lp.energie, abs_tol=1e-9)
    assert math.isclose(vycet["globalni_energie"], v_rez.energie, abs_tol=1e-9)

    for a in range(1, 16):
        e_optimum = vycet["podle_plochy"][a]["energie"]
        v_lp_a = vyres_model(obraz, mu0, mu1, lam, plocha_min=a, plocha_max=a, celociselne=False)
        v_milp_a = vyres_model(obraz, mu0, mu1, lam, plocha_min=a, plocha_max=a, celociselne=True)
        v_ser_a = zaokrouhli_serazenim(v_lp_a.maska, obraz, mu0, mu1, lam, a, a)
        v_hlad_a = zaokrouhli_hladove(v_lp_a.maska, obraz, mu0, mu1, lam, a, a)

        zkontroluj_cernobile_reseni(v_milp_a, obraz, mu0, mu1, lam, plocha_min=a, plocha_max=a)
        zkontroluj_cernobile_reseni(v_ser_a, obraz, mu0, mu1, lam, plocha_min=a, plocha_max=a)
        zkontroluj_cernobile_reseni(v_hlad_a, obraz, mu0, mu1, lam, plocha_min=a, plocha_max=a)

        assert math.isclose(v_milp_a.energie, e_optimum, abs_tol=1e-9)
        assert v_milp_a.mip_gap == pytest.approx(0.0, abs=1e-10)
        assert v_lp_a.energie <= e_optimum + 1e-9
        assert v_hlad_a.energie >= e_optimum - 1e-9
        # Vrcholové LP řešení s jedním rovnostním omezením smí mít nejvýše jednu zlomkovou hladinu alfa
        assert len(v_lp_a.zlomkove_hodnoty) <= 1


def test_shoda_lp_a_rezu_na_velkych_instancich():
    """Ověří shodu základního LP a minimálního řezu na simulovaném i skutečném snímku 48x48."""
    for nazev in ("sim_0.npz", "bbbc_A02.npz"):
        inst = nacti_instanci(SLOZKA_DAT / "instance" / nazev)
        v_lp = vyres_model(inst["obraz"], inst["mu0"], inst["mu1"], lam=0.12, celociselne=False)
        v_rez = minimalni_rez(inst["obraz"], inst["mu0"], inst["mu1"], lam=0.12)

        zkontroluj_cernobile_reseni(v_lp, inst["obraz"], inst["mu0"], inst["mu1"], lam=0.12)
        zkontroluj_cernobile_reseni(v_rez, inst["obraz"], inst["mu0"], inst["mu1"], lam=0.12)
        assert math.isclose(v_lp.energie, v_rez.energie, abs_tol=1e-7)
        assert np.array_equal(v_lp.maska, v_rez.maska)


def test_vliv_algoritmu_lp_simplex_vs_vnitrni_bod():
    """
    Demonstruje odpověď na otázku ze zadání: záleží na algoritmu LP?
    Při nejednoznačném optimu (zde symetrický obraz s jasem přesně mezi mu0 a mu1,
    kde maska samých 0 i maska samých 1 mají shodnou minimální energii) vrátí
    simplexová metoda černobílý vrchol, zatímco metoda vnitřního bodu bez crossoveru
    vrátí zlomkový vnitřní bod stěny optimálních řešení (x_i in (0, 1)).
    """
    obraz = np.full((2, 2), 0.5, dtype=np.float64)
    v_simplex = vyres_model(obraz, mu0=0.0, mu1=1.0, lam=0.2, metoda_lp="simplex")
    v_ipm = vyres_model(obraz, mu0=0.0, mu1=1.0, lam=0.2, metoda_lp="ipm", crossover=False)

    assert math.isclose(v_simplex.energie, v_ipm.energie, abs_tol=1e-9)
    assert v_simplex.pocet_zlomkovych == 0
    assert v_ipm.pocet_zlomkovych == 4
    assert np.all((v_ipm.maska > 0.05) & (v_ipm.maska < 0.95))


def test_cmaranice_zachovavaji_celociselnost_lp():
    """Ověří binární masku a dodržení čmáranic v základním LP."""
    inst = nacti_instanci(SLOZKA_DAT / "instance" / "sim_3.npz")
    fg, bg = inst["fg"], inst["bg"]
    v_cm = vyres_model(inst["obraz"], inst["mu0"], inst["mu1"], lam=0.12, fg=fg, bg=bg, celociselne=False)

    assert v_cm.pocet_zlomkovych == 0
    assert np.all(v_cm.maska.ravel()[fg] == 1.0)
    assert np.all(v_cm.maska.ravel()[bg] == 0.0)


def test_odhali_zamerne_pokazene_reseni():
    """
    Povinný test dle zadání: ověří, že naše kontrolní mechanismy spolehlivě odhalí
    záměrně pokažená řešení různých typů.
    """
    inst = nacti_instanci(SLOZKA_DAT / "mini_4x4.npz")
    obraz, mu0, mu1, lam = inst["obraz"], inst["mu0"], inst["mu1"], inst["lam"]
    spravne = vyres_model(obraz, mu0, mu1, lam, celociselne=False)

    # Ověříme, že správné řešení auditem projde bez chyby
    zkontroluj_cernobile_reseni(spravne, obraz, mu0, mu1, lam, kontrola_lokalniho_optima=True)

    # Pokažení 1: Řešič prohodil role jádra a pozadí (mu0 <-> mu1, invertovaná maska)
    pokazene_prohozene = vyres_model(obraz, mu0=mu1, mu1=mu0, lam=lam, celociselne=False)
    # Přepočítáme jeho skutečnou energii vůči správnému zadání, ale lokální optimalita selže!
    pokazene_1 = VysledekModelu(
        maska=pokazene_prohozene.maska,
        energie=spocitej_energii(pokazene_prohozene.maska, obraz, mu0, mu1, lam),
        energie_resice=spocitej_energii(pokazene_prohozene.maska, obraz, mu0, mu1, lam),
        plocha=pokazene_prohozene.plocha,
        pocet_zlomkovych=0,
        zlomkove_hodnoty=np.array([]),
        uspech=True,
    )
    with pytest.raises(AssertionError, match="Řešení není optimální"):
        zkontroluj_cernobile_reseni(pokazene_1, obraz, mu0, mu1, lam, kontrola_lokalniho_optima=True)

    # Pokažení 2: V modelu chybí polovina hraničních nerovností -> řešič hlásí nižší energii, než maska skutečně má
    falesna_energie = VysledekModelu(
        maska=spravne.maska,
        energie=spravne.energie,
        energie_resice=spravne.energie - 0.25,
        plocha=spravne.plocha,
        pocet_zlomkovych=0,
        zlomkove_hodnoty=np.array([]),
        uspech=True,
    )
    with pytest.raises(AssertionError, match="Energie řešiče"):
        zkontroluj_cernobile_reseni(falesna_energie, obraz, mu0, mu1, lam)

    # Pokažení 3: Výstup pro úlohu s plochou A=9 zůstal nezaokrouhlený (obsahuje šedé pixely 0.5)
    nezaokrouhlene_lp = vyres_model(obraz, mu0, mu1, lam, plocha_min=9, plocha_max=9, celociselne=False)
    with pytest.raises(AssertionError, match="Maska není černobílá"):
        zkontroluj_cernobile_reseni(nezaokrouhlene_lp, obraz, mu0, mu1, lam, plocha_min=9, plocha_max=9)

    # Pokažení 4: Heuristika porušila požadovanou plochu A=8 (vrátila masku s plochou 6)
    with pytest.raises(AssertionError, match="Plocha masky"):
        zkontroluj_cernobile_reseni(spravne, obraz, mu0, mu1, lam, plocha_min=8, plocha_max=8)


def test_metrika_iou():
    """Základní ověření výpočtu IoU na krajních případech."""
    a = np.array([[1, 1], [0, 0]], dtype=bool)
    b = np.array([[1, 0], [1, 0]], dtype=bool)
    assert math.isclose(spocitej_iou(a, a), 1.0)
    assert math.isclose(spocitej_iou(a, ~a), 0.0)
    assert math.isclose(spocitej_iou(a, b), 1.0 / 3.0)


def test_krivka_nulove_lambda_s_toleranci():
    """Bez hranicové ceny lze bod v uloženém grafu ověřit seřazením datových úspor."""
    iou = []
    for cesta in sorted((SLOZKA_DAT / "instance").glob("*.npz")):
        inst = nacti_instanci(cesta)
        obraz, a = inst["obraz"], inst["plocha"]
        uspora = (obraz - inst["mu0"]) ** 2 - (obraz - inst["mu1"]) ** 2
        pocet = np.clip(np.count_nonzero(uspora > 0), math.ceil(0.95 * a), math.floor(1.05 * a))
        maska = np.zeros(obraz.size, dtype=bool)
        maska[np.argsort(-uspora.ravel())[:pocet]] = True
        iou.append(spocitej_iou(maska.reshape(obraz.shape), inst["pravda"]))
    with (ULOHA / "vystupy" / "zavislost_lambda.csv").open(encoding="utf-8") as soubor:
        radek = next(r for r in csv.DictReader(soubor) if float(r["lambda"]) == 0.0)
    assert float(radek["IoU_s_plochou_tol5pct_9_instanci"]) == round(float(np.mean(iou)), 4)
