"""Testy simulační úlohy S05 (Tetris).

Spuštění z kořene repozitáře:
    uv run pytest simulacni-uloha

Testy ověřují:
1. Načtení modulu ``reseni.py`` a ``simulator.py``.
2. Reprodukovatelnost a přípustnost uloženého řešení ``vystupy/reseni.json``
   přepočtem přes ``kontrola``.
3. Odhalení záměrně pokažených řešení (nulové váhy, chybná dimenze, NaN/Inf).
4. Nemožnost překročit rozpočet 1000 her přes ``Pocitadlo`` (včetně dávkového volání).
5. Neexistenci úniku seedů mezi trénováním, kontrolou a turnajem.
6. Škálovací invarianci funkce ``kontrola`` vůči kladnému násobení vektoru vah.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ULOHA = Path(__file__).resolve().parents[1]
RTOL = 1e-6  # kontrola je deterministická


def nacti_reseni():
    spec = importlib.util.spec_from_file_location("simulace_reseni", ULOHA / "reseni.py")
    modul = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modul)
    return modul


def test_kostra_jde_nacist():
    nacti_reseni()


@pytest.fixture
def uloha():
    if not (ULOHA / "simulator.py").exists():
        pytest.skip("simulator.py ještě není ve složce simulacni-uloha/")
    reseni = nacti_reseni()
    return reseni, reseni.nacti_simulator()


def test_ulozene_reseni_sedi_a_je_pripustne(uloha):
    reseni, sim = uloha
    if not reseni.RESENI.exists():
        pytest.skip(f"chybí {reseni.RESENI.relative_to(ULOHA)}, spusťte simulacni-uloha/reseni.py")
    x, info = reseni.nacti(reseni.RESENI, sim)
    znovu = reseni.kontrola(x, sim)
    assert znovu["poruseni"] <= reseni.TOL, "uložené řešení není přípustné"
    assert znovu["hodnota"] == pytest.approx(info["kontrola"]["hodnota"], rel=RTOL, abs=RTOL), (
        "kontrola dává pro uložené řešení jinou hodnotu, než je zapsaná"
    )
    assert znovu["rady_prumer"] > 100.0, "uložené řešení má podezřele nízké skóre"


def test_chybne_reseni(uloha):
    """Odhalí záměrně pokažená řešení (nulový vektor, špatná dimenze, NaN/Inf)."""
    reseni, sim = uloha
    pokazena = [
        np.zeros(8, dtype=float),
        np.array([1.0, 2.0, 3.0]),
        np.array([np.nan, 1.0, -1.0, -1.0, -4.0, -1.0, 0.0, 0.0]),
        np.array([np.inf, 1.0, -1.0, -1.0, -4.0, -1.0, 0.0, 0.0]),
    ]
    for spatne in pokazena:
        vys = reseni.kontrola(spatne, sim, n_her=5)
        assert vys["poruseni"] > reseni.TOL, f"pokažené řešení {spatne!r} nebylo odhaleno"
        assert np.isinf(vys["hodnota"])


def test_rozpocet_nelze_prekrocit(uloha):
    """Ověří, že Pocitadlo striktně hlídá rozpočet 1000 her i u dávkových volání."""
    reseni, sim = uloha
    f = reseni.Pocitadlo(reseni.vytvor_ucel(sim, seed=0), reseni.ROZPOCET, cena=reseni.cena)
    w = np.array([-1.0, 1.0, -1.0, -1.0, -4.0, -1.0, 0.0, 0.0])
    # Dávka 10 kandidátů × 100 her = 1000 her přesně vyčerpá rozpočet
    X = np.tile(w, (10, 1))
    y = f(X, n_her=100, sdilene=True)
    assert len(y) == 10
    assert f.spotrebovano == reseni.ROZPOCET
    # Jakékoli další volání musí vyvolat RozpocetVycerpan
    with pytest.raises(reseni.RozpocetVycerpan):
        f(w, n_her=1)


def test_zadny_unik_kontrolnich_seedu(uloha):
    """Ověří, že trénovací, kontrolní a turnajové seedy jsou navzájem disjunktní."""
    reseni, sim = uloha
    kon_set = set(reseni.kontrolni_seedy(max(reseni.N_KONTROLA, reseni.N_FINAL)).tolist())
    tur_set = set(reseni.turnajove_seedy(reseni.N_TURNAJ).tolist())
    assert kon_set.isdisjoint(tur_set)

    for seed in reseni.SEEDY:
        ucel = reseni.vytvor_ucel(sim, seed)
        start = ucel._stav["dalsi_seed"]
        konec = start + reseni.ROZPOCET
        tr_set = set(range(start, konec))
        assert tr_set.isdisjoint(kon_set), f"seed {seed} zasahuje do kontrolních seedů"
        assert tr_set.isdisjoint(tur_set), f"seed {seed} zasahuje do turnajových seedů"


def test_skalovaci_invariance(uloha):
    """Ověří, že kladné škálování vah w -> 3.7*w nemění rozhodnutí simulátoru."""
    reseni, sim = uloha
    w = np.array([-1.0, 1.0, -1.0, -1.0, -4.0, -1.0, 0.0, 0.0])
    k1 = reseni.kontrola(w, sim, n_her=20)
    k2 = reseni.kontrola(3.7 * w, sim, n_her=20)
    assert k1["hodnota"] == pytest.approx(k2["hodnota"], rel=1e-12, abs=1e-12)
