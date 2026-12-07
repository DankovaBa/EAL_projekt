"""Testy simulační úlohy S05 podle šablony projektu.

Spuštění z kořene repozitáře: uv run pytest simulacni-uloha
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ULOHA = Path(__file__).resolve().parents[1]
RTOL = 1e-6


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
    assert znovu["hodnota"] == pytest.approx(info["kontrola"]["hodnota"], rel=RTOL, abs=RTOL), \
        "kontrola dává pro uložené řešení jinou hodnotu, než je zapsaná"
    assert np.isclose(np.abs(x).sum(), 1.0), "uložené řešení neleží na jednotkovém simplexu"


def test_chybne_reseni(uloha):
    """Odhalí záměrně pokažené vektory vah (nuly, chybná dimenze, NaN, Inf)."""
    reseni, sim = uloha
    for spatne in [
        np.zeros(8, dtype=float),
        np.array([1.0, 2.0, 3.0]),
        np.array([np.nan, 1.0, -1.0, -1.0, -4.0, -1.0, 0.0, 0.0]),
        np.array([np.inf, 1.0, -1.0, -1.0, -4.0, -1.0, 0.0, 0.0]),
    ]:
        assert reseni.kontrola(spatne, sim, n_her=5)["poruseni"] > reseni.TOL


def test_skalovaci_invariance(uloha):
    """Ověří, že kladné škálování spojitých vah w -> 4.0*w nemění výsledek simulátoru."""
    reseni, sim = uloha
    w = np.array([-0.1351, 0.0910, -0.2841, -0.4706, -0.3171, -0.2603, -0.0971, -0.7025])
    w = w / np.abs(w).sum()
    k1 = reseni.kontrola(w, sim, n_her=20)
    k2 = reseni.kontrola(4.0 * w, sim, n_her=20)
    assert k1["hodnota"] == pytest.approx(k2["hodnota"], rel=1e-12, abs=1e-12)
