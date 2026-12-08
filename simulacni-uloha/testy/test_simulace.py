"""Testy simulační úlohy. Spuštění z kořene repozitáře: uv run pytest simulacni-uloha

Test načte uložené řešení (``nacti`` z ``reseni.py``, výchozí soubor
``vystupy/reseni.json``), znovu ho ověří funkcí ``kontrola`` (simulátor,
kontrolní seedy) a zkontroluje přípustnost: uloženým číslům se nevěří.
Dokud ve složce není ``simulator.py`` nebo uložené řešení, test se přeskočí.

Doplňte aspoň jeden test, který odhalí chybné řešení (řešení mimo meze
nebo porušující omezení musí ``kontrola`` označit jako nepřípustné).
Dokud ho nedoplníte, ``test_chybne_reseni`` se hlásí jako přeskočený.

Složka se jmenuje ``simulacni-uloha`` (s pomlčkou), takže ji nejde importovat
jako balík; ``reseni.py`` se proto načítá ze souboru funkcí ``nacti_reseni``.
"""

import importlib.util
from pathlib import Path

import pytest

ULOHA = Path(__file__).resolve().parents[1]
RTOL = 1e-6  # kontrola je deterministická; u zašuměné zvětšete podle zadání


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


def test_chybne_reseni(uloha):
    reseni, sim = uloha
    for spatne in ([2., 0, 0, 0, 0, 0, 0, 0], [0, -0.5, 0, 0, 0, 0, 0, 0], [0]*7, [float('nan')]*8):
        assert reseni.kontrola(spatne, sim)["poruseni"] > reseni.TOL


def test_vyber_nepouziva_kontrolu():
    r = nacti_reseni()
    a=dict(method='CMA-ES',games_per_candidate=5,run=1,train_mean=50,test_mean=999)
    b=dict(method='CMA-ES',games_per_candidate=5,run=2,train_mean=60,test_mean=0)
    assert r.vyber([a,b]) is b
    a['test_mean'],b['test_mean']=0,999
    assert r.vyber([a,b]) is b


def test_ucel_a_cena(uloha):
    import numpy as np
    from types import SimpleNamespace
    r, _ = uloha
    sim=SimpleNamespace(hraj=lambda w,s: {'rady':np.full(len(s),7)})
    f=r.vytvor_ucel(sim,42,k=2,budget=4)
    x=np.zeros(8)
    assert r.cena(x,her_na_kandidata=2)==2
    assert f(x)==-7 and f.used==2
    assert f.evaluate([x])[0]==7 and f.used==4
    with pytest.raises(ValueError):
        f(x)
