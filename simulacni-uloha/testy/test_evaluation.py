import importlib.util
import sys
from pathlib import Path
ULOHA = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ULOHA))

def nacti_reseni():
    spec=importlib.util.spec_from_file_location('s05_reseni_test',ULOHA/'reseni.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

import numpy as np
import pytest

import evaluation
from evaluation import Evaluator, make_seeds, check_disjoint, to_simplex
from random_search import random_search
from s05_io import read_rows


def test_to_simplex():
    u = to_simplex([2.0, -1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert np.allclose(u, [0.5, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert np.allclose(to_simplex(np.zeros(8)), np.full(8, 1.0 / 8.0))


def test_batch_layout_and_budget(monkeypatch):
    def fake_hraj(weights, seeds):
        np.testing.assert_array_equal(weights[:, 0], [1, 1, 3, 3])
        np.testing.assert_array_equal(seeds, [10, 20, 10, 20])
        return {'rady': np.array([1, 3, 5, 7])}
    monkeypatch.setattr(evaluation, 'hraj', fake_hraj)
    e = Evaluator([10, 20], budget=4)
    np.testing.assert_array_equal(e.evaluate([np.ones(8), np.ones(8)*3]), [2, 6])
    assert e.used == 4
    with pytest.raises(ValueError, match='Překročení'):
        e.evaluate(np.ones(8))
    assert e.used == 4


def test_seeds():
    train, test = make_seeds(42, 10, 100)
    check_disjoint(train, test)
    assert len(set(train) | set(test)) == 110
    np.testing.assert_array_equal(train, make_seeds(42, 10, 100)[0])
    with pytest.raises(ValueError, match='překrývají'):
        check_disjoint(train, [train[0]])


def test_random_search_remainder(monkeypatch):
    monkeypatch.setattr(evaluation, 'hraj', lambda w, s: {'rady': np.ones(len(s))})
    e = Evaluator([1, 2, 3], budget=10)
    w, score, history = random_search(e, np.random.default_rng(42))
    assert e.used == 9 and e.remaining == 1
    assert len(history) == 3 and score == 1 and w.shape == (8,)


def test_real_simulator_determinism():
    w = evaluation.DELLACHERIE
    a = evaluation.hraj(w, [42])['rady']
    b = evaluation.hraj(w, [42])['rady']
    np.testing.assert_array_equal(a, b)


def test_cem_budget_and_signs(monkeypatch):
    from cem import cem
    calls = []
    def fake_hraj(w, s):
        assert (w[:, 1] >= 0).all()
        assert (w[:, [0, 2, 3, 4, 5, 6, 7]] <= 0).all()
        assert np.allclose(np.abs(w).sum(axis=1), 1.0)
        calls.append(w.copy())
        return {'rady': 10 + w[:, 1]}
    monkeypatch.setattr(evaluation, 'hraj', fake_hraj)
    e = Evaluator([1, 2, 3], budget=25)
    w, score, history = cem(e, np.random.default_rng(42), population_size=3)
    assert e.used == 24 and len(history) == 8 and len(calls) == 3
    assert score == max(row[1] for row in history)
    assert np.isclose(score, 10 + w[1])
    e2 = Evaluator([1, 2, 3], budget=25)
    w2, score2, history2 = cem(e2, np.random.default_rng(42), population_size=3)
    np.testing.assert_array_equal(w, w2)
    assert score == score2 and history == history2


def test_cma_es_budget_and_reproducibility(monkeypatch):
    from cma_es import cma_es
    def fake_hraj(w, s):
        assert (w[:, 1] >= 0).all()
        assert (w[:, [0, 2, 3, 4, 5, 6, 7]] <= 0).all()
        assert np.allclose(np.abs(w).sum(axis=1), 1.0)
        return {'rady': 10 - ((np.abs(w) - 0.2)**2).sum(axis=1)}
    monkeypatch.setattr(evaluation, 'hraj', fake_hraj)
    e = Evaluator([1, 2, 3], budget=100)
    w, score, history = cma_es(e, np.random.default_rng(42), population_size=6)
    assert e.used == 99 and len(history) == 33
    assert score == max(row[1] for row in history)
    assert np.isclose(score, 10 - ((np.abs(w) - 0.2)**2).sum())
    e2 = Evaluator([1, 2, 3], budget=100)
    w2, score2, history2 = cma_es(e2, np.random.default_rng(42), population_size=6)
    np.testing.assert_array_equal(w, w2)
    assert score == score2 and history == history2


def test_cma_es_updates_mean_on_final_generation(monkeypatch):
    from cma_es import cma_es
    def fake_hraj(w, s):
        return {'rady': 10 + w[:, 1]}
    monkeypatch.setattr(evaluation, 'hraj', fake_hraj)
    e = Evaluator([1, 2], budget=12)
    w, _, history = cma_es(e, np.random.default_rng(42), population_size=6, return_mean=True)
    assert e.used == 12 and len(history) == 6
    initial_w = np.full(8, 1.0 / 8.0) * evaluation.SIGNS
    assert not np.allclose(w, initial_w)
    assert (w[1] >= 0) and (w[[0, 2, 3, 4, 5, 6, 7]] <= 0).all()
    assert np.isclose(np.abs(w).sum(), 1.0)


def test_optuna_tpe_budget_and_simplex(monkeypatch):
    from tpe import optuna_tpe
    def fake_hraj(w, s):
        assert (w[:, 1] >= 0).all()
        assert (w[:, [0, 2, 3, 4, 5, 6, 7]] <= 0).all()
        assert np.allclose(np.abs(w).sum(axis=1), 1.0)
        return {'rady': 10 + w[:, 1]}
    monkeypatch.setattr(evaluation, 'hraj', fake_hraj)
    e = Evaluator([1, 2, 3], budget=25)
    w, score, history = optuna_tpe(e, np.random.default_rng(42), n_startup_trials=3)
    assert e.used == 24 and len(history) == 8 and np.isclose(np.abs(w).sum(), 1.0)


def test_reflection():
    from cma_es import reflect_unit
    np.testing.assert_allclose(reflect_unit([-2.2, -0.3, 0, 0.4, 1, 1.3, 2.2]),
                               [0.2, 0.3, 0, 0.4, 1, 0.7, 0.2])


def test_seed_plan_disjoint():
    seed_plan = nacti_reseni().seed_plan
    train,test = seed_plan(2026, 10, 20, 200)
    assert train.shape == (10,20) and test.shape == (10,200)
    assert len(set(train.ravel()) | set(test.ravel())) == 2200
    assert (train >= 2**32).all() and (test >= 2**32).all()
    np.testing.assert_array_equal(train, seed_plan(2026,10,20,200)[0])


@pytest.mark.parametrize('budget', [12, 100])
def test_experiment_pipeline(monkeypatch, tmp_path, budget):
    reseni = nacti_reseni()
    monkeypatch.setattr(evaluation, 'hraj', lambda w,s: {'rady': np.arange(len(s)) % 10})
    rows = reseni.experiment(budget,[2,3],2,4,42,tmp_path)
    assert len(rows)==20
    assert all(r['games_used']==budget for r in rows if r['method'] in reseni.METHODS)
    assert all(r['games_used']==0 for r in rows if r['method'] in reseni.BASELINES)
    assert len(reseni.summarize(rows))==10
    history = read_rows(tmp_path/'history.csv')
    holdout = 10 if budget == 100 else 0
    assert max(int(row['games_used']) for row in history) == budget - holdout
    for name in ['runs.csv','summary.csv','souhrn.csv','test_games.csv','history.csv','seeds.npz','boxplot_test.png','boxplot_optimalizace.png','boxplot_rozdil.png','vliv_poctu_her.png','prubeh_optimalizace.png','prubehy_jednotlivych_behu.png']:
        assert (tmp_path/name).stat().st_size>0


def test_seed_experiment_budget_and_disjoint(monkeypatch):
    from finale import one_run
    calls=[]
    def fake(w,s):
        calls.append(np.array(s))
        return {'rady': 10+w[:,1] if np.asarray(w).ndim==2 else np.full(len(s),10.)}
    monkeypatch.setattr(evaluation,'hraj',fake)
    blocks=np.array([[1,2],[3,4]])
    for changing in (False,True):
        calls.clear()
        _,r=one_run(blocks,[5,6,7,8,9,10],[11,12],24,3,2,42,changing)
        assert r['games_used']==24 and r['rerank_games']==12
        assert set(calls[0])=={1,2}
        assert set(calls[1])==({3,4} if changing else {1,2})
        assert set(calls[2])=={5,6,7,8,9,10}
        assert set(calls[3])=={11,12}
    with pytest.raises(ValueError,match='překrývají'):
        one_run(blocks,[1,6,7,8,9,10],[11,12],24,3,2,42,True)
