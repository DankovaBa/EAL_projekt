"""S05: opakované porovnání metod a počtu her na kandidáta."""
import argparse
import csv
import json
import os
import sys
import tempfile
from pathlib import Path
import numpy as np

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'mplconfig'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluation import BCTS, DELLACHERIE, Evaluator, check_disjoint, test_scores
from random_search import random_search
from cem import cem
from cma_es import cma_es
from tpe import optuna_tpe

ZDE = Path(__file__).resolve().parent
VYSTUPY = ZDE / 'vystupy'
RESENI = VYSTUPY / 'reseni.json'
TOL = 1e-9

METHODS = {'Random Search': random_search, 'CEM': cem, 'CMA-ES': cma_es, 'Optuna TPE': optuna_tpe}
BASELINES = {'Dellacherie': DELLACHERIE, 'BCTS': BCTS}


def nacti_simulator():
    import simulator
    return simulator


def kontrola(x, sim=None, n_her=500):
    try:
        arr = np.asarray(x, dtype=float)
    except (TypeError, ValueError):
        return {'hodnota': np.inf, 'poruseni': 1.0, 'rady_prumer': 0.0}
    if arr.ndim != 1 or arr.shape[0] != 8 or not np.all(np.isfinite(arr)) or np.linalg.norm(arr) <= 1e-12:
        return {'hodnota': np.inf, 'poruseni': 1.0, 'rady_prumer': 0.0}
    sim = sim or nacti_simulator()
    seedy = np.arange(10_000_000, 10_000_000 + int(n_her), dtype=int)
    rady = sim.hraj(arr, seedy)['rady'].astype(float)
    return {'hodnota': -float(rady.mean()), 'poruseni': 0.0, 'rady_prumer': float(rady.mean()),
            'rady_se': float(rady.std(ddof=1)/np.sqrt(len(rady)))}


def nacti(cesta, sim=None):
    data = json.loads(Path(cesta).read_text(encoding='utf-8'))
    return np.asarray(data['reseni'], dtype=float), data


def seed_plan(seed, runs, max_games, test_games):
    """Disjunktní sady i mezi běhy; vyšší rozsah než v prvních etapách."""
    rng = np.random.default_rng(seed)
    all_seeds = rng.choice(2**32, size=runs*(max_games+test_games), replace=False) + 2**32
    blocks = all_seeds.reshape(runs, max_games+test_games)
    return blocks[:, :max_games], blocks[:, max_games:]


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row['method'], row['games_per_candidate']), []).append(row)
    result = []
    for (method, k), group in groups.items():
        out = dict(method=method, games_per_candidate=k, runs=len(group))
        for field in ('raw_best', 'train_mean', 'test_mean', 'optimism', 'raw_optimism'):
            vals = np.array([r[field] for r in group if r[field] != ''], float)
            stats = [vals.mean(), np.median(vals), *np.quantile(vals, [.25,.75]),
                     vals.std(ddof=1) if len(vals)>1 else '', vals.var(ddof=1) if len(vals)>1 else ''] if len(vals) else ['']*6
            out.update({f'{field}_{s}': v for s,v in zip(('mean','median','q1','q3','sd','variance'),stats)})
        result.append(out)
    return result


def plots(rows, history, games, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for metric, title, filename in [('raw_best','Skóre při optimalizaci','boxplot_optimalizace.png'),
                                    ('test_mean','Skóre na nových hrách','boxplot_test.png'),
                                    ('raw_optimism','Optimalizační minus testovací skóre','boxplot_rozdil.png')]:
        fig, axes = plt.subplots(1,len(games), figsize=(max(5,4.8*len(games)),4.8), sharey=True, squeeze=False)
        for ax,k in zip(axes[0],games):
            names = list(METHODS) + (list(BASELINES) if metric == 'test_mean' else [])
            values = [[r[metric] for r in rows if r['method']==m and r['games_per_candidate']==(0 if m in BASELINES else k)] for m in names]
            ax.boxplot(values)
            ax.set_xticks(range(1,len(names)+1), names, rotation=35, ha='right')
            ax.set_title(f'{k} her / kandidát')
            ax.grid(axis='y', alpha=.3)
            if metric=='raw_optimism': ax.axhline(0,color='gray',linestyle='--')
        axes[0,0].set_ylabel('Smazané řady / hra')
        fig.suptitle(title+' (jeden bod = jeden běh / sada her)')
        fig.tight_layout(); fig.savefig(output/filename,dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4.5))
    for m in METHODS:
        vals = [np.array([r['test_mean'] for r in rows if r['method']==m and r['games_per_candidate']==k]) for k in games]
        med=np.array([np.median(v) for v in vals]); q1,q3=np.array([np.quantile(v,[.25,.75]) for v in vals]).T
        ax.errorbar(games,med,yerr=[med-q1,q3-med],marker='o',capsize=4,label=m)
    ax.set(xlabel='Her na kandidáta',ylabel='Testovací skóre (medián a kvartily)',xticks=games)
    ax.legend(); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(output/'vliv_poctu_her.png',dpi=150); plt.close(fig)
    fig,axes=plt.subplots(1,len(games),figsize=(max(5,4.6*len(games)),4.5),sharey=True,squeeze=False)
    for ax,k in zip(axes[0],games):
        for m in METHODS:
            h=[r for r in history if r['method']==m and r['games_per_candidate']==k]
            ids=sorted({r['run'] for r in h})
            x=np.array([r['games_used'] for r in h if r['run']==ids[0]])
            y=np.array([[r['best_mean'] for r in h if r['run']==i] for i in ids])
            ax.plot(x,np.median(y,axis=0),label=m)
        ax.set(title=f'{k} her / kandidát',xlabel='Spotřebované hry'); ax.grid(alpha=.3)
    axes[0,0].set_ylabel('Medián nejlepšího skóre při ladění'); axes[0,-1].legend()
    fig.tight_layout(); fig.savefig(output/'prubeh_optimalizace.png',dpi=150); plt.close(fig)


def experiment(budget, games, runs, test_games, seed, output):
    output.mkdir(parents=True, exist_ok=True)
    train, test = seed_plan(seed, runs, max(budget, max(games)), test_games)
    check_disjoint(train.ravel(), test.ravel())
    np.savez(output/'seeds.npz', train=train, test=test, games=games, budget=budget, master_seed=seed)
    rows, history, raw = [], [], []
    total = runs*(len(games)*len(METHODS)+len(BASELINES))
    for i in range(runs):
        def record(name,k,w,raw_best,score,used,history_count):
            scores = test_scores(w, train.ravel(), test[i])
            mean = float(scores.mean()); sd = float(scores.std(ddof=1))
            rows.append(dict(run=i+1,method=name,games_per_candidate=k,games_used=used,candidates=history_count,
                             raw_best=raw_best,train_mean=score,test_mean=mean,test_sd=sd,test_se=sd/np.sqrt(test_games),
                             optimism=score-mean if score!='' else '',
                             raw_optimism=raw_best-mean if raw_best!='' else '',**{f'w{j}':v for j,v in enumerate(w)}))
            raw.extend(dict(run=i+1,method=name,games_per_candidate=k,seed=int(s),lines=int(r)) for s,r in zip(test[i],scores))
            print(f'[{len(rows)}/{total}] běh {i+1}, {name}, k={k}: raw={raw_best if raw_best=="" else round(raw_best,2)}, holdout={score if score=="" else round(score,2)}, test={mean:.2f}',flush=True)
        for k in games:
            holdout_n = max(k, int(round(0.1*budget))) if budget >= 100 else 0
            holdout_seeds = train[i,:holdout_n] if holdout_n > 0 else None
            pool = train[i,holdout_n:]
            blocks = pool[:(len(pool)//k)*k].reshape(-1, k)
            for mi,(name,method) in enumerate(METHODS.items()):
                evaluator=Evaluator(blocks[0],budget,seed_blocks=blocks)
                rng=np.random.default_rng(np.random.SeedSequence([seed, i, mi, 173]))
                if name == 'CEM':
                    w,score,h=method(evaluator,rng,population_size=14 if budget>=100 else 10,return_mean=True,holdout_seeds=holdout_seeds)
                elif name == 'CMA-ES':
                    w,score,h=method(evaluator,rng,return_mean=True,holdout_seeds=holdout_seeds)
                else:
                    w,score,h=method(evaluator,rng,holdout_seeds=holdout_seeds)
                raw_best = max(row[2] for row in h) if h else score
                history.extend(dict(run=i+1,method=name,games_per_candidate=k,games_used=g,candidate_mean=s,best_mean=b) for g,s,b in h)
                record(name,k,w,raw_best,score,evaluator.used,len(h))
        for name,w in BASELINES.items(): record(name,0,w,'','',0,0)
        # Ukládáme po každém úplném běhu, aby výsledky nezmizely při přerušení.
        write_csv(output/'runs.csv',rows); write_csv(output/'history.csv',history); write_csv(output/'test_games.csv',raw)
        write_csv(output/'summary.csv',summarize(rows))
    plots(rows,history,games,output)
    return rows


def main():
    if '--single' in sys.argv:
        sys.argv.remove('--single')
        from single_run import main as single_main
        if '--output' not in sys.argv and not any(a.startswith('--output=') for a in sys.argv):
            sys.argv.extend(['--output',str(Path(__file__).parent/'vystupy_single')])
        single_main(); return
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--budget',type=int,default=1000)
    p.add_argument('--games',type=int,nargs='+',default=[4,10,20])
    p.add_argument('--runs',type=int,default=10)
    p.add_argument('--test-games',type=int,default=200)
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--output',type=Path)
    p.add_argument('--quick',action='store_true')
    p.add_argument('--finish-only',action='store_true',help='Použije hotová CSV z hlavního experimentu.')
    p.add_argument('--main-only',action='store_true',help='Pouze hlavní experiment (bez finále).')
    args=p.parse_args()
    if args.quick: args.budget,args.games,args.runs,args.test_games=24,[3,6],2,20
    if not (1<=args.budget<=1000 and args.runs>=2 and args.test_games>=2 and args.seed>=0 and all(1<=k<=args.budget for k in args.games)):
        p.error('Neplatný rozpočet, počet her, počet běhů nebo seed.')
    games=sorted(set(args.games))
    output=args.output or Path(__file__).parent/('vystupy_quick' if args.quick else 'vystupy')
    if not args.finish_only:
        experiment(args.budget,games,args.runs,args.test_games,args.seed,output)
    if not args.main_only:
        from finale import finish
        finish(output,quick=args.quick,budget=args.budget)


if __name__=='__main__': main()
