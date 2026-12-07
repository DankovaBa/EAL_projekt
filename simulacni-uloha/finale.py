"""Doplňující experiment: pevné/měnící se seedy a nezávislé finále."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from evaluation import Evaluator, check_disjoint, test_scores, BCTS, DELLACHERIE
from cma_es import cma_es


class RecordingEvaluator(Evaluator):
    """Každá generace má společné hry; volitelně novou sadu v další generaci."""
    def __init__(self, blocks, budget, changing):
        super().__init__(blocks[0], budget)
        self.blocks = np.asarray(blocks)
        self.changing = changing
        self.calls = 0
        self.records = []

    def evaluate(self, candidates):
        if self.changing:
            self.seeds = self.blocks[self.calls]
        scores = super().evaluate(candidates)
        self.calls += 1
        self.records.extend((w.copy(), float(s)) for w, s in zip(candidates, scores))
        return scores


def one_run(blocks, rerank, test, budget, pop, shortlist, seed, changing):
    search_budget = budget - shortlist * len(rerank)
    check_disjoint(np.asarray(blocks).ravel(), rerank)
    check_disjoint(np.r_[np.asarray(blocks).ravel(), rerank], test)
    e = RecordingEvaluator(blocks, search_budget, changing)
    cma_es(e, np.random.default_rng(seed), population_size=pop)
    # Stejné pravidlo pro obě ramena: vybereme nejlepších L měřených kandidátů.
    candidates = np.array([w for w,s in sorted(e.records, key=lambda x:x[1], reverse=True)[:shortlist]])
    if len(candidates) != shortlist:
        raise ValueError('Nedostatek kandidátů pro závěrečné přehodnocení.')
    v = Evaluator(rerank, budget - e.used)
    values = v.evaluate(candidates)
    i = int(values.argmax())
    w = candidates[i]
    result = test_scores(w, np.r_[np.asarray(blocks).ravel(), rerank], test)
    return w, dict(search_games=e.used, rerank_games=v.used, games_used=e.used+v.used,
                   search_best=max(s for _,s in e.records), rerank_mean=float(values[i]),
                   test_mean=float(result.mean()), optimism=float(values[i]-result.mean()))


def read_rows(path):
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def best_per_group(rows, fields):
    groups = {}
    for r in rows:
        key = tuple(r[f] for f in fields)
        if key not in groups or float(r['test_mean']) > float(groups[key]['test_mean']):
            groups[key] = r
    return list(groups.values())


def vector(row):
    return np.array([float(row[f'w{i}']) for i in range(8)])


def vyber_median_jedneho_behu(rows):
    """Pravidlo šablony `vyber`: vybere konfiguraci s nejvyšším mediánem
    interního holdoutu `train_mean` a vrátí její mediánový běh (bez kontroly)."""
    skupiny = {}
    for r in rows:
        k = int(r['games_per_candidate'])
        if k > 0 and r['train_mean'] != '':
            skupiny.setdefault((r['method'], k), []).append(r)
    nej = max(skupiny.values(), key=lambda g: float(np.median([float(r['train_mean']) for r in g])))
    kandidati = sorted(nej, key=lambda r: float(r['train_mean']))
    return kandidati[(len(kandidati) - 1) // 2]


def finish(output, quick=False, seed=20261202, budget=1000):
    from reseni import kontrola, write_csv
    from rozsireni import spust_rozsireni
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    original = read_rows(output/'runs.csv')
    with np.load(output/'seeds.npz') as data:
        old = np.r_[data['train'].ravel(), data['test'].ravel()]
    # Oddělený prostor od prvních etap i hlavního experimentu; bez opakování.
    rng = np.random.default_rng(seed)
    if quick:
        runs,k,pop,shortlist,rv,nt,nsel,nfinal,ext_budget = 2,2,3,2,6,12,16,24,24
    elif budget == 1000:
        runs,k,pop,shortlist,rv,nt,nsel,nfinal,ext_budget = 10,20,10,5,40,200,300,1000,1000
    else:
        # Pro změněný rozpočet: celé generace a samostatná kontrola finalistů.
        if budget < 24:
            raise ValueError('Pro doplňující experiment je potřeba alespoň 24 her.')
        runs,pop,shortlist,nt,nsel,nfinal = 10, min(10,max(3,budget//40)), 2,200,300,1000
        rv=max(2,budget//(5*shortlist)); k=max(1,(budget-shortlist*rv)//(4*pop)); ext_budget=budget
    search_budget=ext_budget-shortlist*rv
    generations=int(np.ceil((search_budget//k)/pop))
    block_size=generations*k+rv+nt
    seq=rng.choice(2**32,size=runs*block_size+nsel+nfinal,replace=False)+2**33
    check_disjoint(old,seq)
    rows=[]
    for i in range(runs):
        s=seq[i*block_size:(i+1)*block_size]
        blocks=s[:generations*k].reshape(generations,k)
        rerank=s[generations*k:generations*k+rv]; test=s[-nt:]
        for changing in (False,True):
            w,stat=one_run(blocks,rerank,test,ext_budget,pop,shortlist,[seed,i],changing)
            row=dict(run=i+1,variant='menici' if changing else 'pevne',**stat,**{f'w{j}':v for j,v in enumerate(w)})
            rows.append(row)
            print(f'Doplňkový běh {i+1}/{runs} {row["variant"]}: test {row["test_mean"]:.2f}',flush=True)
        write_csv(output/'seed_experiment.csv',rows)
    variants=['pevne','menici']; sums=[]
    for name in variants:
        group=[r for r in rows if r['variant']==name]
        a=np.array([r['test_mean'] for r in group]); b=np.array([r['optimism'] for r in group]);
        sums.append(dict(variant=name,mean=a.mean(),median=np.median(a),q1=np.quantile(a,.25),q3=np.quantile(a,.75),sd=a.std(ddof=1),optimism_median=np.median(b)))
    write_csv(output/'seed_summary.csv',sums)
    fig,ax=plt.subplots(figsize=(6,4)); ax.boxplot([[r['test_mean'] for r in rows if r['variant']==v] for v in variants]); ax.set_xticks([1,2],['Pevné seedy','Měnící se seedy']); ax.set_ylabel('Průměr řad na nových hrách'); ax.grid(axis='y',alpha=.3); fig.tight_layout(); fig.savefig(output/'seed_experiment.png',dpi=150); plt.close(fig)
    selection=seq[-(nsel+nfinal):-nfinal]; final=seq[-nfinal:]; seen=np.r_[old,seq[:runs*block_size]]
    candidates=[]
    for r in best_per_group([r for r in original if int(r['games_per_candidate'])>0],['method','games_per_candidate']):
        candidates.append((f'{r["method"]}, k={r["games_per_candidate"]}, běh {r["run"]}',vector(r)))
    for r in best_per_group(rows,['variant']):
        candidates.append((f'CMA-ES, {r["variant"]}, běh {r["run"]}',vector(r)))
    # Výběrová sada je společná pro všechny finalisty, finální sada se nepoužije k výběru.
    rank=[]
    for name,w in candidates:
        scores=test_scores(w,seen,selection)
        rank.append(dict(name=name,selection_mean=float(scores.mean()),**{f'w{i}':x for i,x in enumerate(w)}))
    rank.sort(key=lambda r:r['selection_mean'],reverse=True)
    write_csv(output/'final_selection.csv',rank)
    median_row = vyber_median_jedneho_behu(original)
    w = vector(median_row)
    selected_name = f"{median_row['method']}, k={median_row['games_per_candidate']}, běh {median_row['run']} (medián dle holdoutu)"
    final_rows=[]; raw=[]
    for name,weights in [('Vlastní vybrané váhy',w),('Dellacherie',DELLACHERIE),('BCTS',BCTS)]:
        scores=test_scores(weights,np.r_[seen,selection],final)
        mean=float(scores.mean()); sd=float(scores.std(ddof=1)); se=sd/np.sqrt(nfinal)
        lower=max(0.,mean-1.645*se)
        pred_100=max(0.,mean-1.645*sd*np.sqrt(1.0/nfinal+1.0/100.0))
        final_rows.append(dict(name=name,n=nfinal,mean=mean,sd=sd,se=se,lower95_normal=lower,pred95_100games=pred_100,estimate=int(np.floor(lower))))
        raw.extend(dict(name=name,seed=int(s),lines=int(x)) for s,x in zip(final,scores))
    write_csv(output/'final_results.csv',final_rows); write_csv(output/'final_games.csv',raw)
    np.savez(output/'final_seeds.npz',extension=seq[:runs*block_size].reshape(runs,block_size),selection=selection,final=final,master_seed=seed)
    result=dict(selected=selected_name,weights=w.tolist(),holdout_mean=float(median_row['train_mean']),
                best_multirun_name=rank[0]['name'],best_multirun_selection_mean=rank[0]['selection_mean'],**final_rows[0])
    (output/'poradatel.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    k_info = kontrola(w, n_her=20 if quick else 500)
    (output/'reseni.json').write_text(json.dumps(dict(
        reseni=w.tolist(), metoda=median_row['method'], beh=int(median_row['run']),
        games_per_candidate=int(median_row['games_per_candidate']), rozpocet=budget,
        kontrola=k_info, slib_lcb95=final_rows[0]['lower95_normal'], slib_predikce_100=final_rows[0]['pred95_100games'],
    ), ensure_ascii=False, indent=2), encoding='utf-8')
    spust_rozsireni(w, np.r_[seen, selection], final, output, quick=quick)
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--output',type=Path,default=Path(__file__).parent/'vystupy'); p.add_argument('--quick',action='store_true'); p.add_argument('--budget',type=int,default=1000); args=p.parse_args(); finish(args.output,args.quick,budget=args.budget)


if __name__=='__main__': main()
