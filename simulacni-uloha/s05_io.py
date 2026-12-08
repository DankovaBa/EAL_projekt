"""Rozhraní šablony, ukládání a nezávislá kontrola S05."""
import csv
import json
from pathlib import Path
import numpy as np
from evaluation import SIGNS

ZDE = Path(__file__).resolve().parent
VYSTUPY = ZDE / 'vystupy'
RESENI = VYSTUPY / 'reseni.json'
ROZPOCET = 1000
TOL = 1e-9


def write_csv(path, rows):
    with Path(path).open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def nacti_simulator():
    import simulator
    return simulator


def poruseni(x):
    try:
        w = np.asarray(x, dtype=float)
    except (ValueError, TypeError, OverflowError):
        return float('inf')
    if w.shape != (8,) or not np.isfinite(w).all():
        return float('inf')
    sizes = w * SIGNS
    with np.errstate(over='ignore'):
        return float(max(0., -sizes.min(), abs(sizes.sum() - 1.)))


def kontrolni_seedy():
    """Pevná finální sada původního plného experimentu, nezávislá na vahách."""
    return np.random.default_rng(20261202).choice(2**32, size=4500, replace=False)[-1000:] + 2**33


def kontrola(x, sim=None, seedy=None):
    """Konvence šablony: záporný průměr řad, menší hodnota je lepší."""
    violation = poruseni(x)
    if violation > TOL:
        return dict(hodnota=float('inf'), poruseni=violation)
    if sim is None:
        sim = nacti_simulator()
    seeds = kontrolni_seedy() if seedy is None else np.asarray(seedy)
    scores = np.concatenate([sim.hraj(x, seeds[i:i+50])['rady'] for i in range(0,len(seeds),50)])
    return dict(hodnota=-float(scores.mean()), poruseni=violation,
                prumer_rad=float(scores.mean()), n=len(scores))


def vyber(behy):
    """Vybere mediánový běh konfigurace s nejvyšším mediánem interního holdoutu."""
    groups = {}
    for row in behy:
        k = int(row['games_per_candidate'])
        if k > 0 and row['train_mean'] != '':
            groups.setdefault((row['method'], k), []).append(row)
    if not groups:
        raise ValueError('Chybí skóre optimalizačních běhů.')
    best = max(groups.values(), key=lambda group: np.median([float(row['train_mean']) for row in group]))
    ranked = sorted(best, key=lambda row: (float(row['train_mean']), int(row['run'])))
    return ranked[(len(ranked) - 1) // 2]


def vector(row):
    return np.array([float(row[f'w{i}']) for i in range(8)])


def _json_value(x):
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, np.generic): return x.item()
    if isinstance(x, dict): return {k:_json_value(v) for k,v in x.items()}
    if isinstance(x, (tuple,list)): return [_json_value(v) for v in x]
    return x


def uloz(x, cesta, sim, **info):
    record = dict(reseni=_json_value(x), **_json_value(info))
    Path(cesta).write_text(json.dumps(record,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def nacti(cesta, sim=None):
    record=json.loads(Path(cesta).read_text(encoding='utf-8'))
    return record.pop('reseni'), record


def read_rows(path):
    with Path(path).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def write_souhrn(output, rows):
    groups={}
    for r in rows:
        groups.setdefault((r['method'],int(r['games_per_candidate'])),[]).append(r)
    result=[]
    for (m,k), group in groups.items():
        test=np.array([float(r['test_mean']) for r in group])
        q1,med,q3=np.quantile(-test,[.25,.5,.75])
        train=[-float(r['train_mean']) for r in group if r['train_mean']!='']
        ok=sum(poruseni(vector(r))<=TOL for r in group) if k else len(group)
        result.append(dict(metoda=m,her_na_kandidata=k,behu=len(group),pripustnych=ok,
                           kontrola_median=med,kontrola_q1=q1,kontrola_q3=q3,
                           ucel_median=np.median(train) if train else '',
                           test_median_rad=-med,test_q1_rad=-q3,test_q3_rad=-q1))
    write_csv(Path(output)/'souhrn.csv',result)


def uloz_vybrane(output, selected, result):
    w=vector(selected)
    uloz(w,Path(output)/'reseni.json',nacti_simulator(),metoda=selected['method'],
         seed=int(selected['run'])-1,beh=int(selected['run']),
         her_na_kandidata=int(selected['games_per_candidate']),
         rozpocet=int(selected['games_used']),ucel=-float(selected['train_mean']),
         kontrola=dict(hodnota=-result['mean'],poruseni=poruseni(w),prumer_rad=result['mean'],n=result['n']),
         odhad=result['estimate'])


def export_existing(output):
    """Doplní formát ze stávajících výsledků; test je nezávisle přepočítá."""
    output=Path(output)
    rows=read_rows(output/'runs.csv')
    selected=vyber(rows); w=vector(selected)
    result=json.loads((output/'poradatel.json').read_text(encoding='utf-8'))
    if not np.array_equal(w,np.array(result['weights'])):
        raise ValueError('Uložené finální váhy neodpovídají pravidlu vyber; spusťte --finish-only.')
    with np.load(output/'final_seeds.npz') as data:
        if not np.array_equal(data['final'],kontrolni_seedy()):
            raise ValueError('Uložené finální seedy neodpovídají standardní kontrolní sadě.')
    write_souhrn(output,rows)
    uloz_vybrane(output,selected,result)
    from s05_plots import individual_convergence
    individual_convergence(read_rows(output/'history.csv'),output)
    print('Doplněno reseni.json, souhrn.csv a graf jednotlivých běhů (bez nových her).')
