"""Třetí etapa S05: Random Search, CEM, CMA-ES a referenční váhy."""
import argparse
import csv
from pathlib import Path
import numpy as np
from evaluation import BCTS, DELLACHERIE, Evaluator, make_seeds, test_scores
from random_search import random_search
from cem import cem
from cma_es import cma_es


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--budget', type=int, default=1000)
    parser.add_argument('--games', type=int, default=10, help='Her na kandidáta')
    parser.add_argument('--test-games', type=int, default=200)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--output', type=Path, default=None)
    args = parser.parse_args()
    if args.quick:
        args.budget, args.games, args.test_games = 24, 3, 20
    if args.output is None:
        args.output = Path(__file__).parent / ('vystupy_quick' if args.quick else 'vystupy')
    if not 1 <= args.games <= args.budget <= 1000 or args.test_games < 2:
        parser.error('Vyžaduji 1 <= games <= budget <= 1000 a test-games >= 2.')
    seeds_rng, optimizer_rng = np.random.SeedSequence(args.seed).spawn(2)
    train, test = make_seeds(seeds_rng, args.games, args.test_games)
    results = []
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez(args.output / 'seeds.npz', train=train, test=test)
    with (args.output / 'history.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['method', 'games_used', 'candidate_mean', 'best_mean'])
        for name, method in [('Random Search', random_search), ('CEM', cem), ('CMA-ES', cma_es)]:
            evaluator = Evaluator(train, args.budget)
            weights, train_score, history = method(evaluator, np.random.default_rng(optimizer_rng))
            print(f'\n{name}:')
            print(f'Rozpočet: {evaluator.used}/{evaluator.budget} her; kandidátů: {len(history)}')
            print('Nejlepší váhy:', weights)
            print(f'Optimalizační průměr: {train_score:.2f}')
            writer.writerows((name, *row) for row in history)
            results.append((name, weights, train_score))
    results.extend([('Dellacherie', DELLACHERIE, ''), ('BCTS', BCTS, '')])
    rows = []
    with (args.output / 'test_games.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['method', 'seed', 'lines'])
        for name, w, train_score in results:
            scores = test_scores(w, train, test)
            mean = float(scores.mean())
            std = float(scores.std(ddof=1))
            sem = std / np.sqrt(len(scores))
            print(f'{name:15s} test: {mean:7.2f}; SD: {std:6.2f}; SE: {sem:6.2f}')
            rows.append([name, train_score, mean,
                         np.median(scores), std, sem, *np.quantile(scores, [0.25, 0.75]), *w])
            writer.writerows((name, int(s), int(r)) for s, r in zip(test, scores))
    with (args.output / 'summary.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['method', 'train_mean', 'test_mean', 'test_median', 'test_sd',
                         'test_se', 'test_q1', 'test_q3', *[f'w{i}' for i in range(8)]])
        writer.writerows(rows)


if __name__ == '__main__':
    main()
