"""Společné vyhodnocování kandidátů a evidence her."""
import numpy as np
from simulator import hraj

DELLACHERIE = np.array([-1, 1, -1, -1, -4, -1, 0, 0], dtype=float)
BCTS = np.array([-12.63, 6.60, -9.22, -19.77, -13.08, -10.49, -1.61, -24.04])
SIGNS = np.array([-1.0, 1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0])


def to_simplex(u):
    """Promítne nezáporné velikosti vah na jednotkový simplex (L1 = 1, složky v [0, 1])."""
    arr = np.asarray(u, dtype=float)
    mat = np.atleast_2d(arr)
    clipped = np.clip(mat, 0.0, None)
    sums = clipped.sum(axis=1, keepdims=True)
    fallback = np.full_like(clipped, 1.0 / clipped.shape[1])
    normed = np.where(sums > 1e-12, clipped / np.where(sums > 1e-12, sums, 1.0), fallback)
    return normed[0] if arr.ndim == 1 else normed


def make_seeds(seed, train_count, test_count):
    """Dvě disjunktní sady bez opakování, reprodukovatelné z master seedu."""
    if train_count < 1 or test_count < 1:
        raise ValueError('Počty seedů musí být kladné.')
    rng = np.random.default_rng(seed)
    seeds = rng.choice(2**32, size=train_count + test_count, replace=False)
    return seeds[:train_count], seeds[train_count:]


def check_disjoint(train_seeds, test_seeds):
    if set(train_seeds) & set(test_seeds):
        raise ValueError('Testovací seedy se překrývají s optimalizačními.')


class Evaluator:
    def __init__(self, seeds, budget=1000, seed_blocks=None):
        self.seeds = np.asarray(seeds, dtype=np.int64)
        if self.seeds.ndim != 1 or len(self.seeds) == 0:
            raise ValueError('Je nutná neprázdná jednorozměrná sada seedů.')
        if not 1 <= budget <= 1000:
            raise ValueError('Rozpočet musí být v rozsahu 1 až 1000.')
        self.seed_blocks = None if seed_blocks is None else np.asarray(seed_blocks, dtype=np.int64)
        self.budget = budget
        self.used = 0
        self._block_idx = 0

    @property
    def remaining(self):
        return self.budget - self.used

    def evaluate(self, candidates, seeds_override=None):
        """Průměr řad každého kandidáta přes společnou sadu seedů."""
        candidates = np.atleast_2d(np.asarray(candidates, dtype=float))
        if candidates.ndim != 2 or candidates.shape[1] != 8 or not len(candidates) or not np.isfinite(candidates).all():
            raise ValueError('Očekávám neprázdnou matici konečných vah (N, 8).')
        if seeds_override is not None:
            cur_seeds = np.asarray(seeds_override, dtype=np.int64)
        elif self.seed_blocks is not None:
            cur_seeds = self.seed_blocks[self._block_idx % len(self.seed_blocks)]
            self._block_idx += 1
        else:
            cur_seeds = self.seeds
        n, k = len(candidates), len(cur_seeds)
        cost = n * k
        if cost > self.remaining:
            raise ValueError(f'Překročení rozpočtu: potřeba {cost}, zbývá {self.remaining}.')
        weights = np.repeat(candidates, k, axis=0)
        seeds = np.tile(cur_seeds, n)
        # Účtujeme každou spuštěnou hru, i když se seed opakuje.
        self.used += cost
        scores = hraj(weights, seeds)['rady'].reshape(n, k)
        return scores.mean(axis=1)


def test_scores(weights, train_seeds, test_seeds, batch_size=50, sirka=6, vyska=12):
    """Vyhodnocení na nových hrách, mimo optimalizační rozpočet."""
    check_disjoint(train_seeds, test_seeds)
    seeds = np.asarray(test_seeds)
    if len(seeds) == 0 or batch_size < 1:
        raise ValueError('Neplatná velikost testovací sady nebo dávky.')
    extra = {} if (sirka == 6 and vyska == 12) else {'sirka': sirka, 'vyska': vyska}
    return np.concatenate([hraj(weights, seeds[i:i+batch_size], **extra)['rady']
                           for i in range(0, len(seeds), batch_size)])
