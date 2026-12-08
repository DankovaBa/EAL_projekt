"""Rozšíření pro úlohu S05: společné hry, méně rysů (ablace), jiná deska a GIF animace."""
import numpy as np
from PIL import Image, ImageDraw
from scipy import stats

from evaluation import BCTS, DELLACHERIE, SIGNS, test_scores, to_simplex
from simulator import hraj

NAZVY_RYSU = [
    'vyska_dopadu',
    'erodovane',
    'prechody_radku',
    'prechody_sloupcu',
    'diry',
    'studny',
    'hloubka_der',
    'radky_s_dirami',
]


def analyza_spolecnych_her(w_vlastni, final_seeds, seen_seeds, output):
    """Porovná přesnost srovnání na společných hrách (CRN) vs. nezávislých hrách."""
    from reseni import write_csv

    n = len(final_seeds)
    half = n // 2
    scores_our = test_scores(w_vlastni, seen_seeds, final_seeds).astype(float)
    rows = []
    for ref_name, w_ref in [('BCTS', BCTS), ('Dellacherie', DELLACHERIE)]:
        scores_ref = test_scores(w_ref, seen_seeds, final_seeds).astype(float)
        diff = scores_our - scores_ref
        sd_diff = float(diff.std(ddof=1)) if n > 1 else 0.0
        se_paired = sd_diff / np.sqrt(n)
        t_crit = float(stats.t.ppf(0.975, df=max(1, n - 1)))
        _, p_paired = stats.ttest_rel(scores_our, scores_ref) if n > 1 else (0.0, 1.0)

        # Férové srovnání při stejném počtu N her na strategii (analytické nepárové SE)
        # a empiricky na disjunktních polovinách (half vs. half).
        se_unpaired_equal_n = (
            float(np.sqrt(scores_our.var(ddof=1) / n + scores_ref.var(ddof=1) / n)) if n > 1 else 0.0
        )
        se_reduction_pct = (
            float(100.0 * (1.0 - se_paired / se_unpaired_equal_n)) if se_unpaired_equal_n > 0 else 0.0
        )
        corr_scores = float(np.corrcoef(scores_our, scores_ref)[0, 1]) if n > 1 else 0.0
        se_paired_half = float(diff[:half].std(ddof=1) / np.sqrt(half)) if half > 1 else 0.0

        # Nezávislé hry (disjunktní poloviny sady, aby šlo o nepárový dvouvýběrový test)
        a_ind = scores_our[:half]
        b_ind = scores_ref[half:]
        diff_ind = float(a_ind.mean() - b_ind.mean())
        se_unpaired = float(np.sqrt(a_ind.var(ddof=1) / len(a_ind) + b_ind.var(ddof=1) / len(b_ind))) if half > 1 else 0.0
        _, p_unpaired = stats.ttest_ind(a_ind, b_ind, equal_var=False) if half > 1 else (0.0, 1.0)

        rows.append(dict(
            reference=ref_name,
            n_shared=n,
            paired_diff=float(diff.mean()),
            paired_se=se_paired,
            paired_ci95_low=float(diff.mean() - t_crit * se_paired),
            paired_ci95_high=float(diff.mean() + t_crit * se_paired),
            paired_p=float(p_paired),
            unpaired_se_equal_n=se_unpaired_equal_n,
            se_reduction_pct=se_reduction_pct,
            corr_scores=corr_scores,
            paired_half_se=se_paired_half,
            n_unpaired_each=half,
            unpaired_diff=diff_ind,
            unpaired_se=se_unpaired,
            unpaired_p=float(p_unpaired),
            sd_paired_diff=sd_diff,
            n_needed_delta10=int(np.ceil(((1.96 + 0.8416) * sd_diff / 10.0) ** 2)) if sd_diff > 0 else 0,
            n_needed_delta20=int(np.ceil(((1.96 + 0.8416) * sd_diff / 20.0) ** 2)) if sd_diff > 0 else 0,
        ))
    write_csv(output / 'spolecne_hry.csv', rows)
    return rows


def analyza_ablace_rysu(w_vlastni, seen_seeds, test_seeds, output):
    """Méně rysů: nulování jednotlivých vah i podmnožin na jednoduchém simplexu."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from reseni import write_csv

    base_scores = test_scores(w_vlastni, seen_seeds, test_seeds).astype(float)
    base_mean = float(base_scores.mean())
    base_se = float(base_scores.std(ddof=1) / np.sqrt(len(base_scores)))
    rows = [dict(varianta='plny_model_8_rysu', vynechano='žádný', pocet_rysu=8,
                 mean=base_mean, se=base_se, delta_vs_full=0.0)]

    u_base = np.abs(w_vlastni)
    propad = []
    for idx, nazev in enumerate(NAZVY_RYSU):
        u_abl = u_base.copy()
        u_abl[idx] = 0.0
        w_abl = to_simplex(u_abl) * SIGNS
        sc = test_scores(w_abl, seen_seeds, test_seeds).astype(float)
        m = float(sc.mean())
        se = float(sc.std(ddof=1) / np.sqrt(len(sc)))
        delta = m - base_mean
        propad.append((idx, nazev, delta))
        rows.append(dict(varianta=f'bez_{nazev}', vynechano=nazev, pocet_rysu=7,
                         mean=m, se=se, delta_vs_full=delta))

    # Podmnožiny: ponecháme 6 resp. 4 nejdůležitější rysy (podle propadu po ablaci)
    serazeno = [idx for idx, _, _ in sorted(propad, key=lambda t: t[2])]
    for top_k in (6, 4):
        ponechat = set(serazeno[:top_k])
        u_sub = np.array([u_base[i] if i in ponechat else 0.0 for i in range(8)])
        w_sub = to_simplex(u_sub) * SIGNS
        sc = test_scores(w_sub, seen_seeds, test_seeds).astype(float)
        m = float(sc.mean())
        se = float(sc.std(ddof=1) / np.sqrt(len(sc)))
        vynechane = ', '.join(NAZVY_RYSU[i] for i in range(8) if i not in ponechat)
        rows.append(dict(varianta=f'jen_top_{top_k}_rysu', vynechano=vynechane, pocet_rysu=top_k,
                         mean=m, se=se, delta_vs_full=m - base_mean))

    write_csv(output / 'ablace_rysu.csv', rows)

    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    single = [r for r in rows if r['pocet_rysu'] == 7]
    labels = [r['vynechano'] for r in single]
    deltas = [r['delta_vs_full'] for r in single]
    cols = ['#d62728' if d < -10 else '#ff7f0e' if d < -1 else '#2ca02c' for d in deltas]
    ax.barh(np.arange(len(labels)), deltas, color=cols, alpha=0.85)
    ax.axvline(0.0, color='black', linewidth=1)
    ax.set_yticks(np.arange(len(labels)), labels)
    ax.invert_yaxis()
    ax.set(xlabel='Změna průměru smazaných řad po vynulování rysu',
           title='Ablace jednotlivých rysů (renormalizace na simplex ze 7 rysů)')
    ax.grid(axis='x', alpha=0.3)
    fig.tight_layout()
    fig.savefig(output / 'ablace_rysu.png', dpi=150)
    plt.close(fig)
    return rows


def analyza_jine_desky(w_vlastni, seen_seeds, test_seeds, output):
    """Přenositelnost vah naučených na 6×12 na užší (5×12), vyšší (6×16) a větší (8×16) desku."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from reseni import write_csv

    desky = [('5×12 (užší)', 5, 12), ('6×12 (základní)', 6, 12), ('6×16 (vyšší)', 6, 16), ('8×16 (větší)', 8, 16)]
    modely = [('Vlastní váhy', w_vlastni), ('BCTS', BCTS), ('Dellacherie', DELLACHERIE)]
    rows = []
    for label, w_board, h_board in desky:
        for m_name, w in modely:
            sc = test_scores(w, seen_seeds, test_seeds, sirka=w_board, vyska=h_board).astype(float)
            rows.append(dict(
                deska=label,
                sirka=w_board,
                vyska=h_board,
                model=m_name,
                n=len(sc),
                mean=float(sc.mean()),
                se=float(sc.std(ddof=1) / np.sqrt(len(sc))),
                median=float(np.median(sc)),
            ))
    write_csv(output / 'jina_deska.csv', rows)

    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    x = np.arange(len(desky))
    width = 0.26
    for idx_m, (m_name, col) in enumerate([('Vlastní váhy', '#1f77b4'), ('BCTS', '#d62728'), ('Dellacherie', '#9467bd')]):
        means = [next(r['mean'] for r in rows if r['deska'] == d[0] and r['model'] == m_name) for d in desky]
        ses = [next(r['se'] for r in rows if r['deska'] == d[0] and r['model'] == m_name) for d in desky]
        ax.bar(x + (idx_m - 1) * width, means, width=width, yerr=ses, capsize=3, label=m_name, color=col, alpha=0.85)
    ax.set_xticks(x, [d[0] for d in desky])
    ax.set(ylabel='Průměr smazaných řad', title='Přenos vah z desky 6×12 na jiné rozměry desky')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(output / 'jina_deska.png', dpi=150)
    plt.close(fig)
    return rows


def _vykresli_gif(weights, seed, cesta, titulek, sirka=6, vyska=12, max_snimku=130):
    """Vygeneruje animovaný GIF jedné hry Tetrisu ze záznamu simulátoru."""
    out = hraj(weights, [int(seed)], sirka=sirka, vyska=vyska, zaznam=True)
    desky = out['desky']
    rady_prubeh = out['rady_prubeh']
    celkem_dilku = len(desky)
    if celkem_dilku == 0:
        return 0, 0

    krok = max(1, int(np.ceil(celkem_dilku / max_snimku)))
    indexy = list(range(0, celkem_dilku, krok))
    if indexy[-1] != celkem_dilku - 1:
        indexy.append(celkem_dilku - 1)

    cell = 22
    pad = 10
    header_h = 34
    img_w = sirka * cell + 2 * pad
    img_h = vyska * cell + header_h + pad

    snimky = []
    for idx in indexy:
        img = Image.new('RGB', (img_w, img_h), (248, 249, 250))
        draw = ImageDraw.Draw(img)
        draw.text((pad, 8), f'{titulek}', fill=(20, 20, 20))
        draw.text((pad, 20), f'Dílek {idx + 1}/{celkem_dilku} | Řady: {rady_prubeh[idx]}', fill=(70, 70, 70))
        deska = desky[idx]
        for r in range(vyska):
            maska = int(deska[vyska - 1 - r])  # řádek 0 je dno desky
            y0 = header_h + r * cell
            for c in range(sirka):
                x0 = pad + c * cell
                plna = (maska >> c) & 1
                barva = (31, 119, 180) if plna else (232, 236, 240)
                draw.rectangle([x0 + 1, y0 + 1, x0 + cell - 2, y0 + cell - 2], fill=barva, outline=(205, 210, 215))
        draw.rectangle([pad, header_h, pad + sirka * cell - 1, header_h + vyska * cell - 1], outline=(50, 50, 50), width=2)
        snimky.append(img)

    # Na konci hry necháme poslední snímek déle svítit
    durations = [85] * (len(snimky) - 1) + [1200]
    snimky[0].save(
        cesta,
        save_all=True,
        append_images=snimky[1:],
        duration=durations,
        loop=0,
    )
    return celkem_dilku, int(out['rady'][0])


def vytvor_animace(w_vlastni, final_seeds, output):
    """Vybere nejlepší a nejkratší prohranou hru z finální sady a uloží je jako GIF."""
    out = hraj(w_vlastni, final_seeds)
    rady = out['rady']
    dilky = out['dilky']

    idx_best = int(np.argmax(rady))
    # Nejkratší prohraná hra (skončila před limitem 500 dílků)
    prohry = np.flatnonzero(dilky < 500)
    idx_loss = int(prohry[np.argmin(rady[prohry])]) if len(prohry) else int(np.argmin(rady))

    d_best, r_best = _vykresli_gif(w_vlastni, final_seeds[idx_best], output / 'animace_nejlepsi_hra.gif', 'Nejlepší hra')
    d_loss, r_loss = _vykresli_gif(w_vlastni, final_seeds[idx_loss], output / 'animace_prohrana_hra.gif', 'Prohraná hra')
    return {
        'best_seed': int(final_seeds[idx_best]),
        'best_pieces': d_best,
        'best_lines': r_best,
        'loss_seed': int(final_seeds[idx_loss]),
        'loss_pieces': d_loss,
        'loss_lines': r_loss,
    }


def spust_rozsireni(w_vlastni, seen_seeds, final_seeds, output, quick=False):
    """Spustí všechna čtyři rozšíření ze zadání S05."""
    n_ext = 20 if quick else min(500, len(final_seeds))
    ext_seeds = final_seeds[:n_ext]
    spolecne = analyza_spolecnych_her(w_vlastni, final_seeds, seen_seeds, output)
    ablace = analyza_ablace_rysu(w_vlastni, seen_seeds, ext_seeds, output)
    desky = analyza_jine_desky(w_vlastni, seen_seeds, ext_seeds, output)
    anim = vytvor_animace(w_vlastni, final_seeds, output)
    return {'spolecne_hry': spolecne, 'ablace': ablace, 'desky': desky, 'animace': anim}
