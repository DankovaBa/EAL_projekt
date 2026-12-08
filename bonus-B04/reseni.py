"""Deterministic exhaustive greedy solver for all B04 string-art targets."""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "vystupy"
MOTIFS = ("cajal", "hopper", "neuron")
SCALE = 4
CHECKPOINT = 100
TOL = 1e-12


def geometry(n: int, p: int, min_gap: int):
    c, r = (n - 1) / 2, n / 2 - 1
    theta = 2 * np.pi * np.arange(p) / p
    nails = np.c_[c + r * np.cos(theta), c + r * np.sin(theta)]
    chords = [(a, b) for a in range(p) for b in range(a + 1, p)
              if min(b - a, p - (b - a)) >= min_gap]
    return c, r, nails, chords


def make_sparse_coverage(chords, nails, n: int, alpha: float, scale: int, mask: np.ndarray):
    """Store each chord's block-averaged coverage in a compact CSR-like structure."""
    side = n // scale
    data_parts: list[np.ndarray] = []
    col_parts: list[np.ndarray] = []
    indptr = np.zeros(len(chords) + 1, dtype=np.int64)
    mask_flat = mask.ravel()
    active_index = np.full(mask_flat.size, -1, dtype=np.int32)
    active_index[mask_flat] = np.arange(int(mask_flat.sum()), dtype=np.int32)
    for j, (a, b) in enumerate(chords):
        q, r = nails[a], nails[b]
        length = float(np.hypot(*(r - q)))
        count = int(length / .25) + 1
        t = np.linspace(0, 1, count)
        x = np.rint(q[0] + t * (r[0] - q[0])).astype(np.int32).clip(0, n - 1)
        y = np.rint(q[1] + t * (r[1] - q[1])).astype(np.int32).clip(0, n - 1)

        # Match the source rasterizer: sum traveled length per fine pixel, cap at 1,
        # multiply by alpha, then average the resulting coverage in each 4x4 block.
        fine, inverse = np.unique(y * n + x, return_inverse=True)
        travelled = np.bincount(inverse, weights=np.full(count, length / count), minlength=fine.size)
        fine_y, fine_x = fine // n, fine % n
        coarse = (fine_y // scale) * side + fine_x // scale
        unique_coarse, coarse_inverse = np.unique(coarse, return_inverse=True)
        values = np.bincount(coarse_inverse,
                             weights=alpha * np.minimum(travelled, 1.0) / (scale * scale),
                             minlength=unique_coarse.size)
        keep = mask_flat[unique_coarse]
        cols = active_index[unique_coarse[keep]]
        vals = values[keep].astype(np.float32, copy=False)
        col_parts.append(cols)
        data_parts.append(vals)
        indptr[j + 1] = indptr[j] + cols.size
    return np.concatenate(data_parts), np.concatenate(col_parts), indptr


def render_full(ids, chords, nails, n: int, alpha: float) -> np.ndarray:
    light = np.ones((n, n), dtype=np.float32)
    for idx in ids:
        a, b = chords[int(idx)]
        q, r = nails[a], nails[b]
        length = float(np.hypot(*(r - q)))
        count = int(length / .25) + 1
        t = np.linspace(0, 1, count)
        x = np.rint(q[0] + t * (r[0] - q[0])).astype(np.int32).clip(0, n - 1)
        y = np.rint(q[1] + t * (r[1] - q[1])).astype(np.int32).clip(0, n - 1)
        coverage = np.zeros((n, n), dtype=np.float32)
        np.add.at(coverage, (y, x), length / count)
        light *= 1 - alpha * np.minimum(coverage, 1.0)
    return 1 - light


def gaussian_blur(image: np.ndarray, sigma: float) -> np.ndarray:
    kernel = np.exp(-.5 * (np.arange(-4, 5) / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(image, 4, mode="symmetric")
    padded = np.apply_along_axis(np.convolve, 0, padded, kernel, "same")
    padded = np.apply_along_axis(np.convolve, 1, padded, kernel, "same")
    return padded[4:-4, 4:-4]


def image_from_darkness(darkness: np.ndarray) -> Image.Image:
    return Image.fromarray(np.uint8(np.clip((1 - darkness) * 255, 0, 255)), mode="L")


def gif_frame(darkness: np.ndarray, label: str) -> Image.Image:
    frame = Image.new("RGB", (224, 224), "white")
    art = image_from_darkness(darkness).resize((192, 192), Image.Resampling.LANCZOS).convert("RGB")
    frame.paste(art, (16, 26))
    draw = ImageDraw.Draw(frame)
    box = draw.textbbox((0, 0), label)
    draw.text((224 - (box[2] - box[0]) - 7, 6), label, fill="black")
    return frame.convert("P", palette=Image.Palette.ADAPTIVE)


def exact_mae(image: np.ndarray, blurred_target: np.ndarray, mask: np.ndarray) -> float:
    return float(np.abs(gaussian_blur(image, SIGMA) - blurred_target)[mask].mean())


SIGMA = 1.0


def solve_one(motif: str, par: dict) -> dict:
    started = time.perf_counter()
    n, p = par["N_px"], par["pocet_hrebiku"]
    alpha, kmax = par["kryti_nite_alfa"], par["K_max_niti"]
    c, radius, nails, chords = geometry(n, p, par["min_rozestup_hrebiku"])

    target_hi = 1 - np.asarray(Image.open(DATA_DIR / f"cil-{motif}.png").convert("L"), np.float32) / 255
    side = n // SCALE
    target_coarse = target_hi.reshape(side, SCALE, side, SCALE).mean(axis=(1, 3))
    yy, xx = np.mgrid[:side, :side]
    coarse_mask = ((xx + .5) * SCALE - c) ** 2 + ((yy + .5) * SCALE - c) ** 2 <= radius ** 2
    target_vec = target_coarse[coarse_mask].astype(np.float64)
    yy_hi, xx_hi = np.mgrid[:n, :n]
    full_mask = (xx_hi - c) ** 2 + (yy_hi - c) ** 2 <= radius ** 2
    blurred_target = gaussian_blur(target_hi, SIGMA)

    print(f"[{motif}] rasterizujem {len(chords):,} tetiv...", flush=True)
    data, cols, indptr = make_sparse_coverage(chords, nails, n, alpha, SCALE, coarse_mask)
    row_ids = np.repeat(np.arange(len(chords), dtype=np.int32), np.diff(indptr))
    print(f"[{motif}] krytie: {data.size:,} nenulovych prvkov; hladam uplnym greedy vyberom...", flush=True)

    light = np.ones(target_vec.size, dtype=np.float64)
    current_error = float(np.abs(target_vec).mean())
    selected: list[int] = []
    used = np.zeros(len(chords), dtype=bool)
    stages: list[tuple[int, list[int]]] = [(0, [])]
    coarse_curve = [current_error]
    stop_reason = "dosiahnuty limit K"

    while len(selected) < kmax:
        error = (1.0 - light) - target_vec
        delta_dark = light[cols].astype(np.float64) * data
        change = np.abs(error[cols] + delta_dark) - np.abs(error[cols])
        marginal_sum = np.bincount(row_ids, weights=change, minlength=len(chords))
        candidate_errors = current_error + marginal_sum / target_vec.size
        candidate_errors[used] = np.inf
        winner = int(np.argmin(candidate_errors))
        best_error = float(candidate_errors[winner])
        if not np.isfinite(best_error) or best_error >= current_error - TOL:
            stop_reason = "zastaveno: zadna nepouzita tetiva nezlepsi coarse MAE"
            break

        start, end = int(indptr[winner]), int(indptr[winner + 1])
        light[cols[start:end]] *= 1.0 - data[start:end]
        current_error = best_error
        selected.append(winner)
        used[winner] = True
        coarse_curve.append(current_error)
        count = len(selected)
        if count % CHECKPOINT == 0:
            image = render_full(selected, chords, nails, n, alpha)
            score = exact_mae(image, blurred_target, full_mask)
            stages.append((count, selected.copy()))
            print(f"[{motif}] nite={count:4d}, coarse MAE={current_error:.5f}, blurred MAE={score:.5f}", flush=True)
        if count == kmax:
            stop_reason = "dosiahnuty limit K"

    if stages[-1][0] != len(selected):
        stages.append((len(selected), selected.copy()))

    final_render = render_full(selected, chords, nails, n, alpha)
    final_error = exact_mae(final_render, blurred_target, full_mask)
    final_png = OUT_DIR / f"{motif}_vysledek.png"
    image_from_darkness(final_render).save(final_png)

    # ukaz_start.py's random baseline: exactly K chords, seed=0.
    baseline_rng = np.random.default_rng(0)
    random_ids = baseline_rng.choice(len(chords), size=kmax, replace=False)
    random_error = exact_mae(render_full(random_ids, chords, nails, n, alpha), blurred_target, full_mask)
    blank_error = exact_mae(np.zeros((n, n), dtype=np.float32), blurred_target, full_mask)

    gif_frames = [gif_frame(final_render, f"Vysledek | Nite: {len(selected)}")]
    for count, ids in stages:
        image = render_full(ids, chords, nails, n, alpha) if count else np.zeros((n, n), np.float32)
        gif_frames.append(gif_frame(image, f"Nite: {count}"))
    gif_frames[-1] = gif_frame(final_render, f"Vysledek | Nite: {len(selected)}")
    gif_frames[0].save(OUT_DIR / f"{motif}_prubeh.gif", save_all=True,
                       append_images=gif_frames[1:], duration=[2500] + [450] * (len(gif_frames) - 1),
                       loop=0, optimize=True)

    exact_curve = [(0, blank_error)]
    for count, ids in stages[1:]:
        exact_curve.append((count, exact_mae(render_full(ids, chords, nails, n, alpha), blurred_target, full_mask)))

    with (OUT_DIR / f"{motif}_tetivy.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(("poradi", "hrebi_zacatek", "hrebi_konec"))
        for order, idx in enumerate(selected, 1):
            a, b = chords[idx]
            writer.writerow((order, a, b))
    result = {
        "motiv": motif, "pocet_niti": len(selected), "K_max": kmax,
        "mae_prazdne": blank_error, "mae_nahodne_K": random_error, "mae_vysledek": final_error,
        "mae_coarse_konec": current_error, "pocet_tetiv": len(chords),
        "nenulova_kryti": int(data.size), "zastaveni": stop_reason,
        "seed_random_baseline": 0, "cas_s": time.perf_counter() - started,
        "krivka_mae": [[count, score] for count, score in exact_curve]
    }
    (OUT_DIR / f"{motif}_metriky.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[{motif}] HOTOVO: nite={len(selected)}, MAE={final_error:.5f}, random={random_error:.5f}; {stop_reason}", flush=True)
    return result


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    par = json.loads((DATA_DIR / "parametry.json").read_text(encoding="utf-8"))
    all_results = [solve_one(m, par) for m in MOTIFS]
    with (OUT_DIR / "porovnani.csv").open("w", newline="", encoding="utf-8") as f:
        columns = ("motiv", "pocet_niti", "mae_prazdne", "mae_nahodne_K", "mae_vysledek", "zastaveni", "cas_s")
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for item in all_results:
            writer.writerow({key: item[key] for key in columns})

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    for ax, item in zip(axes, all_results):
        curve = item["krivka_mae"]
        ax.plot([x for x, _ in curve], [y for _, y in curve], marker="o", ms=3,
                color="#176b87", label="uplny greedy vyber")
        ax.axhline(item["mae_nahodne_K"], color="#c65d3b", ls="--",
                   label=f"nahodnych {item['K_max']}: {item['mae_nahodne_K']:.3f}")
        ax.axhline(item["mae_prazdne"], color="#777", ls=":", label=f"prazdne: {item['mae_prazdne']:.3f}")
        ax.set(title=item["motiv"].capitalize(), xlabel="Pocet niti")
        ax.grid(alpha=.22); ax.legend(fontsize=8)
    axes[0].set_ylabel("MAE po rozmazani sigma=1 px")
    fig.suptitle("Deterministicky hladovy vyber – plne prehladanie tětiv")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "optimalizace_srovnani.png", dpi=160)
    plt.close(fig)
    (OUT_DIR / "souhrn.json").write_text(json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8")
    # Include the LP relaxation experiment in the documented one-command run.
    from lp_relaxace import run_lp_experiment
    run_lp_experiment(par)
    print(f"\nVsechny vystupy: {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
