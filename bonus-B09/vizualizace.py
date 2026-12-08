"""Vizualizace a tvorba animace pro úlohu B09 – Evoluce autíček."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from auticka import simuluj, teren, tvar


def nakresli_auto(
    ax: plt.Axes,
    genom: np.ndarray,
    x: float,
    y: float,
    uhel: float,
    barva: str = "#007f86",
    alpha: float = 0.85,
    kola_uhly: Sequence[float] | None = None,
    zorder: int = 3,
    loukote: bool = True,
) -> None:
    """Nakreslí karoserii, kola a případně natočení loukotí pro jasný pohyb kol."""
    obrys, osy, polomery = tvar(genom)
    c, s = float(np.cos(uhel)), float(np.sin(uhel))
    R = np.array([[c, -s], [s, c]])
    obrys_w = obrys @ R.T + np.array([x, y])
    osy_w = osy @ R.T + np.array([x, y])

    ax.fill(
        obrys_w[:, 0],
        obrys_w[:, 1],
        fc=barva,
        ec="#1c1c1e" if alpha > 0.5 else barva,
        lw=1.4 if alpha > 0.5 else 0.8,
        alpha=alpha,
        zorder=zorder,
    )
    for k, ((cx, cy), r) in enumerate(zip(osy_w, polomery)):
        kolo_patch = plt.Circle(
            (cx, cy),
            float(r),
            fc="#2b2b2e",
            ec="#111111",
            lw=1.1 if alpha > 0.5 else 0.6,
            alpha=min(0.92, alpha + 0.1) if alpha > 0.5 else alpha * 0.9,
            zorder=zorder + 1,
        )
        ax.add_patch(kolo_patch)
        if loukote and alpha > 0.5:
            theta = float(kola_uhly[k]) if kola_uhly is not None else uhel
            dx = float(r) * 0.88 * np.cos(theta)
            dy = float(r) * 0.88 * np.sin(theta)
            ax.plot(
                [cx - dx, cx + dx],
                [cy - dy, cy + dy],
                color="#f4f4f6",
                lw=1.4,
                alpha=0.9,
                zorder=zorder + 2,
            )
            ax.plot(
                [cx - dy * 0.6, cx + dy * 0.6],
                [cy + dx * 0.6, cy - dx * 0.6],
                color="#f4f4f6",
                lw=1.0,
                alpha=0.7,
                zorder=zorder + 2,
            )
            ax.plot(cx, cy, "o", color="#f8c630", ms=2.8, zorder=zorder + 3)


def _fig_na_pil(fig: plt.Figure) -> Image.Image:
    """Převede Matplotlib obrázek na RGB PIL.Image."""
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(h, w, 4)
    return Image.fromarray(buf[:, :, :3], mode="RGB")


def _nakresli_krivek_panel(
    ax: plt.Axes,
    generace: list[dict],
    aktivni_gen: int | None = None,
    nejlepsi_start_d: float | None = None,
) -> None:
    """Vykreslí spodní panel s vývojem nejlepší a mediánové vzdálenosti po generacích."""
    gens = np.array([g["gen"] + 1 for g in generace], dtype=float)
    best_so_far = np.array([g["nejlepsi_d"] for g in generace], dtype=float)
    medians = np.array([g["median_d"] for g in generace], dtype=float)
    q25 = np.array([np.percentile(g["vzdalenosti"], 25) for g in generace], dtype=float)
    q75 = np.array([np.percentile(g["vzdalenosti"], 75) for g in generace], dtype=float)

    ax.fill_between(gens, q25, q75, color="#007f86", alpha=0.14, label="IQR populace")
    ax.plot(gens, medians, color="#5c5c66", lw=1.5, ls="--", label="Medián generace")
    ax.plot(gens, best_so_far, color="#007f86", lw=2.4, label="Nejlepší dosud")

    if nejlepsi_start_d is not None:
        ax.axhline(
            nejlepsi_start_d,
            color="#c73e1d",
            lw=1.3,
            ls=":",
            label=f"Start max ({nejlepsi_start_d:.1f} m)",
        )

    if aktivni_gen is not None:
        g_num = aktivni_gen + 1
        ax.axvline(g_num, color="#c73e1d", lw=1.8, alpha=0.85)
        ax.plot(
            g_num,
            best_so_far[aktivni_gen],
            "o",
            color="#c73e1d",
            ms=7,
            zorder=5,
        )

    ax.set_xlim(1, max(2, len(gens)))
    ymax = max(best_so_far.max() * 1.15, (nejlepsi_start_d or 0.0) * 1.25, 25.0)
    ax.set_ylim(0, ymax)
    ax.set_xlabel("Generace", fontsize=9.5)
    ax.set_ylabel("Vzdálenost [m]", fontsize=9.5)
    ax.grid(True, alpha=0.25, lw=0.6)
    ax.legend(loc="lower right", fontsize=8, frameon=True, ncol=2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def uloz_animaci_evoluce(
    vysledek_evoluce: dict,
    nejlepsi_start_d: float,
    vystup_gif: Path,
    seed: int = 0,
    rychly_rezim: bool = False,
) -> dict:
    """Vytvoří GIF animaci evoluce. První snímek je výsledek (držen 2,5 s)."""
    generace = vysledek_evoluce["generace"]
    n_gen = len(generace)
    T = teren(seed)

    # Výběr klíčových generací pro animaci (vždy první a poslední)
    if rychly_rezim or n_gen <= 4:
        vybrane_idx = sorted(set([0, n_gen // 2, n_gen - 1]))
        max_aut_v_gen = 6
        snimku_na_gen = [12] * len(vybrane_idx)
    else:
        surove = [0, max(1, n_gen // 8), max(2, n_gen // 3), max(3, (2 * n_gen) // 3), n_gen - 1]
        vybrane_idx = sorted(set(surove))
        max_aut_v_gen = 9
        snimku_na_gen = [22, 24, 28, 30, 42][: len(vybrane_idx)]

    nej_genom = vysledek_evoluce["nejlepsi_genom"]
    nej_d, nej_zaznam = simuluj(nej_genom, seed=seed, zaznam=True)

    obrazky: list[Image.Image] = []
    trvani_ms: list[int] = []

    # -----------------------------------------------------------------------
    # 1) První snímek = VÝSLEDEK (hero snímek pro okamžitý náhled)
    # -----------------------------------------------------------------------
    fig = plt.figure(figsize=(9.0, 5.2), dpi=100, facecolor="#ffffff")
    gs = fig.add_gridspec(2, 1, height_ratios=[2.35, 1.0], hspace=0.32)
    ax_top = fig.add_subplot(gs[0])
    ax_bot = fig.add_subplot(gs[1])

    # Zvolíme snímek uprostřed úspěšné jízdy, kde auto aktivně překonává terén
    n_t = len(nej_zaznam["t"])
    hero_idx = min(n_t - 1, max(1, int(0.45 * n_t)))
    hx, hy, hu = nej_zaznam["karoserie"][hero_idx]
    hkola = nej_zaznam["kola"][hero_idx, :, 2]

    x_min, x_max = hx - 8.5, hx + 13.5
    mask = (T[:, 0] >= x_min - 5) & (T[:, 0] <= x_max + 5)
    T_sub = T[mask] if np.any(mask) else T
    y_ref = float(np.median(T_sub[:, 1]))

    ax_top.set_facecolor("#f7fafb")
    ax_top.fill_between(T[:, 0], T[:, 1], T[:, 1].min() - 15, color="#8a7f6a", alpha=0.88, zorder=1)
    ax_top.plot(T[:, 0], T[:, 1], color="#3f3a30", lw=1.8, zorder=2)

    # Svislé značky po 10 m
    for xm in range(0, int(T[:, 0].max()) + 1, 10):
        if x_min <= xm <= x_max:
            ax_top.axvline(xm, color="#d0d7de", lw=0.7, ls="-", zorder=0)

    nakresli_auto(
        ax_top,
        nej_genom,
        hx,
        hy,
        hu,
        barva="#00a3ad",
        alpha=0.92,
        kola_uhly=hkola,
        zorder=4,
    )

    ax_top.set_xlim(x_min, x_max)
    ax_top.set_ylim(y_ref - 2.6, y_ref + 5.4)
    ax_top.set_aspect("equal", adjustable="box")
    ax_top.set_title(
        f"Výsledek evoluce: {nej_d:.1f} m  (start z ukaz_start.py: {nejlepsi_start_d:.1f} m, "
        f"zlepšení {nej_d / max(0.1, nejlepsi_start_d):.1f}×)",
        fontsize=11.5,
        fontweight="bold",
        color="#1c1c1e",
        pad=8,
    )
    ax_top.text(
        0.015,
        0.93,
        f"Šampion po {n_gen} generacích ({vysledek_evoluce['rozpocet_pouzity']} simulací) • "
        f"konec jízdy: {nej_zaznam['konec']} ({nej_zaznam['t'][-1]:.1f} s)",
        transform=ax_top.transAxes,
        fontsize=8.5,
        va="top",
        bbox=dict(boxstyle="round,pad=0.35", fc="#ffffff", ec="#007f86", alpha=0.92),
    )
    ax_top.set_xlabel("Pozice na trati x [m]", fontsize=9)
    ax_top.set_ylabel("y [m]", fontsize=9)
    ax_top.spines["top"].set_visible(False)
    ax_top.spines["right"].set_visible(False)

    _nakresli_krivek_panel(
        ax_bot,
        generace,
        aktivni_gen=n_gen - 1,
        nejlepsi_start_d=nejlepsi_start_d,
    )
    fig.subplots_adjust(left=0.08, right=0.97, top=0.91, bottom=0.10)
    obrazky.append(_fig_na_pil(fig))
    trvani_ms.append(2500)
    plt.close(fig)

    # -----------------------------------------------------------------------
    # 2) Průběh evoluce přes vybrané generace
    # -----------------------------------------------------------------------
    for g_idx, n_snimku in zip(vybrane_idx, snimku_na_gen):
        gen_info = generace[g_idx]
        vzd = gen_info["vzdalenosti"]
        poradi = np.argsort(-vzd)

        # Vybereme vedoucí auto + rovnoměrný vzorek zbytku generace
        if len(poradi) <= max_aut_v_gen:
            vyber = poradi
        else:
            zbytek = np.linspace(1, len(poradi) - 1, max_aut_v_gen - 1, dtype=int)
            vyber = np.concatenate(([poradi[0]], poradi[zbytek]))

        zaznamy = []
        for idx_a in vyber:
            g = gen_info["genomy"][int(idx_a)]
            d_a, z_a = simuluj(g, seed=seed, zaznam=True)
            zaznamy.append((g, d_a, z_a))

        # Vedoucí auto této generace určuje kameru a časovou osu
        lead_g, lead_d, lead_z = zaznamy[0]
        kroky_idx = np.linspace(0, len(lead_z["t"]) - 1, n_snimku, dtype=int)

        for k_step in kroky_idx:
            fig = plt.figure(figsize=(9.0, 5.2), dpi=100, facecolor="#ffffff")
            gs = fig.add_gridspec(2, 1, height_ratios=[2.35, 1.0], hspace=0.32)
            ax_top = fig.add_subplot(gs[0])
            ax_bot = fig.add_subplot(gs[1])

            lx, ly, lu = lead_z["karoserie"][k_step]
            lkola = lead_z["kola"][k_step, :, 2]
            cas_t = float(lead_z["t"][k_step])

            x_min, x_max = lx - 8.0, lx + 14.0
            mask = (T[:, 0] >= x_min - 5) & (T[:, 0] <= x_max + 5)
            T_sub = T[mask] if np.any(mask) else T
            y_ref = float(np.median(T_sub[:, 1]))

            ax_top.set_facecolor("#f7fafb")
            ax_top.fill_between(T[:, 0], T[:, 1], T[:, 1].min() - 15, color="#8a7f6a", alpha=0.88, zorder=1)
            ax_top.plot(T[:, 0], T[:, 1], color="#3f3a30", lw=1.8, zorder=2)

            for xm in range(0, int(T[:, 0].max()) + 1, 10):
                if x_min <= xm <= x_max:
                    ax_top.axvline(xm, color="#d0d7de", lw=0.7, zorder=0)
                    ax_top.text(xm + 0.15, y_ref - 2.35, f"{xm} m", fontsize=7.5, color="#6e7781")

            if x_min <= nejlepsi_start_d <= x_max:
                ax_top.axvline(nejlepsi_start_d, color="#c73e1d", lw=1.6, ls="--", zorder=2)
                ax_top.text(
                    nejlepsi_start_d + 0.2,
                    y_ref + 4.4,
                    f"Start max ({nejlepsi_start_d:.1f} m)",
                    fontsize=8,
                    color="#c73e1d",
                    fontweight="bold",
                )

            # Ostatní auta poloprůhledně
            for g_o, _, z_o in zaznamy[1:]:
                idx_o = min(k_step, len(z_o["t"]) - 1)
                ox, oy, ou = z_o["karoserie"][idx_o]
                if x_min - 3.0 <= ox <= x_max + 3.0:
                    nakresli_auto(
                        ax_top,
                        g_o,
                        ox,
                        oy,
                        ou,
                        barva="#5c7080",
                        alpha=0.22,
                        zorder=3,
                        loukote=False,
                    )

            # Vedoucí auto výrazně
            nakresli_auto(
                ax_top,
                lead_g,
                lx,
                ly,
                lu,
                barva="#00a3ad",
                alpha=0.92,
                kola_uhly=lkola,
                zorder=5,
            )

            ax_top.set_xlim(x_min, x_max)
            ax_top.set_ylim(y_ref - 2.6, y_ref + 5.4)
            ax_top.set_aspect("equal", adjustable="box")
            ax_top.set_title(
                f"Evoluce autíček ({vysledek_evoluce['metoda']}) – trať seed=0",
                fontsize=11,
                fontweight="bold",
                pad=8,
            )
            ax_top.text(
                0.015,
                0.93,
                f"Generace {g_idx + 1}/{n_gen} | Nejlepší v gen: {lead_d:.1f} m | "
                f"Dosud nejlepší: {gen_info['nejlepsi_d']:.1f} m | x = {lx:.1f} m | t = {cas_t:.1f} s",
                transform=ax_top.transAxes,
                fontsize=8.5,
                va="top",
                bbox=dict(boxstyle="round,pad=0.35", fc="#ffffff", ec="#1c1c1e", alpha=0.90),
            )
            ax_top.set_xlabel("Pozice na trati x [m]", fontsize=9)
            ax_top.set_ylabel("y [m]", fontsize=9)
            ax_top.spines["top"].set_visible(False)
            ax_top.spines["right"].set_visible(False)

            _nakresli_krivek_panel(
                ax_bot,
                generace,
                aktivni_gen=g_idx,
                nejlepsi_start_d=nejlepsi_start_d,
            )
            fig.subplots_adjust(left=0.08, right=0.97, top=0.91, bottom=0.10)
            obrazky.append(_fig_na_pil(fig))
            trvani_ms.append(75)
            plt.close(fig)

    # Kvantizace na adaptivní paletu (ostré vektory, malý GIF)
    kvantovane = [
        im.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        for im in obrazky
    ]
    vystup_gif.parent.mkdir(parents=True, exist_ok=True)
    kvantovane[0].save(
        vystup_gif,
        save_all=True,
        append_images=kvantovane[1:],
        duration=trvani_ms,
        loop=0,
        optimize=True,
    )
    return {
        "pocet_snimku": len(kvantovane),
        "vybrane_generace": [g + 1 for g in vybrane_idx],
        "velikost_mb": vystup_gif.stat().st_size / (1024 * 1024),
    }


def uloz_graf_konvergence(
    vysledky_metod: list[dict],
    vitez: dict,
    nejlepsi_start_d: float,
    vystup_png: Path,
) -> None:
    """Uloží dvoupanelový graf konvergence metod a průběhu populace vítězné metody."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=150)

    barvy = ["#0e9f6e", "#007f86", "#2b6cb0", "#d97706", "#6b7280"]
    for i, v in enumerate(vysledky_metod):
        barva = barvy[i % len(barvy)]
        ax1.plot(
            v["konvergence_evals"],
            v["konvergence_best"],
            lw=2.2,
            color=barva,
            label=f"{v['metoda']} ({v['nejlepsi_d']:.1f} m)",
        )
    ax1.axhline(
        nejlepsi_start_d,
        color="#c73e1d",
        lw=1.6,
        ls="--",
        label=f"Nejlepší start ukaz_start.py ({nejlepsi_start_d:.1f} m)",
    )
    ax1.set_title("Srovnání metod při stejném rozpočtu simulací", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Počet simulací")
    ax1.set_ylabel("Nejlepší ujetá vzdálenost [m]")
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="lower right", fontsize=8.5, frameon=True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    generace = vitez["generace"]
    gens = np.array([g["gen"] + 1 for g in generace], dtype=float)
    best_all = np.array([g["nejlepsi_d"] for g in generace], dtype=float)
    best_gen = np.array([g["nejlepsi_v_gen"] for g in generace], dtype=float)
    med_gen = np.array([g["median_d"] for g in generace], dtype=float)
    q25 = np.array([np.percentile(g["vzdalenosti"], 25) for g in generace], dtype=float)
    q75 = np.array([np.percentile(g["vzdalenosti"], 75) for g in generace], dtype=float)

    ax2.fill_between(gens, q25, q75, color="#007f86", alpha=0.16, label="25.–75. percentil populace")
    ax2.plot(gens, med_gen, color="#4b5563", lw=1.7, ls="--", label="Medián generace")
    ax2.plot(gens, best_gen, color="#2b6cb0", lw=1.4, alpha=0.8, label="Nejlepší v generaci")
    ax2.plot(gens, best_all, color="#007f86", lw=2.4, label="Nejlepší celkově")
    ax2.set_title(f"Průběh populace: {vitez['metoda']}", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Generace")
    ax2.set_ylabel("Vzdálenost [m]")
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="lower right", fontsize=8.5, frameon=True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout()
    vystup_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(vystup_png, dpi=150)
    plt.close(fig)


def uloz_graf_srovnani_aut(
    modely_pro_tvar: list[dict],
    srovnani_generalizace: list[dict],
    vystup_png: Path,
) -> None:
    """Horní řada: tvary nejlepších aut. Dolní řada: výkon na hlavní a neviděných tratích."""
    n_aut = len(modely_pro_tvar)
    fig = plt.figure(figsize=(13.0, 7.6), dpi=150)
    gs = fig.add_gridspec(2, n_aut, height_ratios=[1.05, 1.2], hspace=0.36, wspace=0.22)

    barvy = ["#c73e1d", "#007f86", "#0e9f6e", "#2b6cb0", "#7c3aed"]
    for i, item in enumerate(modely_pro_tvar):
        ax = fig.add_subplot(gs[0, i])
        g = item["genom"]
        nakresli_auto(ax, g, 0.0, 0.0, 0.0, barva=barvy[i % len(barvy)], alpha=0.82)
        ax.axhline(-1.75, color="#8a7f6a", lw=2.5, alpha=0.5)
        ax.set_xlim(-2.2, 2.2)
        ax.set_ylim(-2.1, 2.1)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(item["popis"], fontsize=9.2, fontweight="bold")

    ax_gen = fig.add_subplot(gs[1, :])
    nazvy = [s["nazev"] for s in srovnani_generalizace]
    x = np.arange(len(nazvy))
    sirka = 0.34

    hodnoty_seed0 = [s["seed0"] for s in srovnani_generalizace]
    prumery_unseen = [float(np.mean(s["nevidene"])) for s in srovnani_generalizace]
    sd_unseen = [float(np.std(s["nevidene"])) for s in srovnani_generalizace]

    b1 = ax_gen.bar(
        x - sirka / 2,
        hodnoty_seed0,
        width=sirka,
        color="#007f86",
        alpha=0.88,
        label="Hlavní trať (seed=0)",
    )
    b2 = ax_gen.bar(
        x + sirka / 2,
        prumery_unseen,
        width=sirka,
        color="#2b6cb0",
        alpha=0.88,
        yerr=sd_unseen,
        capsize=4,
        label="10 neviděných tratí (seed=1..10, průměr ± SD)",
    )

    # Jednotlivé neviděné tratě jako tečky
    rng_j = np.random.default_rng(0)
    for xi, s in zip(x, srovnani_generalizace):
        jitter = rng_j.uniform(-0.08, 0.08, size=len(s["nevidene"]))
        ax_gen.scatter(
            np.full(len(s["nevidene"]), xi + sirka / 2) + jitter,
            s["nevidene"],
            color="#111827",
            s=14,
            alpha=0.55,
            zorder=4,
        )

    for rect in list(b1) + list(b2):
        h = rect.get_height()
        ax_gen.text(
            rect.get_x() + rect.get_width() / 2,
            min(h - 4.0, 10.0),
            f"{h:.1f}",
            ha="center",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color="#ffffff",
        )

    ax_gen.set_xticks(x)
    ax_gen.set_xticklabels(nazvy, fontsize=9.5)
    ax_gen.set_ylabel("Ujetá vzdálenost [m]")
    ax_gen.set_title(
        "Porovnání tvarů vítězných aut a jejich generalizace na neviděných tratích",
        fontsize=11,
        fontweight="bold",
    )
    ymax = max(max(hodnoty_seed0), max(max(s["nevidene"]) for s in srovnani_generalizace)) * 1.15
    ax_gen.set_ylim(0, max(50.0, ymax))
    ax_gen.grid(True, axis="y", alpha=0.25)
    ax_gen.legend(loc="upper left", fontsize=9, frameon=True)
    ax_gen.spines["top"].set_visible(False)
    ax_gen.spines["right"].set_visible(False)

    fig.subplots_adjust(left=0.07, right=0.98, top=0.93, bottom=0.09)
    vystup_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(vystup_png, dpi=150)
    plt.close(fig)
