"""
M04 – Segmentace jader: matematické modely, algoritmy a kontroly.

Tento modul implementuje všechny metody požadované zadáním v jednoduché,
přehledné a přímočaré podobě:
  1. Nezávislý výpočet segmentační energie E(x) a metriky IoU.
  2. Prosté prahování jasu (speciální případ pro lambda = 0).
  3. Kombinatorický minimální s-t řez grafu (networkx.minimum_cut)
     s převodem kapacit na celá čísla dle upozornění v zadání.
  4. Lineární program (LP) a smíšený celočíselný lineární program (MILP)
     v modelovací knihovně CVXPY (s řešičem HiGHS) pro základní úlohu,
     přesnou plochu, plochu s tolerancí i čmáranice (fg/bg).
  5. Dvě jednoduché heuristiky pro převod spojité LP masky na černobílou masku
     splňující požadavek na plochu (prosté seřazení a hladové dorůstání).
  6. Úplný výčet všech 2^16 masek na kontrolní instanci mini_4x4.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import cvxpy as cp
import networkx as nx
import numpy as np


@dataclass
class VysledekModelu:
    """Strukturovaný výstup optimalizačního modelu pro snadné vyhodnocení."""

    maska: np.ndarray              # Výsledná maska tvaru (H, W), hodnoty v [0, 1] nebo {0, 1}
    energie: float                 # Nezávisle přepočtená skutečná energie E(maska)
    energie_resice: float          # Hodnota účelové funkce vrácená přímo řešičem
    plocha: float                  # Součet hodnot masky (pro binární masku počet pixelů jádra)
    pocet_zlomkovych: int          # Počet pixelů s neceločíselnou hodnotou v (0, 1)
    zlomkove_hodnoty: np.ndarray   # Unikátní neceločíselné hodnoty v masce (zaokrouhlené na 4 des. místa)
    uspech: bool                   # Zda řešič skončil optimálním řešením
    mip_gap: float | None = None   # Relativní mezera hlášená HiGHS pro MILP


def nacti_instanci(cesta: str | Path) -> dict:
    """Načte soubor .npz s instancí úlohy do slovníku běžných Python/NumPy typů."""
    z = np.load(cesta)
    data = {
        "jmeno": Path(cesta).stem,
        "obraz": np.asarray(z["obraz"], dtype=np.float64),
        "mu0": float(z["mu0"]),
        "mu1": float(z["mu1"]),
    }
    if "lam" in z:
        data["lam"] = float(z["lam"])
    if "plocha" in z:
        data["plocha"] = int(z["plocha"])
    if "fg" in z:
        data["fg"] = np.asarray(z["fg"], dtype=np.int64)
    if "bg" in z:
        data["bg"] = np.asarray(z["bg"], dtype=np.int64)
    if "pravda" in z:
        data["pravda"] = np.asarray(z["pravda"], dtype=bool)
    return data


def sestav_4okoli(vyska: int, sirka: int) -> np.ndarray:
    """
    Vrátí pole neorientovaných hran (i, j) pro 4-okolí mřížky vyska x sirka.

    Každá dvojice sousedů (vodorovně i svisle) je uvedena právě jednou s i < j.
    Index pixelu na souřadnici (r, c) odpovídá obraz.ravel(): i = sirka * r + c.
    """
    hrany = []
    for r in range(vyska):
        for c in range(sirka):
            u = sirka * r + c
            if c + 1 < sirka:
                hrany.append((u, u + 1))          # Pravý soused
            if r + 1 < vyska:
                hrany.append((u, u + sirka))      # Dolní soused
    return np.asarray(hrany, dtype=np.int64)


def spocitej_energii(
    maska: np.ndarray,
    obraz: np.ndarray,
    mu0: float,
    mu1: float,
    lam: float,
) -> float:
    """
    Nezávisle (bez matic řešiče či grafu) spočítá segmentační energii E(x).

    Funguje pro černobílé masky x_i in {0, 1} i pro spojité masky x_i in [0, 1]
    (tzv. Lovászovo rozšíření / diskrétní totální variace):
        E(x) = sum_i [ (1 - x_i)*(I_i - mu0)^2 + x_i*(I_i - mu1)^2 ]
             + lam * sum_{sousedé {i,j}} |x_i - x_j|.
    """
    x = np.asarray(maska, dtype=np.float64)
    if x.shape != obraz.shape:
        raise ValueError(f"Tvar masky {x.shape} neodpovídá tvaru obrazu {obraz.shape}.")
    if np.any(x < -1e-7) or np.any(x > 1.0 + 1e-7):
        raise ValueError("Hodnoty masky musí ležet v intervalu [0, 1].")

    # Datový člen: jak dobře maska sedí na jasy pixelů
    datova_cena = np.sum((1.0 - x) * (obraz - mu0) ** 2 + x * (obraz - mu1) ** 2)

    # Hranicový člen: součet |x_i - x_j| přes všechny vodorovné a svislé dvojice sousedů
    vodorovne_schody = np.sum(np.abs(x[:, :-1] - x[:, 1:]))
    svisle_schody = np.sum(np.abs(x[:-1, :] - x[1:, :]))

    return float(datova_cena + lam * (vodorovne_schody + svisle_schody))


def spocitej_iou(maska: np.ndarray, pravda: np.ndarray) -> float:
    """
    Spočítá poměr Intersection over Union (IoU) mezi binární maskou a anotací.
    Pro případ spojité masky se nejprve prahuje na 0.5.
    """
    m = np.asarray(maska) >= 0.5
    p = np.asarray(pravda, dtype=bool)
    prunik = int(np.logical_and(m, p).sum())
    sjednoceni = int(np.logical_or(m, p).sum())
    if sjednoceni == 0:
        return 1.0
    return prunik / sjednoceni


def prahovani(obraz: np.ndarray, mu0: float, mu1: float, lam: float = 0.0) -> VysledekModelu:
    """
    Prosté prahování jasu: pro každý pixel nezávisle vybere menší z cen
    (I_i - mu1)^2 a (I_i - mu0)^2. Pro mu1 > mu0 to odpovídá I_i > (mu0 + mu1) / 2.
    """
    cena_pozadi = (obraz - mu0) ** 2
    cena_jadro = (obraz - mu1) ** 2
    maska = (cena_jadro < cena_pozadi).astype(np.float64)
    energie_resice = float(np.sum(np.minimum(cena_pozadi, cena_jadro)))
    energie = spocitej_energii(maska, obraz, mu0, mu1, lam)
    return VysledekModelu(
        maska=maska,
        energie=energie,
        energie_resice=energie_resice if lam == 0.0 else energie,
        plocha=float(maska.sum()),
        pocet_zlomkovych=0,
        zlomkove_hodnoty=np.array([]),
        uspech=True,
    )


def minimalni_rez(
    obraz: np.ndarray,
    mu0: float,
    mu1: float,
    lam: float,
    meritko: int = 10**8,
) -> VysledekModelu:
    """
    Najde optimální černobílou masku základní úlohy přes minimální s-t řez grafu.

    Konstrukce grafu dle nápovědy v zadání:
      - Uzel 'zdroj' představuje stranu jádra (x_i = 1), 'stok' stranu pozadí (x_i = 0).
      - Hrana ('zdroj' -> i) se přeřízne, skončí-li pixel i v pozadí -> kapacita (I_i - mu0)^2.
      - Hrana (i -> 'stok') se přeřízne, zůstane-li pixel i v jádře -> kapacita (I_i - mu1)^2.
      - Sousední pixely spojují orientované hrany (i -> j) a (j -> i), obě s kapacitou lam.

    Kvůli chybám tokových algoritmů v NetworkX s desetinnými kapacitami převádíme
    všechny kapacity vynásobením konstantou `meritko` a zaokrouhlením na celá čísla,
    a výslednou energii následně vždy přepočítáme v přesných číslech s plovoucí čárkou.
    """
    vyska, sirka = obraz.shape
    jas = obraz.ravel()
    n = jas.size

    graf = nx.DiGraph()
    zdroj = "zdroj"
    stok = "stok"

    cena_pozadi = np.rint(meritko * (jas - mu0) ** 2).astype(np.int64)
    cena_jadro = np.rint(meritko * (jas - mu1) ** 2).astype(np.int64)
    vaha_hrany = int(round(meritko * lam))

    for i in range(n):
        graf.add_edge(zdroj, i, capacity=int(cena_pozadi[i]))
        graf.add_edge(i, stok, capacity=int(cena_jadro[i]))

    for u, v in sestav_4okoli(vyska, sirka):
        u_int, v_int = int(u), int(v)
        graf.add_edge(u_int, v_int, capacity=vaha_hrany)
        graf.add_edge(v_int, u_int, capacity=vaha_hrany)

    hodnota_rezu, (strana_zdroje, _) = nx.minimum_cut(graf, zdroj, stok)

    maska_1d = np.zeros(n, dtype=np.float64)
    for uzel in strana_zdroje:
        if uzel != zdroj:
            maska_1d[uzel] = 1.0

    maska = maska_1d.reshape((vyska, sirka))
    energie = spocitej_energii(maska, obraz, mu0, mu1, lam)
    return VysledekModelu(
        maska=maska,
        energie=energie,
        energie_resice=hodnota_rezu / meritko,
        plocha=float(maska.sum()),
        pocet_zlomkovych=0,
        zlomkove_hodnoty=np.array([]),
        uspech=True,
    )


def vyres_model(
    obraz: np.ndarray,
    mu0: float,
    mu1: float,
    lam: float,
    plocha_min: float | None = None,
    plocha_max: float | None = None,
    fg: np.ndarray | None = None,
    bg: np.ndarray | None = None,
    celociselne: bool = False,
    metoda_lp: str = "simplex",
    crossover: bool = True,
) -> VysledekModelu:
    """
    Sestaví a vyřeší LP (spojitou relaxaci) nebo MILP (přesnou černobílou úlohu)
    pomocí knihovny CVXPY a řešiče HiGHS.

    Proměnné modelu přímo na 2D mřížce (vyska x sirka):
      - x      : 2D maska pixelů tvaru (vyska, sirka), u LP v [0, 1], u MILP v {0, 1}
      - z_vod  : nezáporné pomocné proměnné na vodorovných hranách tvaru (vyska, sirka - 1)
      - z_svis : nezáporné pomocné proměnné na svislých hranách tvaru (vyska - 1, sirka)
                 linearizující absolutní hodnoty |x_u - x_v|
                 (pozn.: v CVXPY lze hranici zapsat i zkráceně přes cp.abs(x[:, :-1] - x[:, 1:]),
                  explicitní proměnné z však přesně odpovídají zápisu lineárního programu).

    Účelová funkce (minimalizace):
      C_0 + sum_{r,c} d_{r,c} * x_{r,c} + lam * (sum z_vod + sum z_svis),
      kde C_0 = sum (I - mu0)^2 (konstanta) a d = (I - mu1)^2 - (I - mu0)^2.

    Omezení:
      1) Hranové nerovnosti pro každou vodorovnou i svislou dvojici sousedů {u, v}:
             x_u - x_v <= z_{uv},   x_v - x_u <= z_{uv}
      2) Volitelný požadavek na plochu:
             plocha_min <= sum(x) <= plocha_max
         (pro přesnou plochu A se zadá plocha_min = A, plocha_max = A).
      3) Volitelné čmáranice uživatele:
             x_i = 1 pro i in fg,  x_i = 0 pro i in bg.
    """
    vyska, sirka = obraz.shape

    # Datové ceny přiřazení pixelů k pozadí (c0) a k jádru (c1)
    c0 = (obraz - mu0) ** 2
    c1 = (obraz - mu1) ** 2
    konstanta_c0 = float(np.sum(c0))
    rozdil_cen = c1 - c0

    # Rozhodovací proměnná masky (spojitá v [0, 1] pro LP, binární v {0, 1} pro MILP)
    if celociselne:
        x = cp.Variable((vyska, sirka), boolean=True, name="x")
    else:
        x = cp.Variable((vyska, sirka), bounds=[0.0, 1.0], name="x")

    omezeni: list[cp.Constraint] = []
    hranicni_cleny: list[cp.Expression] = []

    # Vodorovné hrany 4-okolí: |x[r, c] - x[r, c+1]| <= z_vod[r, c]
    if sirka > 1:
        z_vod = cp.Variable((vyska, sirka - 1), nonneg=True, name="z_vod")
        omezeni += [
            x[:, :-1] - x[:, 1:] <= z_vod,
            x[:, 1:] - x[:, :-1] <= z_vod,
        ]
        hranicni_cleny.append(cp.sum(z_vod))

    # Svislé hrany 4-okolí: |x[r, c] - x[r+1, c]| <= z_svis[r, c]
    if vyska > 1:
        z_svis = cp.Variable((vyska - 1, sirka), nonneg=True, name="z_svis")
        omezeni += [
            x[:-1, :] - x[1:, :] <= z_svis,
            x[1:, :] - x[:-1, :] <= z_svis,
        ]
        hranicni_cleny.append(cp.sum(z_svis))

    # Volitelný požadavek na plochu jádra
    if plocha_min is not None and plocha_max is not None and plocha_min == plocha_max:
        omezeni.append(cp.sum(x) == float(plocha_min))
    else:
        if plocha_min is not None:
            omezeni.append(cp.sum(x) >= float(plocha_min))
        if plocha_max is not None:
            omezeni.append(cp.sum(x) <= float(plocha_max))

    # Volitelné čmáranice uživatele (1D indexy dle obraz.ravel() převedené na 2D souřadnice)
    if fg is not None and len(fg) > 0:
        omezeni.append(x[np.unravel_index(fg, (vyska, sirka))] == 1.0)
    if bg is not None and len(bg) > 0:
        omezeni.append(x[np.unravel_index(bg, (vyska, sirka))] == 0.0)

    delka_hranice = cp.sum(hranicni_cleny) if hranicni_cleny else 0.0
    ucelova_funkce = konstanta_c0 + cp.sum(cp.multiply(rozdil_cen, x)) + lam * delka_hranice
    uloha = cp.Problem(cp.Minimize(ucelova_funkce), omezeni)

    # Nastavení algoritmu řešiče HiGHS (u LP umožňujeme volbu simplex vs. vnitřní bod)
    highs_volby: dict[str, object] = {"output_flag": False}
    if celociselne:
        highs_volby.update(mip_rel_gap=0.0, mip_abs_gap=0.0)
    else:
        if metoda_lp in ("simplex", "highs-ds"):
            highs_volby["solver"] = "simplex"
        elif metoda_lp in ("ipm", "highs-ipm"):
            highs_volby["solver"] = "ipm"
            if not crossover:
                # Vypnutí crossoveru u metody vnitřního bodu vrátí vnitřní bod stěny opt. řešení
                highs_volby["run_crossover"] = "off"
        elif metoda_lp in ("choose", "highs"):
            highs_volby["solver"] = "choose"
        else:
            raise ValueError(f"Neznámá metoda LP: {metoda_lp}")

    uloha.solve(solver=cp.HIGHS, highs_options=highs_volby)

    if uloha.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) or x.value is None:
        raise RuntimeError(f"Řešič nenalezl optimální řešení (stav: {uloha.status}).")

    mip_gap = None
    maska = np.clip(np.asarray(x.value, dtype=np.float64), 0.0, 1.0)
    if celociselne:
        mip_gap = float(uloha.solver_stats.extra_stats.mip_gap)
        if uloha.status != cp.OPTIMAL or not (0.0 <= mip_gap <= 1e-10):
            raise RuntimeError(f"HiGHS nepotvrdil optimum MILP (stav: {uloha.status}, mezera: {mip_gap}).")
        maska = np.rint(maska)
    else:
        # Očištění numerického šumu řešiče (např. 1e-15 -> 0.0)
        maska[maska < 1e-9] = 0.0
        maska[maska > 1.0 - 1e-9] = 1.0

    zlomkove = (maska > 1e-5) & (maska < 1.0 - 1e-5)
    zlomkove_hodnoty = np.unique(np.round(maska[zlomkove], 4))

    energie_resice = float(uloha.value)
    energie = spocitej_energii(maska, obraz, mu0, mu1, lam)

    return VysledekModelu(
        maska=maska,
        energie=energie,
        energie_resice=energie_resice,
        plocha=float(maska.sum()),
        pocet_zlomkovych=int(zlomkove.sum()),
        zlomkove_hodnoty=zlomkove_hodnoty,
        uspech=True,
        mip_gap=mip_gap,
    )


def zaokrouhli_serazenim(
    x_lp: np.ndarray,
    obraz: np.ndarray,
    mu0: float,
    mu1: float,
    lam: float,
    plocha_min: int,
    plocha_max: int,
) -> VysledekModelu:
    """
    Heuristika 1 (jednoduché seřazení LP masky):
    Zvolí cílovou celočíselnou plochu A_cil v povoleném intervalu [plocha_min, plocha_max]
    nejblíže součtu LP masky. Pixely seřadí sestupně primárně podle hodnoty x_i^{LP}
    a při rovnosti (uvnitř šedého ostrůvku se stejnou hodnotou alfa) podle jasu I_i.
    Prvních A_cil pixelů označí jako jádro (1), zbytek jako pozadí (0).
    """
    cilova_plocha = int(np.clip(int(round(float(x_lp.sum()))), plocha_min, plocha_max))

    # Lexikografické seřazení: hlavní klíč x_lp, pomocný klíč jas obrazu (pro mu1 > mu0 větší jas = menší cena jádra)
    smer_jasu = 1.0 if mu1 >= mu0 else -1.0
    # Na jedné šedé hladině má rozhodovat jas i při numerickém šumu LP.
    poradi = np.lexsort((-smer_jasu * obraz.ravel(), -np.round(x_lp.ravel(), 10)))

    maska_1d = np.zeros(obraz.size, dtype=np.float64)
    maska_1d[poradi[:cilova_plocha]] = 1.0
    maska = maska_1d.reshape(obraz.shape)

    energie = spocitej_energii(maska, obraz, mu0, mu1, lam)
    return VysledekModelu(
        maska=maska,
        energie=energie,
        energie_resice=energie,
        plocha=float(maska.sum()),
        pocet_zlomkovych=0,
        zlomkove_hodnoty=np.array([]),
        uspech=True,
    )


def zaokrouhli_hladove(
    x_lp: np.ndarray,
    obraz: np.ndarray,
    mu0: float,
    mu1: float,
    lam: float,
    plocha_min: int,
    plocha_max: int,
) -> VysledekModelu:
    """
    Heuristika 2 (hladové dorůstání respektující rozklad LP a krátkou hranici):
    Využívá teoretický poznatek, že vrcholové LP řešení s plochou má tvar
        x^{LP} = (1 - alfa) * x^{(1)} + alfa * x^{(2)}
    pro dvě vnořené černobílé masky x^{(1)} subset x^{(2)}.
    1) Pokud některá z krajních masek x^{(1)} = (x_lp == 1) nebo x^{(2)} = (x_lp > 0)
       už sama leží v intervalu [plocha_min, plocha_max], zařadíme ji mezi kandidáty.
    2) Jinak vyjdeme z jistého jádra x^{(1)} a z šedé oblasti x^{(2)} \\ x^{(1)}
       postupně přidáváme pixely s nejmenším mezním přírůstkem energie Delta E
       (čímž neroztřepíme hranici uvnitř šedé oblasti), dokud nedosáhneme plocha_min.
    """
    vyska, sirka = obraz.shape
    x1 = (x_lp > 1.0 - 1e-5).astype(np.int8)
    x2 = (x_lp > 1e-5).astype(np.int8)

    kandidati: list[tuple[float, np.ndarray]] = []
    for k_maska in (x1, x2):
        pl = int(k_maska.sum())
        if plocha_min <= pl <= plocha_max:
            m_float = k_maska.astype(np.float64)
            kandidati.append((spocitej_energii(m_float, obraz, mu0, mu1, lam), m_float))

    # Hladové doplnění z x1 směrem k plocha_min (nebo odebírání, pokud by x1 > plocha_max)
    xg = x1.copy()
    aktualni_plocha = int(xg.sum())

    while aktualni_plocha < plocha_min:
        # Přednostně vybíráme z šedých pixelů x2 \ xg; pokud dojdou, z libovolných nulových pixelů
        kandidatni_pixely = np.argwhere((x2 == 1) & (xg == 0))
        if len(kandidatni_pixely) == 0:
            kandidatni_pixely = np.argwhere(xg == 0)

        nejlepsi_de = np.inf
        nejlepsi_bod = None
        for r, c in kandidatni_pixely:
            # Změna datové ceny při překlopení pixelu (r, c) z 0 na 1
            de = (obraz[r, c] - mu1) ** 2 - (obraz[r, c] - mu0) ** 2
            # Změna délky hranice: soused s hodnotou 1 ušetří schod (-lam), soused s 0 přidá schod (+lam)
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < vyska and 0 <= nc < sirka:
                    de += lam * (1.0 - 2.0 * xg[nr, nc])
            if de < nejlepsi_de:
                nejlepsi_de = de
                nejlepsi_bod = (int(r), int(c))

        xg[nejlepsi_bod] = 1
        aktualni_plocha += 1

    while aktualni_plocha > plocha_max:
        kandidatni_pixely = np.argwhere(xg == 1)
        nejlepsi_de = np.inf
        nejlepsi_bod = None
        for r, c in kandidatni_pixely:
            de = (obraz[r, c] - mu0) ** 2 - (obraz[r, c] - mu1) ** 2
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < vyska and 0 <= nc < sirka:
                    de += lam * (2.0 * xg[nr, nc] - 1.0)
            if de < nejlepsi_de:
                nejlepsi_de = de
                nejlepsi_bod = (int(r), int(c))

        xg[nejlepsi_bod] = 0
        aktualni_plocha -= 1

    xg_float = xg.astype(np.float64)
    kandidati.append((spocitej_energii(xg_float, obraz, mu0, mu1, lam), xg_float))

    nej_energie, nej_maska = min(kandidati, key=lambda polozka: polozka[0])
    return VysledekModelu(
        maska=nej_maska,
        energie=nej_energie,
        energie_resice=nej_energie,
        plocha=float(nej_maska.sum()),
        pocet_zlomkovych=0,
        zlomkove_hodnoty=np.array([]),
        uspech=True,
    )


def uplny_vycet_mini(
    obraz: np.ndarray,
    mu0: float,
    mu1: float,
    lam: float,
) -> dict:
    """
    Provede úplný výčet všech 2^n černobílých masek na malé instanci (např. 4 x 4 -> 65 536 masek).

    Vrací slovník s globálně nejlepší maskou i nejlepší maskou pro každou plochu A = 0, ..., n.
    """
    vyska, sirka = obraz.shape
    n = vyska * sirka
    if n > 20:
        raise ValueError(f"Úplný výčet je určen jen pro malé instance (n={n} je příliš velké).")

    # Vektorizované vygenerování všech 2^n binárních masek tvaru (2^n, vyska, sirka)
    cisla = np.arange(1 << n, dtype=np.uint32)[:, None]
    bity = np.arange(n, dtype=np.uint32)[None, :]
    vsechny_masky = ((cisla >> bity) & 1).astype(np.float64).reshape((-1, vyska, sirka))

    # Vektorizovaný výpočet datové a hranicové energie pro všech 2^n masek najednou
    c0 = (obraz - mu0) ** 2
    c1 = (obraz - mu1) ** 2
    datove = np.sum((1.0 - vsechny_masky) * c0 + vsechny_masky * c1, axis=(1, 2))
    vodorovne = np.sum(np.abs(vsechny_masky[:, :, :-1] - vsechny_masky[:, :, 1:]), axis=(1, 2))
    svisle = np.sum(np.abs(vsechny_masky[:, :-1, :] - vsechny_masky[:, 1:, :]), axis=(1, 2))
    energie_vsech = datove + lam * (vodorovne + svisle)
    plochy_vsech = np.sum(vsechny_masky, axis=(1, 2)).astype(int)

    idx_global = int(np.argmin(energie_vsech))
    podle_plochy = {}
    for a in range(n + 1):
        vyber = np.flatnonzero(plochy_vsech == a)
        nej_lokalni = vyber[int(np.argmin(energie_vsech[vyber]))]
        podle_plochy[a] = {
            "energie": float(energie_vsech[nej_lokalni]),
            "maska": vsechny_masky[nej_lokalni],
        }

    return {
        "globalni_energie": float(energie_vsech[idx_global]),
        "globalni_maska": vsechny_masky[idx_global],
        "globalni_plocha": int(plochy_vsech[idx_global]),
        "podle_plochy": podle_plochy,
    }
