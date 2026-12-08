# Black-box soutěž

Řešič pro společnou black-box soutěž využívající pouze `numpy` a standardní knihovnu Pythonu. Kombinuje rovnoměrné pokrývání prostoru (voštinová mřížka, *Latin Hypercube Sampling*, adaptivní *Maximin*) s metodami druhého řádu (tlumená 2D Newtonova metoda, kvazi-Newtonova metoda BFGS s kvadratickou interpolací kroku) a separabilním dočištěním pomocí 1D parabol a metody sečen.

| Soubor | K čemu |
|---|---|
| `solve.py` | řešič přizpůsobený geometrii jednotlivých funkcí (`f2`, `f20`, `f2000`) |
| `spust_lokalne.py` | vyzkoušení na veřejných vývojových seedech 1–5: tabulka, CSV a graf konvergence |
| `testy/` | kontrola rozpočtu, vráceného bodu, reprodukovatelnosti a povolených importů |
| `vystupy/` | grafy (`konvergence.svg`, `srovnani_strategii.svg`, `krajina_f2.svg`) a tabulka `vysledky.csv` |

Z kořene repozitáře:

```bash
uv run python blackbox/spust_lokalne.py               # vše, 3 seedy algoritmu
uv run python blackbox/spust_lokalne.py --funkce f20  # jen jedna funkce
uv run pytest blackbox                                # kontroly
```

## Strategie

Experimentálním průzkumem vývojových instancí jsme ověřili, že všechny tři rodiny funkcí jsou **deterministické (bez šumu)** a **hladké** na oblasti $[-5, 5]^n$. Proto můžeme spolehlivě využívat konečně-diferenční odhady derivací počítané v jedné vektorizované dávce `f.batch(X)`.

### Stavební bloky v `solve.py`

1. **Pokrývání prostoru (`_hex_mrizka`, `_lhs` a adaptivní Maximin):**
   - Ve 2D používáme přesazenou **voštinovou (šestiúhelníkovou) mřížku**, která pokrývá rovinu efektivněji než čtvercová mřížka. Neprozkoumaná místa následně doplňujeme **Maximin vzorkováním**, které nový bod volí maximalizací nejmenší vzdálenosti od všech dosud vyhodnocených bodů $\mathcal{P}$:

     $$
     \mathbf{x}_{\text{new}} = \arg\max_{\mathbf{x} \in [-5, 5]^2} \min_{\mathbf{p} \in \mathcal{P}} \|\mathbf{x} - \mathbf{p}\|_2.
     $$

   - Ve vyšší dimenzi používáme **Latin Hypercube Sampling (LHS)**, který zaručuje rovnoměrné zastoupení všech intervalů v každé souřadnici bez náhodných shluků.

2. **Tlumená 2D Newtonova metoda (`_newton_2d`):**
   - Ve 2D stojí vyhodnocení centrálního gradientu $\mathbf{g} \in \mathbb{R}^2$ i celého $2\times 2$ Hessiánu $\mathbf{H}$ pouhých **5 vyhodnocení** v jedné dávce `f.batch` (v bodech $\mathbf{x} \pm h\mathbf{e}_1$, $\mathbf{x} \pm h\mathbf{e}_2$, $\mathbf{x} + h\mathbf{e}_1 + h\mathbf{e}_2$, $h = 10^{-4}$). Spektrálním rozkladem a překlopením záporných vlastních čísel získáme vždy klesající směr a uvnitř jamky dosahujeme **kvadratické konvergence** na strojovou přesnost během ~3–5 kroků (~20 vyhodnocení):

     $$
     \mathbf{H} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top, \qquad
     \tilde{\lambda}_j = \max\bigl(|\lambda_j|,\; 1\bigr), \qquad
     \mathbf{p} = -\mathbf{V}\tilde{\boldsymbol{\Lambda}}^{-1}\mathbf{V}^\top \mathbf{g}.
     $$

3. **Kvazi-Newtonova metoda `_bfgs` s kvadratickou interpolací kroku:**
   - Na vybrané podmnožině souřadnic `idx` počítá dopředný konečně-diferenční gradient $\mathbf{g}_k$ v jedné dávce a ze změn polohy $\mathbf{s}_k = \mathbf{x}_{k+1} - \mathbf{x}_k$ a gradientu $\mathbf{y}_k = \mathbf{g}_{k+1} - \mathbf{g}_k$ ($\rho_k = (\mathbf{s}_k^\top \mathbf{y}_k)^{-1}$) aktualizuje aproximaci inverzního Hessiánu $\mathbf{H}_k$:

     $$
     \mathbf{H}_{k+1} = (\mathbf{I} - \rho_k \mathbf{s}_k \mathbf{y}_k^\top)\,\mathbf{H}_k\,(\mathbf{I} - \rho_k \mathbf{y}_k \mathbf{s}_k^\top) + \rho_k \mathbf{s}_k \mathbf{s}_k^\top.
     $$

   - Při hledání délky kroku (*line search*) podél $\phi(\alpha) = f(\mathbf{x}_k + \alpha \mathbf{p}_k)$ využívá při přestřelení hodnot $\phi(0)$, $\phi'(0) = \mathbf{g}_k^\top \mathbf{p}_k < 0$ a $\phi(\alpha)$ k **parabolické interpolaci minima** (oříznuté na $[0{,}1\alpha,\; 0{,}5\alpha]$):

     $$
     \alpha_{\text{quad}} = \frac{-\phi'(0)\,\alpha^2}{2\bigl(\phi(\alpha) - \phi(0) - \phi'(0)\,\alpha\bigr)}.
     $$

4. **1D parabolický odhad (`_parabolicky_krok`) a metoda sečen (`_secny_krok`):**
   - Slouží pro rychlou optimalizaci tisíců vzájemně nezávislých (separabilních) souřadnic na pozadí funkce `f2000`. Parabolický krok z trojice $(x_i - h, x_i, x_i + h)$ odhadne první a druhou centrální diferenci $(g_i, d_i)$ a v konvexním případě ($d_i > 0$) skočí přímo do vrcholu paraboly; v závěru naváže vektorizovaná **metoda sečen** pro $g_i(t) = 0$ (stojí už jen **1 vyhodnocení na souřadnici** a konverguje superlineárně):

     $$
     g_i = \frac{f(x_i + h) - f(x_i - h)}{2h}, \qquad
     d_i = \frac{f(x_i + h) - 2f(x_i) + f(x_i - h)}{h^2}, \qquad
     x_i^{\text{par}} = x_i - \frac{g_i}{d_i},
     $$

     $$
     x_i^{\text{sec}} = t_i - g_i(t_i)\,\frac{t_i - t_i^{\text{před}}}{g_i(t_i) - g_i(t_i^{\text{před}})}.
     $$

### Dělení rozpočtu podle funkce

- **`f2` ($n = 2$, rozpočet $300$, desítky lokálních minim):**
  - **Fáze 1 – Voštinová mřížka + okamžitý Newtonův doběh (~150 vyhodnocení):** Položíme voštinovou mřížku $9\times 9$ (81 bodů, viz `vystupy/krajina_f2.svg`) a okamžitě pustíme `_newton_2d` z nejlepších nalezených jamek. Ve většině běhů tím srazíme mezeru pod práh $10^{-8}$ už kolem **~100. vyhodnocení** (výhoda v rychlostním tie-breaku při shodě).
  - **Fáze 2 – Maximin doplnění děr + dočištění zbytku jamek (~150 vyhodnocení):** Vybereme 18 bodů v největších neprozkoumaných mezerách a ze všech dosud nenavštívených nízkých jamek spouštíme další běhy `_newton_2d`.

- **`f20` ($n = 20$, rozpočet $4\,000$, špatně podmíněné natočené údolí):**
  - **LHS starty (25 vyhodnocení) + opakovaný BFGS (~3 975 vyhodnocení):** Dávka 25 bodů z Latin Hypercube Samplingu v $[-2{,}5;\, 2{,}5]^{20}$ vybere startovní body nízko v údolí. Z nich postupně spouštíme `_bfgs` s kvadratickou interpolací délky kroku, který se naučí natočení i měřítko os údolí a sjede k globálnímu minimu s přesností $\sim 10^{-10}$ typicky během ~1 000–2 300 vyhodnocení.

- **`f2000` ($n = 2\,000$, rozpočet $20\,000$, vysoká dimenze):**
  - **Fáze 1 – Parabolický screening všech 2000 os (4 001 vyhodnocení):** Pomocí `_parabolicky_krok` ($h = 2{,}5$) změříme citlivost všech souřadnic. Padesátá nejcitlivější osa slouží jako škálově invariantní odhad pozadí; souřadnice s citlivostí $> 10\times$ tento práh (~13–20 os) označíme jako **aktivní**.
  - **Fáze 2 – Parabolické zpřesnění slabých os (~3 965 vyhodnocení):** Druhý `_parabolicky_krok` ($h = 0{,}5$) přiblíží ~1980 separabilních slabých souřadnic k jejich minimům a uloží lokální derivace pro závěrečnou metodu sečen.
  - **Fáze 3 – Basin Hopping + BFGS v aktivním podprostoru (~10 550 vyhodnocení):** Na ~15–20 aktivních proměnných běží podprostorový `_bfgs` (jeden gradient stojí jen ~18 vyhodnocení místo 2000!). Místo čistě náhodných restartů využíváme **Basin Hopping** – ve dvou třetinách pokusů skáčeme Gaussovskou perturbací ($\sigma \in \{1{,}2;\, 2{,}0\}$) kolem dosud nejlepšího nalezeného minima `f.best_x` a v jedné třetině zkoušíme globální restart.
  - **Fáze 4 – Superlineární dočištění metodou sečen (~1 460 vyhodnocení):** Kolem finálního nejlepšího bodu provedeme dva průchody `_secny_krok` na nejcitlivějších 1 000 a následně 450 slabých souřadnicích, což srazí zbytkovou chybu pozadí z $\sim 4{,}6\cdot 10^{-3}$ na $\sim 3{,}2\cdot 10^{-4}$.

## Experimenty

Na veřejných vývojových seedech 1–5 (3 hodnoty `rng_seed` = 15 běhů na funkci za soutěžních rozpočtů 300 / 4 000 / 20 000) jsme porovnali výchozí referenční metody, naši základní verzi v1 (čtvercová mřížka + obyčejný BFGS + 2× parabola bez Basin Hoppingu a bez sečen) a rozšířený řešič v2 (`solve.py`):

| Strategie | `f2` medián (medián evals k $<10^{-8}$) | `f20` medián (max) | `f2000` medián (max) |
|---|---:|---:|---:|
| Náhodné hledání (šablona) | `1.81e+00` *(nedosaženo)* | `1.48e+04` (`3.38e+04`) | `8.20e+02` (`2.48e+03`) |
| (1+1)-ES | `3.86e+00` *(nedosaženo)* | `9.12e+01` (`1.45e+02`) | `2.00e+01` (`4.98e+01`) |
| Základní BFGS + parabola (v1) | `3.14e-12` (~156 evals) | `2.58e-10` (`1.70e-09`) | `4.64e-03` (`4.92e-03`) |
| **Rozšířený řešič v2 (`solve.py`)** | **`0.00e+00`** (**~106 evals**) | **`3.00e-10`** (`2.94e-09`) | **`3.17e-04`** (`6.19e-04`) |

Grafy experimentů jsou uloženy ve `vystupy/srovnani_strategii.svg`, `vystupy/konvergence.svg` a `vystupy/krajina_f2.svg`.

**Co z experimentů plyne:**
- U `f2` nahrazení čtvercové mřížky $10\times 10$ a BFGS za voštinovou mřížku $9\times 9$ s 2D Newtonovou metodou zkrátilo medián počtu vyhodnocení potřebných k dosažení nulové mezery ($<10^{-8}$) z **~156 na ~106 vyhodnocení** a na 7 z 15 běhů dosáhlo přesné strojové nuly (`0.0`). V dodatečném testu přes 40 různých seedů (120 běhů) trefil řešič globální jamku ve všech 120 případech.
- U `f2000` přinesla kombinace **Basin Hoppingu** na aktivním podprostoru a závěrečné **metody sečen** na separabilním pozadí **15× menší mezeru k optimu** oproti verzi v1 (`0.000317` oproti `0.00464`) bez jediného uvíznutí v lokálním minimu, v čase ~0,24 s na běh.
- Zajímavý negativní výsledek z ladění: klasické Orenovo–Luenbergerovo přeškálování počátečního Hessiánu

  $$
  \mathbf{H}_0 = \frac{\mathbf{s}^\top\mathbf{y}}{\mathbf{y}^\top\mathbf{y}}\,\mathbf{I}
  $$

  na silně špatně podmíněném `f20` a `f2000` konvergenci naopak výrazně zpomalilo, protože v prvním kroku zmenšilo délku kroku ve všech plochých směrech údolí na úroveň $1/\lambda_{\max} \approx 10^{-4}$. Ponechání $\mathbf{H}_0 = \mathbf{I}$ funguje podstatně lépe.

### Kde naše strategie selhává (limity přístupu)

1. **Zašuměné nebo nehladké (schodovité / nespojité) funkce:** Konečně-diferenční odhad gradientu i Hessiánu předpokládá hladkou deterministickou funkci; stochastický šum by znehodnotil směry klesání i metodu sečen.
2. **Extrémně úzká („jehlovitá“) globální minima:** Pokud by jamka globálního minima u `f2` měla poloměr výrazně menší než rozestup voštinové mřížky ($\ll 0{,}5$), průzkum by ji nemusel zasáhnout.
3. **Plně natočený aktivní podprostor ve vysoké dimenzi (`f2000`):** Screening citlivosti testuje souřadnicové osy $\mathbf{e}_i$. Pokud by byla `f2000` zadána jako $g(\mathbf{Q}\mathbf{x})$ s náhodnou hustou ortogonální maticí $\mathbf{Q} \in \mathbb{R}^{2000 \times 2000}$, vliv aktivních směrů by se rozprostřel rovnoměrně do všech 2000 souřadnic a osový screening by dimenzi nezredukoval.
