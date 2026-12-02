# Black-box soutěž

Řešič pro společnou black-box soutěž využívající pouze `numpy`, standardní knihovnu Pythonu a dva přehledné optimalizační stavební bloky v souboru `solve.py`.

| Soubor | K čemu |
|---|---|
| `solve.py` | řešič postavený na kvazi-Newtonově metodě BFGS a 1D parabolickém screeningu |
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

Experimentálním průzkumem vývojových instancí (ověřením determinismu a hladkosti pomocí konečných diferencí na různých měřítkách kroku $h$) jsme zjistili, že všechny tři rodiny funkcí jsou **deterministické (bez šumu)** a **hladké**. Celé řešení proto stojí na dvou jednoduchých blocích:

1. **Kvazi-Newtonova metoda `_bfgs` (na vybrané podmnožině souřadnic):**
   - Gradient odhaduje dopřednými konečnými diferencemi v jedné vektorizované dávce `f.batch(X)` (s krokem $h = 3\cdot 10^{-8}$, resp. $10^{-7}$ u `f2000`).
   - Ze změn polohy $\mathbf{s}_k = \mathbf{x}_{k+1} - \mathbf{x}_k$ a gradientu $\mathbf{y}_k = \nabla f(\mathbf{x}_{k+1}) - \nabla f(\mathbf{x}_k)$ skládá aproximaci inverzního Hessiánu $\mathbf{H}_k$ a dělá kroky s jednoduchým půlením kroku (*backtracking line search*) oříznuté do mezí $[-5, 5]^n$.
2. **1D parabolický krok `_parabolicky_krok`:**
   - Pro každou vybranou souřadnici $i$ vyhodnotí $x_i - h$ a $x_i + h$ ve dvou dávkách `f.batch`. Ze tří bodů $(-h, 0, +h)$ spočte první a druhou centrální diferenci ($g_i, d_i$) a v konvexním případě ($d_i > 0$) posune souřadnici přímo do vrcholu paraboly $x_i - g_i / d_i$.

### Dělení rozpočtu podle funkce

- **`f2` ($n = 2$, rozpočet $300$, desítky lokálních minim):**
  - **Průzkum (~33 % rozpočtu, 100 vyhodnocení):** Prostor $[-5, 5]^2$ pokryjeme rovnoměrnou mřížkou $10 \times 10$ s malým náhodným posunem uvnitř buněk (viz `vystupy/krajina_f2.svg`). Šířka buňky je $1{,}0$, takže od libovolného globálního minima leží nejbližší bod mřížky typicky do vzdálenosti $\lesssim 0{,}7$, což spadá dovnitř jamky přitažlivosti globálního minima.
  - **Zpřesnění (~67 % rozpočtu, 200 vyhodnocení):** Body mřížky seřadíme od nejmenší funkční hodnoty a postupně z nich spouštíme krátký lokální doběh `_bfgs` (max. 55 vyhodnocení; v 2D stojí jeden gradient jen 2 vyhodnocení). Starty ležící blízko už nalezených minim ($< 0{,}65$) přeskakujeme, abychom neplýtvali rozpočtem na tutéž jamku. Pokud globální minimum trefí hned první kandidát, dosáhneme mezery $< 10^{-8}$ už kolem ~125 vyhodnocení (výhoda při rovnosti výsledků).

- **`f20` ($n = 20$, rozpočet $4\,000$, špatně podmíněné natočené údolí):**
  - **Opakovaný BFGS (100 % rozpočtu na lokální sestupy s restarty):** Prostý gradientní sestup i izotropní (1+1)-ES v údolí s podmíněností $\kappa \approx 10^3\text{–}10^4$ selhávají, protože směr strmého růstu svírá šikmý úhel se souřadnicovými osami. Metoda BFGS si však po ~20–40 krocích zrekonstruuje natočení i měřítko os v matici $\mathbf{H}_k$ a sjede po dně údolí na přesnost $< 10^{-9}$. Jeden průchod spotřebuje typicky ~1 000–1 800 vyhodnocení (jeden gradient stojí 20 vyhodnocení v `f.batch`); pokud skončí dřív (např. zastavením v lokálním sedle nebo vedlejším minimu), řešič automaticky spustí další restart z nového náhodného bodu v $[-2{,}5;\, 2{,}5]^{20}$.

- **`f2000` ($n = 2\,000$, rozpočet $20\,000$, vysoká dimenze):**
  - Ve 2000 dimenzích stojí jediný plný gradient 2000 vyhodnocení, takže plný BFGS by za celý rozpočet udělal sotva 9 kroků. Experimentem jsme zjistili, že silně aktivních (a vzájemně provázaných) je vždy jen **~13–20 souřadnic**, zatímco zbylých **~1980 souřadnic** tvoří slabé, vzájemně nezávislé (separabilní) příspěvky na pozadí.
  - **Fáze 1 – Screening a hrubé nastavení pozadí (~20 % rozpočtu, 4 001 vyhodnocení):** Zavoláme `_parabolicky_krok` kolem počátku s krokem $h = 2{,}5$ přes všech 2000 os. Jako práh šumu pozadí vezmeme 50. nejcitlivější souřadnici a za **aktivní** označíme všechny osy s citlivostí $> 10\times$ tento práh (škálově invariantní detekce). Všechny zbylé slabé souřadnice se z téhož měření rovnou posunou do vrcholu 1D paraboly.
  - **Fáze 2 – Lokální zpřesnění slabých souřadnic (~20 % rozpočtu, ~3 965 vyhodnocení):** Druhým voláním `_parabolicky_krok` s menším krokem $h = 0{,}5$ na slabých souřadnicích potlačíme nelineární zbytek pozadí z $\sim 0{,}28$ na $\sim 0{,}0046$.
  - **Fáze 3 – Multi-start BFGS na aktivním podprostoru (~60 % rozpočtu, ~12 000 vyhodnocení):** Slabé souřadnice zafixujeme a na ~15–20 aktivních proměnných opakovaně spouštíme podprostorový `_bfgs` (jeden gradient zde stojí jen ~18 vyhodnocení místo 2000!). První běh startuje z parabolického odhadu, další z náhodných bodů v aktivním podprostoru, aby překonaly případná lokální minima.

## Experimenty

Na veřejných vývojových instancích (seedy 1–5, pro každou 3 běhy s `rng_seed` 0–2, celkem 15 běhů na funkci za soutěžních rozpočtů 300 / 4 000 / 20 000) jsme porovnali čtyři varianty:
1. **Náhodné hledání** (výchozí šablona),
2. **(1+1)-ES** s adaptací délky kroku (druhá referenční baseline ze zadání),
3. **Samotný BFGS (ablace)** – jediný běh `_bfgs` na všech souřadnicích z náhodného bodu (bez mřížky u `f2`, bez restartů u `f20` a bez screeningu u `f2000`),
4. **Náš řešič** (`solve.py`).

| Strategie | `f2` medián (max) | `f20` medián (max) | `f2000` medián (max) |
|---|---:|---:|---:|
| Náhodné hledání | `1.81e+00` (`3.72e+00`) | `1.48e+04` (`3.38e+04`) | `8.20e+02` (`2.48e+03`) |
| (1+1)-ES | `3.86e+00` (`1.22e+01`) | `9.12e+01` (`1.45e+02`) | `2.00e+01` (`4.98e+01`) |
| Samotný BFGS (1 start, plná dim.) | `5.64e+00` (`1.22e+01`) | `8.62e+02` (`2.77e+04`) | `2.03e+02` (`2.34e+03`) |
| **Náš řešič (`solve.py`)** | **`3.14e-12`** (`7.47e-10`) | **`2.58e-10`** (`1.70e-09`) | **`4.64e-03`** (`4.92e-03`) |

Grafické srovnání je uloženo ve `vystupy/srovnani_strategii.svg`, konvergenční křivky finálního řešiče ve `vystupy/konvergence.svg` a ukázka průzkumné mřížky na `f2` ve `vystupy/krajina_f2.svg`.

**Co z experimentů plyne:**
- U `f2` samotný lokální BFGS i (1+1)-ES okamžitě uvíznou v nejbližším lokálním minimu (medián mezery 3,8–5,6 – dokonce horší než náhodné hledání!). Teprve spojení rovnoměrné mřížky $10\times 10$ s lokálním doběhem BFGS srazí všech 15 běhů pod práh nulové mezery $10^{-8}$.
- U `f20` jediný běh BFGS bez restartu občas předčasně skončí, když počáteční aproximace Hessiánu v prudce zakřiveném údolí selže při půlení kroku nebo narazí na vedlejší lokální minimum; prosté opakování BFGS ze zbylého rozpočtu dosáhne mezery $< 2\cdot 10^{-9}$ ve všech 15 bězích (za ~0,01 s).
- U `f2000` vyčerpá plnodimenzionální BFGS celý rozpočet 20 000 vyhodnocení na pouhých ~9 iterací (medián 203). Redukce na ~15–20 aktivních souřadnic spolu se dvěma 1D parabolickými kroky na pozadí zlepší medián mezery oproti náhodnému hledání více než **175 000×** (na `0.00464`, v čase ~0,25 s). Navíc ablace mezi jedním a dvěma parabolickými kroky na slabých souřadnicích ukázala pokles konečné mezery z `0.286` na `0.00464`.

### Kde naše strategie selhává (limity přístupu)

1. **Zašuměné nebo nehladké (schodovité / nespojité) funkce:** Odhad gradientu konečnou diferencí s malým krokem $h \in [3\cdot 10^{-8}, 10^{-7}]$ vyžaduje hladkou a deterministickou funkci. Přítomnost aditivního šumu by zcela znehodnotila odhad směru i aktualizaci matice $\mathbf{H}_k$.
2. **Extrémně úzká („jehlovitá“) globální minima v `f2` nebo silně multimodální `f20`:** Pokud by poloměr jamky globálního minima u `f2` byl výrazně menší než rozestup mřížky ($\ll 0{,}5$), úvodní mřížka by jamku minula. Podobně u `f20` stihne řešič v rozpočtu 4 000 vyhodnocení jen ~2–3 průchody BFGS, takže na funkci s desítkami hlubokých lokálních minim ve 20D by pravděpodobně uvízl v lokálním minimu.
3. **Natočený aktivní podprostor ve vysoké dimenzi (`f2000`):** Náš screening testuje citlivost podél souřadnicových os $\mathbf{e}_i$. Kdyby byla `f2000` zadána jako $g(\mathbf{Q}\mathbf{x})$ s náhodnou hustou ortogonální maticí $\mathbf{Q} \in \mathbb{R}^{2000 \times 2000}$, vliv aktivního podprostoru by se rozprostřel rovnoměrně do všech 2000 souřadnic a osový screening by nedokázal dimenzi zredukovat.
