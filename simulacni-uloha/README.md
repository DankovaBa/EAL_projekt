# S05 – Tetris: váhy, které vydrží i na nových hrách

Řešení simulační úlohy [S05](https://tomasvicar.github.io/OMM-public/projekt/ulohy/S05.html). Cílem je maximalizovat očekávaný počet smazaných řad při optimalizaci se šumem a poskytnout obhajitelný odhad výkonu na neznámých hrách.

## Spuštění a reprodukovatelnost

Z kořene týmového repozitáře (adresář obsahující `simulacni-uloha/`):

```bash
uv sync
uv run python simulacni-uloha/reseni.py
```

Poslední příkaz přepočítá všechny hlavní i doplňující experimenty a finále do `simulacni-uloha/vystupy/`. Plný běh je výpočetně náročný. CSV hlavního experimentu se zapisují po každém úplném opakování; při novém spuštění se přepíší, automatické obnovení není implementováno. Již vypočítané výsledky jsou přiloženy. Pro rychlou kontrolu použijte:

```bash
uv run python simulacni-uloha/reseni.py --quick
uv run pytest simulacni-uloha
```

Zkrácený běh ukládá data do `vystupy_quick/` a slouží pouze ke kontrole funkčnosti, ne k interpretaci výkonu. Používá rozpočet 24 her, k=3 a 6, 2 opakování a 20 ověřovacích her hlavního experimentu. Doplňková a finální část mají také zmenšené sady.

Další možnosti: `--main-only` provede hlavní experiment; `--finish-only` využije existující `runs.csv` a `seeds.npz` a přepočítá doplňkový experiment, finále a rozšíření. `--single` spustí původní vývojový běh. Parametry hlavní části: `--budget 1000 --games 4 10 20 --runs 10 --test-games 200 --seed 2026 --output cesta`. Při pokračování s nestandardním rozpočtem je nutné zadat stejný rozpočet. Pro férové srovnání volte k jako dělitele rozpočtu. Doplňkový experiment vyžaduje minimálně 24 her.

Pro již naměřené standardní výsledky je k dispozici `uv run python simulacni-uloha/reseni.py --integrate-only`. Ze stávajících dat vytvoří `reseni.json`, `souhrn.csv` a graf jednotlivých běhů bez hraní nových her.

### Kontrola úplné reprodukovatelnosti integrační verze

Z kořene repozitáře lze provést úplný přepočet do samostatné složky, aby se nepřepsaly odevzdávané výsledky:

```bash
uv sync --locked
uv run pytest simulacni-uloha
uv run python simulacni-uloha/reseni.py --output kontrolni_vystupy
```

Nepoužívejte `--quick`, `--finish-only`, `--main-only` ani `--integrate-only`, pokud ověřujete kompletní přepočet od začátku. Po dokončení porovnejte nově vytvořené `runs.csv`, `summary.csv`, `history.csv`, `test_games.csv`, `seed_experiment.csv`, `seed_summary.csv`, `final_selection.csv`, `final_results.csv`, `final_games.csv`, `souhrn.csv`, `reseni.json`, `poradatel.json` a sady seedů s původními výstupy v `simulacni-uloha/vystupy/`. U finálního řešení očekáváme CEM, $k=4$, běh 8, 1 000 her kontroly, průměr 147,605 a odhad 142. Číselné výsledky musí odpovídat dokumentaci (s přiměřenou tolerancí pro numerické rozdíly); grafy se mohou mírně lišit vykreslením. Výsledky kontroly necommitujte jako další sadu výstupů. Plný přepočet integrační verze zatím nebyl ověřen; ověřeny byly automatické testy, zkrácený běh a přepočet uloženého řešení.

## 1. Účelová funkce

Simulátor `simulator.py` nebyl upraven. Deska má 6 sloupců a 12 řádků, maximálně 500 dílků. Hráč pro každý dílek maximalizuje skóre tahu $s = \sum_{i=0}^7 w_i f_i$. Rysy jsou výška dopadu, erodované buňky, přechody v řádcích, přechody ve sloupcích, díry, studny, hloubka děr a řádky s dírami (v tomto pořadí).

Optimalizujeme $J(\mathbf{w}) = \mathbb{E}[R(\mathbf{w}, S)]$, kde $R$ je počet smazaných řad a $S$ náhodný seed hry. Odhad účelové funkce je $J_k(\mathbf{w}) = \frac{1}{k}\sum_{i=1}^k R(\mathbf{w}, s_i)$. Pro pevné váhy a seed je hra deterministická. Výběr tahu je diskrétní, proto je funkce vah po částech konstantní a není vhodná pro běžné gradientní metody. Náhodné sekvence dílků způsobují rozdílné výsledky na různých hrách.

U všech metod hledáme velikosti vah v $[0, 1]$ se znaménky $(-1, +1, -1, -1, -1, -1, -1, -1)$. Jde o naše omezení prostoru podle očekávaného významu rysů, nikoli podmínku zadání. Kladné přenásobení všech vah matematicky zachovává pořadí tahů (s možnou výjimkou numerických shod); prostor tedy obsahuje redundantní směry. Aby různé délky téhož směru nezkreslovaly průměrování elit ani škálu kroku, promítáme velikosti vah $u_i = |w_i| \ge 0$ na **jednotkový simplex** ($\sum_{i=0}^7 u_i = 1,\; u_i \in [0,1]$): libovolný vektor $\mathbf{w} \neq \mathbf{0}$ v daném oktantu má součet $C = \sum_i |w_i| > 0$ a vydělení $\tilde{\mathbf{w}} = \mathbf{w}/C$ zachovává pořadí všech tahů beze ztráty jediné strategie. Omezení znamének může vyloučit neintuitivní kombinace, ale odpovídá fyzice Tetrisu (i neomezené běhy dávají tatáž znaménka).

## 2. Optimalizační metody a nastavení

Všechny metody v hlavním experimentu používají generace-sdílené seedy (CRN – společná sada $k$ her uvnitř generace, ale čerstvé hry v další generaci) a `10 %` rozpočtu (`100` her) jako interní holdout ověření vrácených vah uvnitř rozpočtu `1 000` her:

| Metoda | Nastavení |
|---|---|
| Random Search (`random_search.py`) | Rovnoměrné vzorkování na jednotkovém simplexu (`Exponential(1)` normalizované na $\|\mathbf{w}\|_1 = 1$), dávky po 5 kandidátech (`900` her + `100` holdout). |
| CEM (`cem.py`) | Diagonální normální rozdělení na simplexu, střed $1/8$, počáteční SD $0{,}12$, populace 14, elita 30 %, $\alpha=0{,}7$, klesající šumové dno $\max(0{,}015,\; 0{,}08\cdot 0{,}85^g)$. Vrací **distribuční střed** ověřený na `100` holdout hrách. |
| CMA-ES (`cma_es.py`) | Vlastní implementace NumPy: populace 10, 5 rodičů s logaritmickými vahami, latentní střed $1/8$ (`0,125`), krok $\sigma=0{,}25$, adaptace plné kovariance a kroku pomocí evolučních cest, odraz na $[0, 1]$ a projekce na simplex. Vrací **distribuční střed** ověřený na `100` holdout hrách. |
| Optuna TPE (`tpe.py`) | Bayesovská optimalizace `TPESampler` (`n_startup_trials=20`) v $[0,1]^8$ s projekcí na simplex (`900` her + `100` holdout na nejlepšího kandidáta); každý kandidát dostává vlastní blok $k$ her (nesdílí jednu sadu napříč dávkou). |

Random Search nevyužívá předchozí vyhodnocení. CEM a CMA-ES vrací distribuční střed (odolnější vůči šumu než jediný nejšťastnější vzorek) a všechny metody své finální váhy nestranně přeměří na vyhrazených `100` holdout hrách. V hlavním srovnání navíc hodnotíme metody včetně jejich schématu přidělování her při stejném rozpočtu `1 000` her: populační metody (`CEM`, `CMA-ES`, dávkový `Random Search`) sdílí blok $k$ her v rámci jedné generace/dávky, zatímco sekvenční `Optuna TPE` hodnotí každého kandidáta na vlastním bloku $k$ seedů.

Referenční váhy podle zadání: Dellacherie `[-1, 1, -1, -1, -4, -1, 0, 0]`; BCTS `[-12.63, 6.60, -9.22, -19.77, -13.08, -10.49, -1.61, -24.04]`. Referenční váhy nejsou optimalizovány.

## 3. Rozpočet a metodika hlavního experimentu

Každý optimalizační běh má nejvýše 1 000 her; započítáváme každou simulaci včetně opakování stejného seedu a závěrečného `100`-herního holdoutu (`900` her hledání + `100` holdout = `1 000`). Třída `Evaluator` odmítne vyhodnocení překračující zbývající rozpočet. Pro srovnání zkoušíme dělitele `900` i `1 000`: $k \in \{4, 10, 20\}$ (volba $k = 4$ dává dostatek generací pro CEM v rozpočtu `900` her při přijatelném šumu díky CRN).

| Her na kandidáta (k) | Kandidátů v hledání | Generací CEM (`pop=14`) / CMA-ES (`pop=10`) |
|---:|---:|---:|
| 4 | 225 | 16 / 22 |
| 10 | 90 | 6 / 9 |
| 20 | 45 | 3 / 4 |

Každou kombinaci metody a $k$ opakujeme desetkrát, celkem 120 optimalizačních běhů. V každém opakování mají všechny metody stejné bloky optimalizačních seedů (populační metody blok sdílí pro celou generaci, `Optuna TPE` čerpá pro každý pokus další blok ze stejného plánu) a všechna řešení v bloku jsou ověřena na společných 200 nových hrách. Testovací hry nikdy nezasahují do optimalizace ani do výběru mediánového běhu; samotný výběr vítězné konfigurace a jejího reprezentativního běhu však vychází z interních holdoutů všech 120 hlavních běhů.

Hlavní experiment spotřeboval 120 000 optimalizačních her a 28 000 ověřovacích her (včetně referencí). Ověřovací skóre se při jednotlivých bězích nepoužívá k aktualizaci vah ani k výběru oficiálního výsledku.

## 4. Výsledky hlavního experimentu

Každá položka níže shrnuje deset průměrných skóre z jednotlivých běhů. SD je výběrová směrodatná odchylka mezi běhy ($\text{rozptyl} = \text{SD}^2$), nikoli SD jednotlivých her. Přesné rozptyly a všechny kvartily obsahuje `vystupy/summary.csv`. Q1 a Q3 označují 25. a 75. percentil.

### Skóre při optimalizaci (raw nejlepší vs. interní holdout)

| Metoda | k | Raw medián | Raw Q1 | Raw Q3 | Holdout medián |
|---|---:|---:|---:|---:|---:|
| Random Search | 4 | 198,88 | 182,13 | 215,06 | 106,64 |
| CEM | 4 | 266,38 | 256,81 | 274,69 | **140,03** |
| CMA-ES | 4 | 256,88 | 234,25 | 265,75 | 136,25 |
| Optuna TPE | 4 | 270,38 | 250,00 | 287,25 | 121,98 |
| Random Search | 10 | 154,75 | 134,55 | 165,83 | 113,54 |
| CEM | 10 | 187,50 | 177,03 | 200,50 | 137,37 |
| CMA-ES | 10 | 185,50 | 178,23 | 192,30 | 130,27 |
| Optuna TPE | 10 | 188,55 | 160,95 | 204,75 | 117,74 |
| Random Search | 20 | 128,28 | 119,06 | 145,29 | 119,92 |
| CEM | 20 | 154,78 | 145,16 | 160,51 | 120,54 |
| CMA-ES | 20 | 160,68 | 149,39 | 177,53 | 115,99 |
| Optuna TPE | 20 | 152,20 | 144,13 | 161,43 | 122,23 |

![Skóre při optimalizaci](vystupy/boxplot_optimalizace.png)

### Skóre na nových hrách

| Metoda | k | Medián | Q1 | Q3 | SD |
|---|---:|---:|---:|---:|---:|
| Random Search | 4 | 110,30 | 100,38 | 115,00 | 19,68 |
| **CEM** | **4** | **142,20** | **131,66** | **149,90** | **10,08** |
| CMA-ES | 4 | 133,72 | 127,59 | 136,43 | 10,38 |
| Optuna TPE | 4 | 122,13 | 115,30 | 130,30 | 14,32 |
| Random Search | 10 | 119,78 | 109,57 | 130,53 | 21,03 |
| CEM | 10 | 134,39 | 124,56 | 141,12 | 17,12 |
| CMA-ES | 10 | 144,29 | 124,25 | 156,40 | 29,29 |
| Optuna TPE | 10 | 116,92 | 100,82 | 127,85 | 21,69 |
| Random Search | 20 | 117,70 | 107,18 | 120,74 | 13,68 |
| CEM | 20 | 127,81 | 118,92 | 135,91 | 18,79 |
| CMA-ES | 20 | 119,07 | 115,51 | 125,86 | 9,48 |
| Optuna TPE | 20 | 119,28 | 111,93 | 123,08 | 10,68 |
| Dellacherie | – | 138,28 | 136,36 | 146,17 | 8,11 |
| BCTS | – | 153,42 | 151,16 | 158,11 | 6,15 |

![Skóre na nových hrách](vystupy/boxplot_test.png)


Na nových hrách dosahuje **CMA-ES při `k=10`** po započtení poslední generace nejvyššího testovacího mediánu (`144,29`), ovšem s velkým rozptylem mezi běhy (`SD = 29,29`) a nižším interním holdoutem (`130,27`), kdežto **CEM na simplexu při `k=4`** kombinuje nejvyšší interní holdout (`140,03`), vyrovnaný výkon na testech (medián **`142,20`**, `SD = 10,08`) a nejnižší meziběhovou variabilitu. Při `k=4` činí průměrný párový rozdíl `CEM − CMA-ES` **`+9,99` řádku** (95% t-interval `[+0,41; +19,58]`, $p = 0{,}043$), kdežto při `k=10` je rozdíl `CEM − CMA-ES` neprůkazný (`−3,94`, 95% CI `[−25,28; +17,40]`, $p = 0{,}686$).

Rozdíl dvou testovacích mediánů (`142,20` vs. `138,28`) zároveň nestačí k závěru, že `CEM` jako metoda typicky poráží Dellacherieho: napříč deseti hlavními běhy při `k=4` je průměrný párový náskok `CEM − Dellacherie` jen **`+0,50` řádku** (95% t-interval `[−7,55; +8,55]`, $p = 0{,}891$). Metoda je tedy v rozpočtu `1 000` her v průměru srovnatelná s Dellacheriem, přičemž teprve konkrétní reprezentativní běh vybraný dle interního holdoutu jej v sekci 6 překoná.

### Vliv počtu her a nadhodnocení skóre

| Metoda | k=4 (raw−test) | k=10 (raw−test) | k=20 (raw−test) | Holdout−test (`k=4`) |
|---|---:|---:|---:|---:|
| Random Search | +94,20 | +40,12 | +16,36 | −3,11 |
| CEM | +128,91 | +58,85 | +21,82 | −1,95 |
| CMA-ES | +129,60 | +37,86 | +37,39 | +2,35 |
| Optuna TPE | +143,26 | +68,17 | +29,88 | −1,86 |

Tabulka udává medián rozdílu raw maxima a testovacího průměru (`raw−test`), resp. holdout odhadu a testovacího průměru (`Holdout−test`). U `CEM` a `CMA-ES` patří `raw` maximum jednomu z kandidátů v historii hledání (hodnocenému na $k$ hrách), nikoli vrácenému distribučnímu středu — rozdíl `raw − test` tedy ukazuje, o kolik by přestřelilo odevzdání nejlepšího jednotlivce z průběhu hledání, zatímco věrnost odhadu *týchž* vrácených vah měří sloupec `Holdout − test`.

![Nadhodnocení](vystupy/boxplot_rozdil.png)

![Vliv počtu her](vystupy/vliv_poctu_her.png)

![Průběh optimalizace](vystupy/prubeh_optimalizace.png)

![Průběhy jednotlivých běhů](vystupy/prubehy_jednotlivych_behu.png)

S rostoucím $k$ výrazně klesá raw nadhodnocení (`+128,9` při $k=4$ na `+21,8` při $k=20$), ale při pevném rozpočtu `1 000` her větší $k$ ořeže počet generací CEM ze 16 na 3 a testovací medián klesá (`142,20` $\to$ `134,39` $\to$ `127,81`). Naopak kombinace **`k=4` + generace-CRN + vracení distribučního středu + `100` holdout her** eliminuje nadhodnocení na pouhých `-1,95` až `+2,35` řádku a zároveň zachová maximum generací.

## 5. Vlastní experiment: pevné a měnící se seedy

**Otázka:** Zlepší pravidelná změna společných seedů mezi generacemi CMA-ES schopnost generalizace?

V každém z deseti párových opakování mají obě varianty stejný počáteční stav RNG optimalizátoru a stejný rozpočet. Populace má 10 kandidátů, každý se hodnotí na 20 hrách. Čtyři generace spotřebují 800 her. Z nejlepších pěti naměřených kandidátů vybíráme vítěze na 40 dalších společných hrách (200 her). Přehodnocení je součástí limitu 1 000 her. Výsledné váhy hodnotíme na dalších 200 hrách, společných pro obě varianty daného opakování. Pevná varianta používá stejnou sadu v každé generaci; měnící se varianta vždy novou sadu. Skóre kandidátů z různých generací měnící se varianty nejsou přímo srovnatelná, proto je společné přehodnocení důležité. Ani ono ale nezaručuje, že se na užší seznam dostanou nejlepší skutečné kandidáty.

| Ukazatel | Pevné seedy | Měnící se seedy |
|---|---:|---:|
| Průměr testovacího skóre | 124,40 | 126,71 |
| Medián | 127,45 | 123,16 |
| Q1 | 114,99 | 107,60 |
| Q3 | 132,74 | 147,44 |
| SD mezi běhy | 12,50 | 20,39 |
| Medián nadhodnocení po přehodnocení | 13,90 | 5,42 |

![Pevné a měnící se seedy](vystupy/seed_experiment.png)

Měnící se seedy snížily medián nadhodnocení po přehodnocení (z 13,90 na 5,42) a lehce zvýšily průměr (`+2,30` řádku, 95% párový t-interval `−8,68` až `13,29`), ale z deseti opakování při pouhých 4 generacích (`k=20`) není rozdíl statisticky průkazný. Tento experiment izoluje změnu seedů při stejném přehodnocení; oproti hlavnímu experimentu mění i rozdělení rozpočtu a vrací nejlepšího kandidáta místo distribučního středu.

## 6. Výběr finálních vah a nezávislá kontrola

Aby byl přísně dodržen limit `1 000` her na získání finálního vektoru vah (pravidlo `vyber` ze šablony bez výběru podle testovacích dat), vybíráme konfiguraci s nejvyšším mediánem interního holdoutu (`CEM, k=4`, holdout medián `140,03`) a z ní **mediánový běh (`CEM, k=4, běh 8`, interní holdout `136,94`)**. V `vystupy/final_selection.csv` pro srovnání uchováváme i informační žebříček finalistů (`CMA-ES, k=10, běh 3` měl na 300 výběrových hrách `174,86`), ten však nepoužíváme k výběru odevzdávaných vah. Následuje 1 000 dosud nepoužitých her pro naše vybrané váhy, BCTS a Dellacherie.

Výsledný vektor (plná přesnost z `poradatel.json` a `reseni.json`):

```text
[-0.09650953123434984, 0.059507599589749126,
 -0.12251044686455118, -0.27466655217635166,
 -0.16738647620092062, -0.09780561774789556,
 -0.059047656411568665, -0.12256611977461337]
```

Největší váhu mají přechody ve sloupcích a díry. Funkce `kontrola()` ověřuje váhy na stejné finální sadě 1 000 her. V `reseni.json` a `souhrn.csv` jsou účelová a kontrolní skóre záporné průměry řad podle konvence šablony, ve které se minimalizuje.

| Metoda | N | Průměr | Medián jednotlivých her | SD | SE | Dolní jednostranná 95% mez | Predikční mez (100 her) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Vlastní váhy | 1000 | 147,605 | 120,0 | 100,358 | 3,174 | 142,384 | 130,290 |
| Dellacherie | 1000 | 133,234 | 107 | 91,801 | 2,903 | 128,459 | 117,396 |
| BCTS | 1000 | 150,662 | 121 | 100,684 | 3,184 | 145,424 | 133,291 |

Vlastní vybrané váhy mají o 10,79 % vyšší průměr než Dellacherie a dosahují na 98,0 % výkonu BCTS. Díky společným seedům počítáme v `spolecne_hry.csv` rozdíly $D_i = R(\text{vlastní}, s_i) - R(\text{reference}, s_i)$ a párové t-intervaly:

| Porovnání | Průměrný rozdíl | 95% párový interval | $p$-hodnota |
|---|---:|---:|---:|
| Vlastní − Dellacherie | +14,371 | +6,35 až +22,39 | 0,00046 |
| Vlastní − BCTS | −3,057 | −11,23 až +5,12 | 0,463 |

Oproti Dellacherie je zlepšení konkrétního vybraného vektoru statisticky vysoce průkazné; oproti BCTS není rozdíl statisticky průkazný, ale 95% interval spolehlivosti `[−11,23; +5,12]` stále připouští i prakticky znatelnou ztrátu.

### Rozpočet celého výběru

| Fáze | Počet simulací |
|---|---:|
| Hlavní optimalizace (120 × 1000) | 120 000 |
| Vývojové ověření hlavní části (140 × 200) | 28 000 |
| Doplňková optimalizace + ověření (20 × 1000 + 20 × 200) | 24 000 |
| Informační výběr finalistů (14 × 300, mimo oficiální výběr) | 4 200 |
| Finální ověření tří strategií ($3 \times 1\,000$) | 3 000 |
| Rozšíření (společné hry, ablace, jiné desky a GIFy) | 15 502 |
| **Celkem** | **194 702** |

Každý ze 140 porovnávaných optimalizačních běhů splňuje limit 1 000 her a odevzdaný vektor pochází čistě z jednoho 1 000herního běhu bez nahlížení do testovacích či finálních her; výběr samotné konfigurace `(CEM, k=4)` a jejího mediánového běhu však využívá interní holdouty všech 120 hlavních běhů.

## 7. Číslo pro pořadatele

Očekávaný průměr odhadujeme jako 147,605. Výběrová směrodatná odchylka 100,358 dává standardní chybu $\mathrm{SE} = s/\sqrt{n} = 3{,}1736$. Jednostranná dolní 95% mez očekávaného průměru je:

$L = 147{,}605 - 1{,}645 \cdot 3{,}1736 = 142{,}3844$.

**Pořadateli posíláme výše uvedené vlastní váhy a odhad 142 řádků za hru** (zaokrouhlení dolů, uloženo v `vystupy/poradatel.json`). Jde o mez spolehlivosti *dlouhodobého* očekávaného průměru ($M \to \infty$), nikoli o 95% jistotu na krátkém konečném turnaji. Pro turnaj délky $M = 100$ her dává bootstrapové převzorkování (50 000 opakování z 1 000 finálních her) pád průměru pod `142` zhruba ve **`29,3 %` turnajů** — volbou `142` tedy při neznámé délce turnaje toto riziko penalizace přijímáme; při požadavku max. 5% rizika na 100herním turnaji je nutné poslat opatrnější predikční mez `130` ($\bar{r} - 1{,}645\,s\sqrt{1/1000 + 1/100}$, bootstrapové riziko pod `130` je `4,0 %`).

V konkrétním vybraném běhu (`CEM, k=4, běh 8`) je nutné odlišit dva různé zdroje odchylky:
1. **Past maxima z historie (`281,25` vs. `108,50` / `147,605`):** skóre `281,25` patří jednomu nejšťastnějšímu kandidátovi na 4 hrách v průběhu hledání, nikoli odevzdanému distribučnímu středu (ten na týchž 4 seedech uhrál `108,50` řad) — odesláním raw maxima z historie bychom nadhodnotili skutečný průměr o `133,6` řádku (`+90,5 %`).
2. **Dva nestranné odhady týchž odevzdaných vah (`136,94` vs. `147,605`):** interní 100herní holdout (`136,94`) a nezávislý 1 000herní finální test (`147,605`) hodnotí tentýž výsledný vektor vah.

## 8. Rozšíření (`rozsireni.py`)

* **Společné hry (`vystupy/spolecne_hry.csv`):** Při stejném počtu `N = 1 000` her na strategii snižuje párování (CRN) proti Dellacheriemu směrodatnou chybu z nepárové hodnoty `4,30` na párovou `4,09` řádku (**`5,0 %`** snížení SE, $p = 0{,}00046$; proti BCTS z `4,50` na `4,17`, tj. **`7,3 %`**). Samotné párování tedy v Tetrisu přináší mírný zisk, protože po několika tazích se trajektorie obou strategií na stejném seedu rozejdou do odlišných stavů desky a korelace výsledných skóre zůstává nízká (`r = 0,098` s Dellacheriem, `r = 0,141` s BCTS). Při rozdělení sady na dvě nezávislé poloviny po `500` hrách roste SE proti Dellacheriemu na `6,13` ($p = 0{,}059$, neprůkazné; oproti párovému SE `5,75` na stejných 500 hrách jde především o efekt polovičního počtu her $\sqrt{2}$). Pro rozlišení rozdílu $\Delta = 20$ řad se silou 80 % stačí ~328–341 společných her, pro $\Delta = 10$ je potřeba ~1 311–1 362 her.
* **Méně rysů – ablace (`vystupy/ablace_rysu.csv`, `vystupy/ablace_rysu.png`):** Vynulování jednotlivých vah na `500` hrách (plný model `146,43 ± 4,47`) ukazuje, že nejkritičtější jsou `studny` (`−92,32` řad), `prechody_radku` (`−70,15`) a `prechody_sloupcu` (`−55,49`). Naopak vynulování `erodovane` neubralo téměř nic (`−0,06`, na `146,38`), zatímco redukce jen na 4 rysy (`jen_top_4_rysu`) srazila výkon na `38,41`.
* **Jiná deska (`vystupy/jina_deska.csv`, `vystupy/jina_deska.png`):** Na `500` hrách dosáhly naše váhy na užší desce `5×12` průměru `86,78` (BCTS `91,00`, Dellacherie `89,88`), na vyšší `6×16` `209,37` (BCTS `234,51`) a na větší `8×16` `241,27` (těsně u stropu 500 dílků jako BCTS `243,78` a Dellacherie `240,93`).
* **Animace (GIF):** Z finálních 1 000 her jsou vygenerovány animace nejlepší hry (`333` řad, 500 dílků, seed `8755387977`) a nejkratší prohrané hry (`6` řad, seed `10706941359`):

| Nejlepší hra (`333` řad) | Prohraná hra (`6` řad) |
|---|---|
| ![Nejlepší hra](vystupy/animace_nejlepsi_hra.gif) | ![Prohraná hra](vystupy/animace_prohrana_hra.gif) |

![Ablace rysů](vystupy/ablace_rysu.png)
![Přenos na jinou desku](vystupy/jina_deska.png)

## 9. Kontroly, soubory a omezení

Automatické testy (`testy/test_evaluation.py` a `testy/test_simulace.py`) kontrolují projekci `to_simplex`, rozložení vektorových dávek, účtování her, odmítnutí překročeného rozpočtu, odmítnutí překryvu seedů, determinismus simulátoru, reprodukovatelnost `random_search`, `cem`, `cma_es` (včetně aktualizace středu v poslední úplné generaci) a `optuna_tpe`, přípustnost i přepočet `vystupy/reseni.json`, odhalení pokažených vah (`test_chybne_reseni`) a škálovací invarianci (`test_skalovaci_invariance`). Simulátor je bajtově totožný s dodaným souborem.

- `reseni.py`: hlavní experiment, souhrny, grafy a spuštění finále.
- `s05_io.py`: rozhraní šablony pro přípustnost, kontrolu, výběr, ukládání a načítání výsledků. Povinné výstupy jsou `vystupy/reseni.json` a `vystupy/souhrn.csv`.
- `evaluation.py`, `random_search.py`, `cem.py`, `cma_es.py`, `tpe.py`: vyhodnocení na simplexu a 4 metody.
- `finale.py`, `rozsireni.py`: doplňkový experiment, výběr mediánem v limitu `1 000` her, finální test a rozšíření.
- `vystupy/reseni.json`, `poradatel.json`, `runs.csv`, `summary.csv`, `final_results.csv`, `spolecne_hry.csv`, `ablace_rysu.csv`, `jina_deska.csv` a grafy/GIFy.

## 10. Závěr a otázky k obhajobě

V rozpočtu `1 000` her při sjednocení na jednotkový simplex, generace-CRN, vracení distribučního středu a `10 %` holdoutu dosahuje **CEM při `k=4`** nejvyššího interního holdoutu (`140,03`) a vyrovnaného testovacího skóre (`142,20`, průkazně nad CMA-ES při `k=4`), zatímco opravená `CMA-ES` při `k=10` dosahuje nejvyššího testovacího mediánu (`144,29`) za cenu podstatně většího rozptylu mezi běhy (`SD = 29,29`). Vybraný mediánový běh (`CEM, k=4, běh 8`) dosahuje na `1 000` nových hrách `147,605` (průkazně nad Dellacherieho váhami a bodově vyrovnaně s BCTS, byť 95% CI stále připouští ztrátu), konzervativní odhad pro dlouhodobý průměr je `142` řad (~29 % riziko srážky na 100herním turnaji) a pro krátký 100herní turnaj `130` řad (~4–5 % riziko).

Při rozpočtu `300` her lze spustit např. `uv run python simulacni-uloha/reseni.py --budget 300 --games 4 10 --main-only --output simulacni-uloha/vystupy_300` (pro `CEM` je vhodné zmenšit populaci např. na `8`, aby zůstalo ~7 generací + 30 holdout her). Pro změnu desky stačí předávat `sirka` do `test_scores` a `hraj`, jak ukazuje rozšíření výše. Potřebný počet her pro rozlišení dvou strategií je $n \approx (2{,}802 \cdot \text{SD}(D)/\Delta)^2$ (pro $\Delta=20$ cca 330 společných her) a výběrové zkreslení odpovídá přechodu z validační sady na testovací v ML nebo z fáze II do fáze III klinických studií v medicíně.

### Kolik nových her potřebujeme pro porovnání dvou strategií?

Obě strategie hodnotíme na stejných nových seedech. Pro každý seed spočteme párový rozdíl $D_i = R(\text{vlastní}, s_i) - R(\text{BCTS}, s_i)$. Pro plánování počtu her použijeme normální aproximaci oboustranného 95% intervalu spolehlivosti. Jeho požadovaná poloviční šířka $h$ je přibližně

$h \approx 1{,}96 \,\mathrm{SD}(D)/\sqrt{n}$,

odkud po úpravě a zaokrouhlení nahoru dostaneme

$n \approx \lceil (1{,}96 \cdot \mathrm{SD}(D)/h)^2 \rceil$.

Z `vystupy/final_games.csv` pro 1 000 společných seedů vychází průměrný rozdíl −3,057 řádku a výběrová směrodatná odchylka párových rozdílů $\mathrm{SD}(D) = 131{,}7267$ řádku. Současný 95% párový t-interval je přibližně $[-11{,}23;\ +5{,}12]$, takže rozdíl mezi vlastními vahami a BCTS není statisticky průkazná.

| Požadovaná poloviční šířka $h$ (řádky) | Potřebný počet nových společných seedů $n$ | Celkový počet her obou strategií ($2n$) |
|---:|---:|---:|
| 10 | 667 | 1 334 |
| 5 | 2 667 | 5 334 |
| 3,057 | 7 133 | 14 266 |
| 2 | 16 665 | 33 330 |

Pokud chceme poloviční šířku intervalu přibližně stejnou jako absolutní velikost pozorovaného rozdílu 3,057 řádku, potřebujeme $n \approx \lceil (1{,}96 \cdot 131{,}7267 / 3{,}057)^2 \rceil = 7\,133$ nových společných seedů, tedy asi 7 100 her na každou strategii. Jde o odhad velikosti celé nové ověřovací sady, nikoliv o 7 133 her navíc k již odehraným 1 000 hrám.

Tento výpočet je plánováním přesnosti intervalu, nikoli zárukou statistické významnosti: skutečný rozdíl průměrů ani budoucí rozptyl neznáme. Pokud by nový naměřený rozdíl zůstal −3,057 řádku, při této šířce by horní mez byla přibližně nulová. Pro plánování testu s požadovanou statistickou silou by bylo nutné stanovit také minimální relevantní rozdíl a požadovanou sílu. Další hry zde nebyly simulovány; tabulka je pouze odhad z existujících dat. Čím menší rozdíl chceme rozlišit, tím více her potřebujeme.

### Podobné situace v jiných oborech

Obdobnou situaci vidíme ve strojovém učení při výběru modelu podle validační sady a následném hodnocení na nedotčené testovací sadě nebo při volbě parametrů medicínského modelu na vývojových datech a jeho nezávislé validaci.
