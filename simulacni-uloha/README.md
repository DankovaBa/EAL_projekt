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

Další možnosti: `--main-only` provede hlavní experiment; `--finish-only` využije existující `runs.csv` a `seeds.npz` a přepočítá doplňkový experiment a finále. `--single` spustí původní vývojový běh. Parametry hlavní části: `--budget 1000 --games 5 10 20 --runs 10 --test-games 200 --seed 2026 --output cesta`. Při pokračování s nestandardním rozpočtem je nutné zadat stejný rozpočet. Pro férové srovnání volte k jako dělitele rozpočtu. Doplňkový experiment vyžaduje minimálně 24 her. Pro již naměřené standardní výsledky je k dispozici `uv run python simulacni-uloha/reseni.py --integrate-only`: doplní `reseni.json` a `souhrn.csv` bez nových simulací. Oba soubory jsou již přiloženy.

### Kontrola úplné reprodukovatelnosti integrační verze

Z kořene repozitáře lze provést úplný přepočet do samostatné složky, aby se nepřepsaly odevzdávané výsledky:

```bash
uv sync --locked
uv run pytest simulacni-uloha
uv run python simulacni-uloha/reseni.py --output kontrolni_vystupy
```

Nepoužívejte `--quick`, `--finish-only`, `--main-only` ani `--integrate-only`, pokud ověřujete kompletní přepočet od začátku. Po dokončení porovnejte nově vytvořené `runs.csv`, `summary.csv`, `history.csv`, `test_games.csv`, `seed_experiment.csv`, `seed_summary.csv`, `final_selection.csv`, `final_results.csv`, `final_games.csv`, `souhrn.csv`, `reseni.json`, `poradatel.json` a sady seedů s původními výstupy v `simulacni-uloha/vystupy/`. U finálního řešení očekáváme CMA-ES, k=5, běh 6, 1 000 her kontroly, průměr 154,938 a odhad 149. Číselné výsledky musí odpovídat dokumentaci (s přiměřenou tolerancí pro numerické rozdíly); grafy se mohou mírně lišit vykreslením. Výsledky kontroly necommitujte jako další sadu výstupů. Plný přepočet integrační verze zatím nebyl ověřen; dosud byly ověřeny automatické testy, zkrácený běh a přepočet uloženého řešení.


## 1. Úloha a proměnné – účelová funkce

Simulátor `simulator.py` nebyl upraven. Deska má 6 sloupců a 12 řádků, maximálně 500 dílků. Hráč pro každý dílek maximalizuje skóre tahu s = Σ w_i f_i. Rysy jsou výška dopadu, erodované buňky, přechody v řádcích, přechody ve sloupcích, díry, studny, hloubka děr a řádky s dírami (v tomto pořadí).

Optimalizujeme J(w) = E[R(w,S)], kde R je počet smazaných řad a S náhodný seed hry. Odhad účelové funkce je J_k(w) = (1/k) Σ R(w,s_i). Pro pevné váhy a seed je hra deterministická. Výběr tahu je diskrétní, proto je funkce vah po částech konstantní a není vhodná pro běžné gradientní metody. Náhodné sekvence dílků způsobují rozdílné výsledky na různých hrách.

U všech metod hledáme velikosti vah v [0,1] se znaménky (−,+,−,−,−,−,−,−). Jde o naše omezení prostoru podle očekávaného významu rysů, nikoli podmínku zadání. Kladné přenásobení všech vah matematicky zachovává pořadí tahů (s možnou výjimkou numerických shod); prostor tedy obsahuje redundantní směry. Nenormalizujeme vektory, takže některé kandidáty mohou představovat stejnou strategii. Alternativou je normalizace nenulových vektorů. Omezení znamének může vyloučit lepší řešení.

## 2. Metody a nastavení

| Metoda | Nastavení |
|---|---|
| Random Search | Rovnoměrné vzorkování velikostí vah v [0,1], dávky po 5 kandidátech. |
| CEM (Cross-Entropy Method) | Diagonální normální rozdělení, střed 0,5, počáteční SD 0,3, populace 10, elita 30 % (alespoň dva, pokud lze), koeficient aktualizace 0,6, minimální SD 0,05, ořez na [0,1]. |
| CMA-ES | Vlastní implementace NumPy: populace 10, 5 rodičů s logaritmickými vahami, počáteční střed 0,5, krok σ=0,3, jednotková kovariance. Adaptace středu, plné kovariance a kroku pomocí evolučních cest, odraz na hranicích [0,1], adaptace v latentním prostoru. Nejde o přesnou implementaci knihovny pycma. |

Random Search nevyužívá předchozí vyhodnocení. CEM se učí střed a rozptyl jednotlivých parametrů z elitních kandidátů. CMA-ES navíc adaptuje kovarianci a globální krok. Hlavní experiment vrací kandidáta s nejvyšším naměřeným průměrem, při shodě prvního z nich. Poslední neúplná generace se započítává.

Referenční váhy podle zadání: Dellacherie `[-1, 1, -1, -1, -4, -1, 0, 0]`; BCTS `[-12.63, 6.60, -9.22, -19.77, -13.08, -10.49, -1.61, -24.04]`. Referenční váhy nejsou optimalizovány.

## 3. Rozpočet a metodika hlavního experimentu

Každý optimalizační běh má nejvýše 1 000 her; započítáváme každou simulaci včetně opakování stejného seedu. Třída `Evaluator` odmítne vyhodnocení překračující zbývající rozpočet. Vektorové rozhraní simulátoru používáme k dávkovému vyhodnocení bez změny ceny her.

| Her na kandidáta (k) | Kandidátů | Generací CEM/CMA-ES |
|---:|---:|---:|
| 5 | 200 | 20 |
| 10 | 100 | 10 |
| 20 | 50 | 5 |

Každou kombinaci metody a k opakujeme desetkrát, celkem 90 optimalizačních běhů. V každém opakování mají všechny metody stejné optimalizační seedy; menší k používá prefix stejné sady. Všechna řešení v bloku jsou následně ověřena na společných 200 nových hrách. Optimalizační a ověřovací sady se nepřekrývají, různé bloky mají různé seedy. Generátory optimalizátorů mají oddělené seedy podle metody a opakování; pro různé k se použije stejný počáteční stav generátoru dané metody. Jde o deset nezávislých bloků s párovým porovnáním uvnitř bloku, nikoli o 90 navzájem nezávislých pozorování.

Hlavní experiment spotřeboval 90 000 optimalizačních her a 22 000 ověřovacích her (včetně referencí). Ověřovací skóre se při jednotlivých optimalizačních bězích nepoužívá k aktualizaci vah. V původním vývojovém výběru se využilo k sestavení seznamu finalistů; tento seznam zachováváme pro srovnání. Oficiální pravidlo `vyber` v integrační verzi kontrolní skóre nečte. Finální odhad vychází z další samostatné sady.

## 4. Výsledky hlavního experimentu

Každá položka níže shrnuje deset průměrných skóre z jednotlivých běhů. SD je výběrová směrodatná odchylka mezi běhy (rozptyl = SD²), nikoli SD jednotlivých her. Přesné rozptyly a všechny kvartily obsahuje `vystupy/summary.csv`. Q1 a Q3 označují 25. a 75. percentil.

### Skóre při optimalizaci

| Metoda | k | Medián | Q1 | Q3 | SD |
|---|---:|---:|---:|---:|---:|
| Random Search | 5 | 202.80 | 186.30 | 217.45 | 21.77 |
| CEM | 5 | 263.90 | 235.80 | 288.50 | 36.65 |
| CMA-ES | 5 | 224.10 | 207.05 | 241.10 | 19.35 |
| Random Search | 10 | 164.60 | 150.03 | 177.43 | 21.15 |
| CEM | 10 | 198.10 | 185.90 | 206.97 | 12.49 |
| CMA-ES | 10 | 190.20 | 180.70 | 201.32 | 16.64 |
| Random Search | 20 | 145.68 | 140.74 | 150.15 | 9.35 |
| CEM | 20 | 151.90 | 146.10 | 167.66 | 17.95 |
| CMA-ES | 20 | 153.72 | 144.44 | 162.34 | 15.93 |

![Skóre při optimalizaci](vystupy/boxplot_optimalizace.png)

### Skóre na nových hrách

| Metoda | k | Medián | Q1 | Q3 | SD |
|---|---:|---:|---:|---:|---:|
| Random Search | 5 | 116.00 | 108.99 | 121.67 | 9.98 |
| CEM | 5 | 125.32 | 106.22 | 138.93 | 19.86 |
| CMA-ES | 5 | 133.20 | 114.84 | 148.13 | 20.05 |
| Random Search | 10 | 118.50 | 99.99 | 122.13 | 19.27 |
| CEM | 10 | 125.61 | 120.57 | 137.74 | 10.52 |
| CMA-ES | 10 | 130.15 | 121.46 | 135.44 | 11.09 |
| Random Search | 20 | 114.55 | 107.86 | 119.22 | 15.02 |
| CEM | 20 | 127.88 | 124.49 | 130.95 | 10.57 |
| CMA-ES | 20 | 133.05 | 122.11 | 138.20 | 12.01 |
| Dellacherie | – | 135.53 | 135.07 | 138.21 | 5.45 |
| BCTS | – | 148.71 | 145.48 | 155.76 | 6.62 |

![Skóre na nových hrách](vystupy/boxplot_test.png)


CEM má nejvyšší medián při ladění pro k=5 a k=10; při k=20 je mírně lepší CMA-ES. Na nových hrách má CMA-ES nejvyšší medián ze tří optimalizátorů pro všechna k, následuje CEM a Random Search. Žádná konfigurace nepřekonala medián BCTS ani Dellacherie v této fázi. Výsledky samotných optimalizátorů tedy nelze posuzovat jen podle jejich nejlepšího naměřeného skóre.

Například pro k=20 činí průměrný párový rozdíl CMA-ES minus CEM 5,17 řádku, s přibližným 95% t-intervalem −4,47 až 14,81. Převaha CMA-ES není v tomto porovnání statisticky průkazná. Adaptace plné kovariance může pomoci využít vztahy mezi vahami, ale data sama nedokazují příčinu pozorovaného pořadí.

### Vliv počtu her a nadhodnocení skóre

| Metoda | k=5 | k=10 | k=20 |
|---|---:|---:|---:|
| Random Search | 91,07 | 49,93 | 29,13 |
| CEM | 142,12 | 63,71 | 30,36 |
| CMA-ES | 85,91 | 59,33 | 29,91 |

Tabulka udává medián rozdílu optimalizačního a ověřovacího průměru v rámci jednotlivých běhů. Nejde o rozdíl dvou samostatných mediánů.

![Nadhodnocení](vystupy/boxplot_rozdil.png)

![Vliv počtu her](vystupy/vliv_poctu_her.png)

![Průběh optimalizace](vystupy/prubeh_optimalizace.png)

S rostoucím k výrazně klesá nadhodnocení, zatímco mediány na nových hrách se mění málo. Malé k umožní vyzkoušet více kandidátů, ale zvyšuje šum odhadu a riziko výběru kandidáta přizpůsobeného malé pevné sadě her. CEM při k=5 dosáhne mediánu 263,90 při ladění a pouze 125,32 na nových hrách. Zvyšování k omezuje i počet generací, proto nemusí vést k vyšší kvalitě vah. CMA-ES při k=20 má podobný testovací medián jako k=5 (133,05 vs. 133,20), ale nižší SD mezi běhy (12,01 vs. 20,05). Rostoucí křivka nejlepšího skóre při ladění není dokladem zlepšování skutečného výkonu.

![Konvergence všech jednotlivých běhů](vystupy/prubehy_jednotlivych_behu.png)

## 5. Vlastní experiment: pevné a měnící se seedy

**Otázka:** Zlepší pravidelná změna společných seedů mezi generacemi CMA-ES schopnost generalizace?

V každém z deseti párových opakování mají obě varianty stejný počáteční stav RNG optimalizátoru a stejný rozpočet. Populace má 10 kandidátů, každý se hodnotí na 20 hrách. Čtyři generace spotřebují 800 her. Z nejlepších pěti naměřených kandidátů vybíráme vítěze na 40 dalších společných hrách (200 her). Přehodnocení je součástí limitu 1 000 her. Výsledné váhy hodnotíme na dalších 200 hrách, společných pro obě varianty daného opakování. Pevná varianta používá stejnou sadu v každé generaci; měnící se varianta vždy novou sadu. Skóre kandidátů z různých generací měnící se varianty nejsou přímo srovnatelná, proto je společné přehodnocení důležité. Ani ono ale nezaručuje, že se na užší seznam dostanou nejlepší skutečné kandidáty.

| Ukazatel | Pevné seedy | Měnící se seedy |
|---|---:|---:|
| Průměr testovacího skóre | 127,292 | 123,6145 |
| Medián | 130,2075 | 122,1225 |
| Q1 | 109,240 | 112,43625 |
| Q3 | 145,4675 | 138,32625 |
| SD mezi běhy | 19,486 | 14,721 |
| Medián nadhodnocení po přehodnocení | 18,2325 | 12,7075 |

![Pevné a měnící se seedy](vystupy/seed_experiment.png)

Měnící se seedy snížily pozorovanou SD přibližně o 24,5 % a medián nadhodnocení po přehodnocení. Průměrný párový rozdíl měnící se minus pevné seedy je −3,6775 řádku (95% t-interval −12,88 až 5,53). Z deseti opakování nelze doložit zlepšení očekávaného výkonu ani obecné snížení variability; pozorovaná stabilita je pouze náznak. Hypotéza o vyšším testovacím výkonu se nepotvrdila. Tento experiment izoluje změnu seedů při stejném přehodnocení; oproti hlavnímu experimentu mění i rozdělení rozpočtu, proto nelze rozdíl vůči hlavnímu experimentu přičíst samotným seedům.

## 6. Výběr finálních vah a nezávislá kontrola

**Oficiální výběr podle šablony.** Funkce `vyber` vybírá CMA-ES s k=5 (při jiné sadě k použije nejmenší dostupné k) a z této konfigurace běh s nejvyšším optimalizačním průměrem; při shodě rozhoduje nižší číslo běhu. Nečte `test_mean` ani finální kontrolu. Konfigurace a pravidlo byly zafixovány až při integraci po průzkumných experimentech, nejde o prospektivně stanovenou hypotézu původní studie. Pro další reprodukce je pravidlo pevné. Na uložených datech vybírá běh 6 se skóre 249,20, tedy stejný vektor jako původní vývojový postup.

**Původní vývojová analýza.** Z devíti hlavních konfigurací a dvou doplňkových variant byl podle vývojového ověřovacího skóre vybrán vždy jeden kandidát; 11 finalistů hrálo 300 společných výběrových her. Nejlepší (CMA-ES, k=5, běh 6) dosáhl 165,8667 a byl tehdy zafixován před finálním testem. Výsledky této analýzy jsou zachovány v `final_selection.csv`, ale její pořadí už neovlivňuje oficiální výběr v kódu. Protože oba postupy na uložených datech vybraly stejné váhy, ponecháváme původní 1 000 her pro vítěze, BCTS a Dellacherie. Tyto hry byly při původním výběru dosud nepoužité. Kontrola při integraci je reprodukcí původního finálního ověření, nikoliv dalším nezávislým experimentem.

`kontrola(x, sim)` rekonstruuje pevnou finální sadu z RNG seedu 20261202 a skutečně přehraje simulátor; nepoužívá zapsané skóre. Podle konvence šablony je minimalizovanou hodnotou záporný průměr řad. Záporné hodnoty `ucel` a `kontrola.hodnota` v `reseni.json` tedy odpovídají 249,20 a 154,938 smazaných řad. `souhrn.csv` používá stejnou konvenci a uvádí navíc kladné mediány a kvartily v jednotkách řad. Přípustnost ověřujeme pro osm konečných vah v námi zvolených mezích a znaménkách (reference s jinou škálou se neomezují).

Výsledný vektor (plná přesnost z `poradatel.json`):

```text
[-0.3046170194829043, 0.04600514998190941,
 -0.27910435425492874, -0.2630114894850921,
 -0.5816052355564835, -0.2816653298516172,
 -0.04215926305964657, -0.8031932552052397]
```

Největší záporné koeficienty mají řádky s dírami a díry. To naznačuje důraz na prevenci děr; samotné koeficienty ale nelze zaměňovat za význam rysů, protože mají různé rozsahy.

| Metoda | N | Průměr | Medián jednotlivých her | SD | SE | Dolní jednostranná 95% mez |
|---|---:|---:|---:|---:|---:|---:|
| Vlastní váhy | 1000 | 154,938 | 128,5 | 105,449 | 3,335 | 149,453 |
| Dellacherie | 1000 | 133,234 | 107 | 91,801 | 2,903 | 128,459 |
| BCTS | 1000 | 150,662 | 121 | 100,684 | 3,184 | 145,424 |

Vlastní vybrané váhy mají o 16,29 % vyšší průměr než Dellacherie a o 2,84 % vyšší průměr než BCTS. Díky společným seedům můžeme z `final_games.csv` počítat rozdíly D_i = R(vlastní, s_i) − R(reference, s_i) a párový t-interval d̄ ± t_(0,975;999) × SD(D)/√1000:

| Porovnání | Průměrný rozdíl | 95% párový interval |
|---|---:|---:|
| Vlastní − Dellacherie | 21,704 | 13,58 až 29,83 |
| Vlastní − BCTS | 4,276 | −4,36 až 12,91 |

Oproti Dellacherie je zlepšení statisticky průkazné, oproti BCTS nikoli. Výběr nejlepšího z mnoha nezávislých běhů umožnil získat kvalitní jednotlivé řešení, přestože typický běh referenční strategie nepřekonal.

### Rozpočet celého výběru

| Fáze | Počet simulací |
|---|---:|
| Hlavní optimalizace (90 × 1000) | 90 000 |
| Vývojové ověření hlavní části | 22 000 |
| Doplňková optimalizace včetně přehodnocení (20 × 1000) | 20 000 |
| Vývojové ověření doplňkové části (20 × 200) | 4 000 |
| Vývojová analýza finalistů (11 × 300) | 3 300 |
| Finální ověření tří strategií (3 × 1000) | 3 000 |
| **Celkem** | **142 300** |

Každý ze 110 porovnávaných optimalizačních běhů splňuje limit 1 000 her. Vývojová analýza finalistů má vlastní náklady, ale nová funkce `vyber` její skóre nepoužívá. Výběr mezi více běhy má samozřejmě větší celkové náklady než jeden běh; limit zadání platí pro jeden běh. Do tabulky nejsou zahrnuty dřívější samostatné vývojové běhy ani opakování simulace při automatických testech.

## 7. Číslo pro pořadatele

Očekávaný průměr odhadujeme jako 154,938. Výběrová směrodatná odchylka 105,449 dává standardní chybu SE = s/√n = 3,3346. Přibližný oboustranný 95% interval pro očekávaný průměr je [148,40; 161,47]. Protože nadhodnocení je penalizováno, používáme konzervativní jednostrannou dolní 95% mez (normální aproximace):

L = 154,938 − 1,645 × 3,3346 = 149,4526.

**Pořadateli posíláme výše uvedené vlastní váhy a odhad 149 řádků za hru** (zaokrouhlení dolů). Výsledek je uložen v `vystupy/poradatel.json`. Jde o mez spolehlivosti očekávaného průměru, nikoli o garanci výkonu v konkrétním turnaji ani o výpočet optimálního rozhodnutí vzhledem k neznámé penalizaci. K predikci turnajového průměru bychom potřebovali počet turnajových her a k optimální volbě odhadu také pravidla penalizace.

Vybraný kandidát měl při ladění na 5 hrách skóre 249,20, při prvním ověření na 200 hrách 160,145, při výběru finalistů 165,8667 a na nezávislém finálním testu 154,938. Pokud bychom poslali původní optimalizační skóre, nadhodnotili bychom finální průměr o 94,262 řádku (60,84 %), což by znamenalo vysoké riziko penalizace. Přesnou pravděpodobnost bez velikosti turnaje neurčujeme.

## 8. Kontroly, soubory a omezení

Automatické testy (`testy/test_evaluation.py`) kontrolují rozložení vektorových dávek, účtování her, odmítnutí překročeného rozpočtu, odmítnutí překryvu seedů, determinismus simulátoru, reprodukovatelnost metod, znaménka vah, odraz na hranicích, generování výstupů a doplňkový experiment. Test záměrně předává překrývající se sady a příliš drahé vyhodnocení; obojí musí vyvolat výjimku. Pět dalších testů v `testy/test_simulace.py` ověřuje načtení skriptu, skutečný přepočet uloženého řešení, nepřípustné váhy, nezávislost výběru na kontrolním skóre a cenu volání účelové funkce. V integrační kopii prošlo všech 15 testů. Simulátor je bajtově totožný s dodaným souborem.

Kontrola uložených dat potvrdila 90 hlavních a 20 doplňkových optimalizačních běhů po 1 000 hrách. V souborech `seeds.npz` a `final_seeds.npz` je celkem 6 700 různých plánovaných seedů bez překryvu mezi fázemi (některé plánované bloky pevné varianty se nepoužívají). Opakované použití stejného seedu uvnitř fáze je záměrné. Finální data obsahují 1 000 společných seedů pro každou ze tří strategií.

- `reseni.py`: hlavní experiment, souhrny, grafy, spuštění finále a rozhraní šablony.
- `s05_io.py`: přípustnost, kontrola, výběr, ukládání a načítání řešení.
- `vystupy/reseni.json`, `vystupy/souhrn.csv`: povinné výstupy šablony.
- `evaluation.py`, `random_search.py`, `cem.py`, `cma_es.py`: vyhodnocení a metody.
- `finale.py`: doplňkový experiment, vývojová analýza finalistů a finální test.
- `single_run.py`: dřívější vývojový experiment.
- `vystupy/runs.csv`, `summary.csv`, `history.csv`, `test_games.csv`, `seeds.npz`: hlavní experiment, výsledky a reprodukovatelné seedy.
- `vystupy/seed_experiment.csv`, `seed_summary.csv`: doplňkový experiment.
- `vystupy/final_selection.csv`, `final_results.csv`, `final_games.csv`, `final_seeds.npz`, `poradatel.json`: finální výběr a ověření.
- PNG grafy zobrazují mediány, kvartily, vývoj optimalizačního skóre a doplňkový experiment. Boxploty hlavního experimentu shrnují průměry jednotlivých běhů, ne jednotlivé hry.

Změny oproti zadání: neupravovali jsme simulátor ani rozměry desky; zvolili jsme omezení znamének, parametry metod, pevné společné seedy v hlavním experimentu, vlastní experiment se střídáním seedů a samostatnou vývojovou analýzu finalistů. Statistická analýza v tomto README je dopočtena z uložených CSV; kód přímo generuje základní statistiky, grafy a jednostranné meze, nikoli samostatné tabulky párových t-intervalů.

## 9. Interpretace – závěr a otázky k obhajobě

V omezeném rozpočtu dosahuje CMA-ES nejvyššího mediánu na nových hrách ze zkoumaných optimalizátorů, ale její převaha nad CEM není obecně prokázána. Vyšší počet her na kandidáta snižuje nadhodnocování bez jednoznačného zlepšení testovacího výkonu. Střídání seedů při zachování rozpočtu nepřineslo průkazné zlepšení průměru. Vybrané vlastní váhy mají na nezávislém testu průměr 154,938; konzervativní odhad je 149. Vyšší průměr než BCTS není statisticky průkazný.

Při rozpočtu 300 her lze spustit např. `uv run python simulacni-uloha/reseni.py --budget 300 --games 5 10 20 --main-only --output simulacni-uloha/vystupy_300`. Počet kandidátů klesne na 60/30/15, proto bude nutné zvážit i velikost populace a kompromis mezi počtem generací a přesností. Výsledky nelze bez měření předpovědět. Pro změnu desky je potřeba předávat nový parametr `sirka` přes vyhodnocení kandidátů i všechny ověřovací fáze, nikoliv měnit dodaný simulátor. Aktuální výsledky platí pouze pro desku 6 × 12.

### Kolik nových her potřebujeme pro porovnání dvou strategií?

Obě strategie hodnotíme na stejných nových seedech. Pro každý seed spočteme párový rozdíl D_i = R(vlastní, s_i) − R(BCTS, s_i). Pro plánování počtu her použijeme normální aproximaci oboustranného 95% intervalu spolehlivosti. Jeho požadovaná poloviční šířka h je přibližně

h ≈ 1,96 × SD(D)/√n,

odkud po úpravě a zaokrouhlení nahoru dostaneme

n ≈ ⌈(1,96 × SD(D)/h)²⌉.

Z `vystupy/final_games.csv` pro 1 000 společných seedů vychází průměrný rozdíl 4,276 řádku a výběrová směrodatná odchylka párových rozdílů SD(D) = 139,1919 řádku. Současný 95% párový t-interval je přibližně [−4,36; 12,91], takže převaha vlastních vah nad BCTS není statisticky průkazná.

| Požadovaná poloviční šířka h (řádky) | Potřebný počet nových společných seedů n | Celkový počet her obou strategií (2n) |
|---:|---:|---:|
| 10 | 745 | 1 490 |
| 5 | 2 978 | 5 956 |
| 4,276 | 4 071 | 8 142 |
| 2 | 18 608 | 37 216 |

Pokud chceme poloviční šířku intervalu přibližně stejnou jako pozorovaný rozdíl 4,276 řádku, potřebujeme n ≈ ⌈(1,96 × 139,1919 / 4,276)²⌉ = 4 071 nových společných seedů, tedy asi 4 100 her na každou strategii. Jde o odhad velikosti celé nové ověřovací sady, nikoliv o 4 071 her navíc k již odehraným 1 000 hrám.

Tento výpočet je plánováním přesnosti intervalu, nikoli zárukou statistické významnosti: skutečný rozdíl průměrů ani budoucí rozptyl neznáme. Pokud by nový naměřený rozdíl zůstal 4,276 řádku, při této šířce by dolní mez byla přibližně nulová. Pro plánování testu s požadovanou statistickou silou by bylo nutné stanovit také minimální relevantní rozdíl a požadovanou sílu. Další hry zde nebyly simulovány; tabulka je pouze odhad z existujících dat. Čím menší rozdíl chceme rozlišit, tím více her potřebujeme.

### Podobné situace v jiných oborech

Obdobnou situaci vidíme ve strojovém učení při výběru modelu podle validační sady a následném hodnocení na nedotčené testovací sadě nebo při volbě parametrů medicínského modelu na vývojových datech a jeho nezávislé validaci.
