# B09 – Evoluce autíček (bonus)

Řešení bonusové úlohy [B09 – Evoluce autíček](https://tomasvicar.github.io/OMM-public/projekt/bonusy/B09.html). Cílem je pomocí bezgradientní optimalizace najít 14parametrický genom auta (8 délek paprsků karoserie, 3 úhly uložení kol, 3 poloměry kol), který na nerovné trati v knihovně `pymunk` dojede co nejdál.

![Evoluce autíček](evoluce.gif)

## Spuštění jedním příkazem

Z kořene repozitáře (nebo ze složky `bonus-B09/`):

```bash
uv run python bonus-B09/reseni.py
```

Pro rychlý kontrolní běh (`~6,5 s`):

```bash
uv run python bonus-B09/reseni.py --quick
```

Skript paralelně vyhodnocuje celé generace pomocí `multiprocessing.Pool`, uloží souhrn do `vystupy/vysledky.json`, vytvoří oba statické grafy v `vystupy/` a vygeneruje `evoluce.gif` (první snímek = výsledek, dále průřez 5 generacemi s celou populací poloprůhledně a kamerou za vedoucím autem).

## Co jsme zkusili

Všechny metody běžely se shodným rozpočtem **1 600 simulací** na hlavní trati (`seed=0`):

1. **Náhodné hledání (`nahodne_hledani`)** – rovnoměrné vzorkování z `MEZE` po dávkách 40 aut (baseline).
2. **GA (strukturní + kruhový)** – turnajová selekce ($k=3$), elitismus (2 nejlepší), segmentové křížení sousedních paprsků karoserie, párové křížení kol (seřazené dvojice $(\varphi_k, R_k)$) a adaptivní Gaussova mutace s klesající škálou ($0{,}20 \to 0{,}04$) a kruhovým obalením úhlů kol modulo $2\pi$.
3. **GA (naivní ablace)** – kontrolní varianta s uniformním křížením po jednotlivých číslech a lineárním ořezem úhlů na $[0, 2\pi]$ bez modulo.
4. **CMA-ES (rozvinuté úhly)** – evoluční strategie `cma` v normalizovaném prostoru se zrcadlením délek a rozvinutými cyklickými úhly kol (`popsize=20`).
5. **GA generalista (multi-seed)** – strukturní GA optimalizovaný současně pro průměr přes 3 tratě (`seed` $\in \{0, 101, 102\}$) při stejném celkovém rozpočtu 1 600 simulací (`pop=24`, `22` generací).
6. **GA memetický (`memeticky_ga_evoluce`)** – Paretův archiv rozmanitých elit (nejlepší vzdálenost + nejrychlejší auta mezi dalekými + kombinované skóre $d + 6 v_{\text{avg}}$), hybridní inicializace (50 % rovnoměrný start z `MEZE`, 50 % lehká karoserie s dlouhým rozvorem) a víceškálové řídké lokální sondy ($\sigma \in \{0{,}001; 0{,}008; 0{,}035\}$) doplněné strukturním křížením.

## Výsledky a srovnání

Výchozí stav z `ukaz_start.py` (6 náhodných aut z `default_rng(0)` na `seed=0`) dosáhl vzdáleností `26,5; 0,3; 0,0; 28,4; 31,4; 31,8 m` (**maximum `31,8 m`**, medián `27,5 m`).

| Metoda | Hlavní trať (`seed=0`) | Neviděné tratě `seed=1..10` (průměr) | Neviděné tratě (medián) |
|---|---:|---:|---:|
| Počáteční stav (`ukaz_start.py` max) | 31,8 m | 69,6 m | 68,4 m |
| Náhodné hledání (1 600 sim) | 98,9 m | 87,0 m | 87,0 m |
| CMA-ES s rozvinutými úhly (1 600 sim) | 99,7 m | 81,2 m | 80,4 m |
| GA strukturní + kruhový, běh 1 (1 600 sim) | 194,4 m | 117,2 m | 105,2 m |
| GA naivní ablace (1 600 sim) | 196,1 m | 125,1 m | 113,5 m |
| GA generalista (trénink `seed=0, 101, 102`) | 142,9 m | 107,6 m | 99,2 m |
| **GA memetický (rychlost + lokální doladění, 1 584 sim)** | **202,1 m** | **146,4 m** | **141,7 m** |

*Další dva nezávislé běhy strukturního GA (`seed_rng=43, 44`) dosáhly na `seed=0` hodnot `144,1 m` a `144,0 m`, přičemž na neviděných tratích `seed=1..10` měly průměr `115,4 m` a `121,8 m`. Nezávislé běhy memetického GA (`seed_rng=42, 43, 44`) dosáhly na `seed=0` hodnot `196,9 m`, `199,8 m` a `202,1 m`.*

![Konvergence metod](vystupy/konvergence.png)

![Srovnání tvarů aut a generalizace](vystupy/srovnani_aut.png)

## Co fungovalo a co ne

- **Populační diverzita GA vs. jednomodální CMA-ES:** Na hlavní trati `seed=0` leží okolo $x \approx 97{,}5\text{–}100\text{ m}$ hluboká jáma (viditelná přímo na úvodním snímku `evoluce.gif`). Náhodné hledání i CMA-ES se v této lokální pasti zasekly kolem `99–100 m`, protože CMA-ES stáhla kovarianci k jednomu lokálnímu optimu. Genetický algoritmus si díky turnajové selekci a křížení udržel diverzitu a jámou projel až k dalším překážkám za `194 m` (**6,1× zlepšení** oproti startovnímu maximu `31,8 m`).
- **Strukturní vs. naivní GA:** Při rozpočtu 1 600 simulací a šířce populace 40 dosáhly obě varianty GA srovnatelného výsledku (`194,4 m` vs. `196,1 m`) – rozhodujícím faktorem bylo překonání bariéry kolem `98 m`, nikoli drobná úprava křížení. Naopak multi-seed generalista měl při stejném rozpočtu simulací méně generací (`22` místo `40`, protože každé auto stálo 3 simulace), takže na `seed=0` zůstal na `142,9 m` a ani na neviděných tratích nepřekonal specialisty z plného 40generačního běhu.
- **Proč byla hranice `196–200 m` tak tvrdá a jak ji memetický GA překonal:** Na `seed=0` stojí v `x = 195,73 m` kolmý schod `+1,14 m` (vyšší než maximální poloměr kola $R_{\max} = 0{,}90\text{ m}$) následovaný prudkým `26°` stoupáním. Standardní GA se buď zasekly na schodu, nebo kvůli menšímu brzdícímu kolu dorazily pod schod příliš pozdě pro časový limit `45,0 s`. Paretův memetický GA odměňuje vedle vzdálenosti i průměrnou rychlost postupu a lokálně doladí lehkou karoserii s dvojicí vyvážených hnacích kol ($R \approx 0{,}77\text{ m}$) a lezeckým kolem ($R \approx 0{,}57\text{ m}$). Díky tomu projel přes schod až na **`202,1 m`** (**6,4× zlepšení** oproti startu) a zároveň výrazně posílil generalizaci na neviděných tratích (`146,4 m` průměr, `141,7 m` medián).
- **Jak evoluce využila 2D fyziku (dvojmontáž vs. „schované“ třetí kolo):** Protože simulátor vypíná kolize mezi částmi téhož auta (`ShapeFilter(group=1)`), našly oba typy GA odlišný způsob, jak naložit se třetím kolem. Standardní GA ho zmenšil na minimum ($R = 0{,}15\text{ m}$) uvnitř většího kola, aby zbytečně nepřidávalo hmotnost a nebrzdilo. Memetický GA přišel na ještě efektivnější trik: obě hlavní kola ($R = 0{,}7662\text{ m}$ a $0{,}7663\text{ m}$) umístil na **totožný úhel nápravy (`5,4758 rad`)**, čímž na jedné nápravě zdvojnásobil dostupný točivý moment ($2 \times 20 = 40\text{ N}\cdot\text{m}$) – v 2D se kola překrývají, ve 3D by šlo o dvojmontáž se dvěma motory vedle sebe.
