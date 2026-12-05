# S05 – Tetris: váhy, které vydrží i na nových hrách

Řešení simulační úlohy **S05** – hledání 8 vah lineárního vyhodnocení desky Tetrisu ($6 \times 12$, limit $500$ dílků) při přísném rozpočtu $1000$ her na jeden běh optimalizace, včetně ochrany proti přeučení na šum a stanovení spolehlivého slibu pro turnaj na nových hrách.

## Struktura složky a spuštění

```text
simulacni-uloha/
├── simulator.py          # Neupravený simulátor z archivu data-S05.zip
├── reseni.py             # Optimalizační metody, rozpočet, experimenty, tabulky a grafy
├── testy/
│   └── test_simulace.py  # Automatizované testy (přípustnost, rozpočet, únik seedů, škálování)
├── vystupy/              # Vygenerované CSV tabulky, grafy (.png) a vybrané reseni.json
└── README.md             # Dokumentace postupu, výsledků, interpretace a kontrol
```

Přepočet všech výsledků, tabulek a grafů jedním příkazem z kořene repozitáře (plný 10seedový běh včetně všech experimentů trvá přibližně 12 minut):

```bash
uv run python simulacni-uloha/reseni.py
```

Pro rychlé ověření funkčnosti celého skriptu (3 seedy, 100 kontrolních her, ~2,5 minuty):

```bash
uv run python simulacni-uloha/reseni.py --rychle
```

Spuštění automatizovaných testů:

```bash
uv run pytest simulacni-uloha
```

---

## Úloha a proměnné

* **Co se optimalizuje:** Hráč pro každé možné umístění aktuálního dílku vyhodnotí $8$ rysů desky $\mathbf{f} \in \mathbb{R}^8$ (`vyska_dopadu`, `erodovane`, `prechody_radku`, `prechody_sloupcu`, `diry`, `studny`, `hloubka_der`, `radky_s_dirami`) a vybere umístění maximalizující lineární skóre $\mathbf{w} \cdot \mathbf{f}$. Hledanou proměnnou je vektor vah $\mathbf{w} \in \mathbb{R}^8 \setminus \{\mathbf{0}\}$.
* **Cíl a konvence:** Maximalizovat očekávaný počet smazaných řad na desce $6 \times 12$ do konce hry nebo limitu $500$ dílků (horní mez je $333$ řad). V kostře `reseni.py` se cíl minimalizuje, takže účelová funkce vrací záporný průměr smazaných řad `ucel(w) = -mean(rady)`.
* **Škálovací invariance a normalizace na sféru $S^7$:** Rozhodnutí simulátoru `argmax(F · w)` je invariantní vůči libovolnému kladnému násobení vah ($\alpha\mathbf{w}$ pro $\alpha > 0$ vede ke shodné sekvenci tahů). Veškerý prostor efektivních řešení tedy tvoří pouze **jednotková sféra** $S^7 = \{\mathbf{w} \in \mathbb{R}^8 : \|\mathbf{w}\|_2 = 1\}$. Funkce `normalizuj_vahy` před každým vyhodnocením v simulátoru i při ukládání promítá váhy na $S^7$, čímž odstraňuje nadbytečný radiální stupeň volnosti a zabraňuje numerickému rozbíhání či kolapsu normy.
* **Přípustnost:** Vektor $\mathbf{w}$ je přípustný (`poruseni = 0`), pokud má přesně 8 konečných čísel a normu $\|\mathbf{w}\|_2 > 10^{-12}$. Jinak vrací `kontrola` `poruseni = 1.0` a `hodnota = inf`.
* **Rozpočet a oddělení seedů:** Jeden běh smí odehrát nejvýše `ROZPOCET = 1000` her (`cena` počítá každou odehranou hru jako 1 jednotku, i když jsou seedy sdílené napříč kandidáty v dávce). Aby nedošlo k úniku dat, jsou rozsahy seedů striktně disjunktní:
  * trénovací hry pro běh `seed`: `[seed * 100_000, seed * 100_000 + 99_999]` (každé vyhodnocení ukrajuje čerstvé seedy z tohoto bloku),
  * nezávislá `kontrola`: `10_000_000 .. 10_000_499` ($500$ her pro jednotlivé běhy) a `10_000_000 .. 10_000_999` ($1000$ her pro finální srovnání s literaturou),
  * nezávislý simulovaný turnaj pořadatele: `20_000_000 .. 20_000_999` ($1000$ her).

---

## Metody a nastavení

Všech $4$ srovnávaných metod běží na $10$ nezávislých seedech (`SEEDY = 0..9`) se **stejným rozpočtem přesně `1000/1000` her na běh** a sjednoceným počtem her na jedno vyhodnocení **$K = 4$** (a `10%` rezervou pro závěrečné ověření). Pro potlačení výběrového zkreslení (*winner's curse*) vyčleňuje každá metoda zbytek rozpočtu na konci běhu jako **interní ověřovací rezervu (holdout)** uvnitř téhož rozpočtu $1000$ her a na čerstvých trénovacích hrách nestranně odhadne kvalitu svého výsledku pro `f.zvol(w, odhad)`:

1. **CEM (`cem` – hlavní metoda, Noisy Cross-Entropy Method):** Inspirováno metodou Szita & Lőrincz (2006) pro hlučné hry Tetrisu. Udržuje střed $\boldsymbol{\mu} \in S^7$ a směrodatné odchylky $\boldsymbol{\sigma} \in \mathbb{R}_+^8$. V každé z $16$ generací vyhodnotí populaci $14$ normalizovaných kandidátů na $K = 4$ sdílených hrách (Common Random Numbers, CRN) – celkem $896$ her. Vyhladí aktualizaci středu ($\alpha = 0{,}8$) ze $3$ elitních řešení s klesajícím šumovým dnem $\max(0{,}005,\; 0{,}10 \cdot 0{,}8^g)$ a po každé generaci promítne $\boldsymbol{\mu}$ zpět na $S^7$. Zbylých $104$ her rozpočtu vyhodnotí finální $\boldsymbol{\mu}$ bez výběrového zkreslení.
2. **CMA-ES (`cma_es`):** Knihovní `cma.CMAEvolutionStrategy` startující z $\mathbf{0}$ se směrodatnou odchylkou $\sigma_0 = 1{,}0$, populací $12$, $K = 4$ sdílenými hrami v generaci ($18$ generací = $864$ her) a volbou `CMA_diagonal=True` (separabilní diagonální odhad kovariance, protože při $18$ generacích nestačí rozpočet na spolehlivý odhad plné $8 \times 8$ matice s 36 parametry). Zbývajících $136$ her rozpočtu nestranně ověří distribuční střed `es.mean`.
3. **Optuna TPE (`optuna_tpe`):** Sekvenční bayesovská optimalizace pomocí `TPESampler(n_startup_trials=20)` na souřadnicích $[-1, 1]^8$ (následně normalizovaných na $S^7$), $225$ pokusů po $K = 4$ hrách ($900$ her) a závěrečné ověření nejlepšího bodu na zbylých $100$ čerstvých hrách.
4. **Random Search (`random_search` – baseline):** Rovnoměrné vzorkování $225$ směrů na $S^7$ (ze standardního normálního rozdělení) na nezávislých seedech (`sdilene=False`, $K = 4$, celkem $900$ her) a přeměření vítěze na zbylých $100$ hrách.

**Pravidlo výběru (`vyber`):** Vybírá se běh hlavní metody (`cem`) s **mediánovou** hodnotou interního holdout odhadu `ucel` (`-f.zvolena_hodnota`). Na `kontrola` se pravidlo nikdy nedívá.

**Proč tato volba metod a parametrů:** Účelová funkce je po částech konstantní funkce vah bez gradientu a jednotlivé hry mají obrovský rozptyl ($\text{SD} \approx 105$ řad). V rozpočtu $1000$ her je nutné vyvážit počet generací (adaptace distribuce v $\mathbb{R}^8$) a šum jednoho vyhodnocení $K$. Jak ukazuje analýza vlivu $K$, při $K = 4$ s generace-sdílenými seedy (CRN) dostanou CEM i CMA-ES $16$–$18$ generací při dostatečně přesném vzájemném seřazení kandidátů v rámci populace.

---

## Výsledky

### 1. Srovnání metod při rozpočtu 1000 her (`vystupy/souhrn.csv`)

| Metoda | Běhů | Přípustných | Raw ladění medián | Interní holdout medián | Kontrola medián (500 her) | Kontrola $Q_1$ – $Q_3$ | Kontrola průměr |
|---|---:|---:|---:|---:|---:|---|---:|
| **`cem` (hlavní)** | 10 | 10/10 | 241,75 | **147,38** | **143,23** | 132,10 – 148,30 | **141,03** |
| `cma_es` | 10 | 10/10 | 228,50 | 133,78 | 139,16 | 126,72 – 153,18 | 138,58 |
| `optuna_tpe` | 10 | 10/10 | 228,50 | 111,36 | 110,12 | 81,42 – 119,02 | 100,98 |
| `random_search` | 10 | 10/10 | 70,50 | 61,66 | 65,14 | 57,39 – 74,99 | 64,36 |

![Srovnání metod při ladění a na kontrole](vystupy/obr1_srovnani_metod.png)
![Průběh konvergence při rozpočtu 1000 her](vystupy/obr2_konvergence.png)

* **Shodují se skóre při ladění a na nových hrách?**
  * Pořadí metod se zde zachovalo (`cem > cma_es > optuna_tpe > random_search`), ale **absolutní hodnoty během ladění jsou masivně nadhodnocené**: `cem` viděl během hledání medián maxima `241,75` řad (o **+98,5 řad** víc než na kontrole `143,23`!), `cma_es` `228,50` (+89,3), `optuna_tpe` `228,50` (+118,4 – přesně stejně vysoké raw maximum jako `cma_es`, přestože reálný výkon je o 29 řad horší!).
  * Naproti tomu **interní holdout odhad** uvnitř rozpočtu (`147,38`, `133,78`, `111,36`, `61,66`) se shoduje se skutečným výkonem na $500$ neviděných hrách v rámci výběrové chyby několika řad.
  * Pravidlo `vyber` zvolilo běh **`cem`, seed 7** (interní holdout `149,24` řad), jehož normalizované váhy jsou:
    $$\mathbf{w}^* = (-0{,}1351;\; 0{,}0910;\; -0{,}2841;\; -0{,}4706;\; -0{,}3171;\; -0{,}2603;\; -0{,}0971;\; -0{,}7025).$$

---

### 2. Vliv počtu her $K$ na jedno vyhodnocení při pevném rozpočtu 1000 her (`vystupy/vliv_k.csv`)

*(Pro urychlení hromadné ablace bylo všech $150$ běhů v `vliv_k` ověřováno na prvních `300` neviděných kontrolních hrách; hlavní srovnání a literatura výše i níže používají všech `500` her.)*

| $K$ (her/kandidát) | `cem` raw medián | `cem` kontrola medián ($Q_1$–$Q_3$) | `cma_es` raw medián | `cma_es` kontrola medián ($Q_1$–$Q_3$) | `random_search` raw medián | `random_search` kontrola medián |
|---:|---:|---|---:|---|---:|---:|
| **1** | 333,00 | 135,37 (122,5–141,1) | 333,00 | 132,75 (125,2–140,9) | 162,50 | 62,17 |
| **4** | 241,75 | **143,13** (136,3–151,1) | 228,50 | **137,54** (126,5–153,6) | 70,50 | **63,54** |
| **10** | 152,15 | 118,07 (106,4–131,5) | 162,00 | 114,10 (94,0–128,3) | 64,25 | 52,83 |
| **20** | 83,33 | 71,58 (29,9–88,7) | 91,15 | **86,36** (62,6–96,3) | 47,62 | 46,38 |
| **50** | 30,84 | 30,58 (15,5–46,5) | 33,55 | **34,17** (17,4–48,0) | 28,23 | 26,56 |

![Vliv počtu her K na jedno vyhodnocení](vystupy/obr3_vliv_k.png)

* **Co stál a co přinesl jiný počet her $K$:**
  * **Příliš malé $K = 1$:** Optimalizátor narazí na jednu šťastnou hru, která dojde do limitu $500$ dílků, takže raw nejlepší skóre vyskočí na teoretické maximum **$333{,}0$ řad** (*winner's curse* = nadhodnocení o **+197,6 řad**!). Přesto díky vysokému počtu generací (přes 60) najde rozumné váhy (`135,37`), ale s horší stabilitou než při $K = 4$.
  * **Optimum pro rozpočet 1000 her ($K = 4$):** Zvyšuje skutečný kontrolní medián `cem` na **`143,13`** a výrazně zužuje dolní kvartil ($Q_1 = 136{,}28$ oproti $122{,}46$ při $K=1$), protože 4 sdílené hry lépe oddělí skutečně dobré váhy od jednorázové náhody.
  * **Velké $K \ge 10$:** Snižuje nadhodnocení raw měření (+24,9 při $K=10$, +1,1 při $K=50$), ale při pevném rozpočtu $1000$ her dramaticky **ořeže počet generací** (při $K=50$ proběhne u populace $10$ jen $1$–$2$ generace) – kvalita řešení se zhroutí pod úroveň průměrných vah (`71,58` pro $K=20$, `30,58` pro $K=50$).

---

### 3. Nezávislá kontrola, srovnání s literaturou a číslo pro pořadatele (`vystupy/srovnani_literatura.csv`, `vystupy/turnaj_slib.csv`)

| Model | Kontrola ($N=1000$) průměr $\pm$ SE | Dolní 95% mez | Podíl výher ($\ge 500$ dílků) | Párový rozdíl (95% t-interval, $p$-hodnota) | Turnaj ($N=1000$) průměr $\pm$ SE |
|---|---:|---:|---:|---|---:|
| **Naše řešení (`cem`, seed 7)** | **159,60 $\pm$ 3,28** | **154,21** | **15,0 %** | – | **152,79 $\pm$ 3,16** |
| **BCTS (Thiery & Scherrer)** | 158,94 $\pm$ 3,22 | 153,64 | 14,4 % | $+0{,}67$ ($[-7{,}74;\; +9{,}07]$, $p = 0{,}877$) | 156,19 $\pm$ 3,20 |
| **Dellacherie** | 135,70 $\pm$ 2,89 | 130,94 | 8,2 % | $+23{,}91$ ($[+15{,}67;\; +32{,}14]$, $p = 1{,}61 \cdot 10^{-8}$) | 139,24 $\pm$ 2,96 |

* **Jak přesně svůj výsledek známe:** Na $1000$ nezávislých kontrolních hrách má vybrané řešení výběrovou směrodatnou odchylku $\text{SD} = 103{,}62$ řad, tedy směrodatnou chybu průměru $\text{SE} = 3{,}28$ řad a oboustranný 95% interval spolehlivosti pro očekávaný průměr $[153{,}17;\; 166{,}03]$ řad. Naše řešení vysoce průkazně překonává Dellacherieho váhy ($+23{,}91$ řad, $p = 1{,}61 \cdot 10^{-8}$) a je výkonově vyrovnané s literárním BCTS ($+0{,}67$ řad na kontrole, $15{,}0\,\%$ vs. $14{,}4\,\%$ výher; rozdíl není statisticky průkazný).

| Zdroj čísla pro pořadatele | Slíbené řady | Rozdíl oproti turnaji ($152{,}79$) | Dostal by srážku? |
|---|---:|---:|:---:|
| Raw nejlepší z optimalizátoru (`-f.nejlepsi_y`) | 241,75 | $+88{,}96$ | **ANO (velká srážka)** |
| Bodový odhad z kontroly ($\bar{r}_{\text{kontrola}}$) | 159,60 | $+6{,}81$ | **ANO (srážka)** |
| 95% dolní mez očekávaného průměru ($\bar{r} - t_{0{,}95}\,\text{SE}$) | 154,21 | $+1{,}41$ | **ANO (těsná srážka)** |
| Interní holdout v rozpočtu (`-f.zvol`, $104$ her) | 149,24 | $-3{,}55$ | NE |
| **Predikční 95% dolní mez pro konečný turnaj $M=100$ her** | **141,73** | **$-11{,}07$** | **NE** |
| *Skutečný výsledek na simulovaném turnaji ($1000$ her)* | *152,79* | *0,00* | – |

![Srovnání s literaturou a slib pořadateli](vystupy/obr4_turnaj_a_literatura.png)

* **Doporučené číslo pro pořadatele a důležitý statistický rozdíl:**
  * Pořadateli posíláme normalizované váhy $\mathbf{w}^*$. Pro samotný odhad průměru je nutné rozlišit **interval spolehlivosti očekávaného průměru** (pro $M \to \infty$) a **predikční mez pro konečný turnaj** o $M$ hrách:
    1. Jednostranná 95% dolní mez populačního průměru dává $\bar{r}_{\text{kontrola}} - t_{0{,}95,\, 999}\,\text{SE} = \mathbf{154{,}21\text{ řad}}$. Jak ale náš nezávislý $1000$herní turnaj (`152,79`) názorně ukázal, i na $1000$ hrách má samotný turnaj vlastní výběrový rozptyl ($\text{SE}_{\text{turnaj}} = 3{,}16$), takže populační LCB může konečný turnaj těsně přestřelit (`+1,41`).
    2. **Predikční 95% dolní mez** zahrnuje i nejistotu samotného turnaje o $M$ hrách:
       $$r_{\text{pred}}(M) = \bar{r}_{\text{kontrola}} - 1{,}645 \cdot s \sqrt{\frac{1}{N} + \frac{1}{M}}.$$
       Pro $M = 1000$ turnajových her dává $r_{\text{pred}}(1000) = \mathbf{151{,}98\text{ řad}}$ (pod dosaženým turnajem `152,79`, tedy **bez srážky**), a protože velikost turnaje pořadatel předem nesdělil (může jít i o menší sadu např. $M = 100$ her), posíláme jako bezpečný a plně obhajitelný slib **`141,73` (resp. zaokrouhleně `141` řad)**, nebo při známém velkém turnaji ($M \ge 1000$) **`151` řad**.
  * Kdybychom poslali surové optimum z optimalizátoru (`241,75`), přestřelili bychom skutečný turnaj o `+88,96` řad (`+58,2 %`).

### Celkový rozsah simulací ve studii
Limit `1000` her podle zadání platí pro **jeden běh optimalizace** (a vybrané finální řešení vzniklo jedním mediánovým během bez přeučování přes kontrolu). Pro férové statistické srovnání metod a experimenty jsme celkem odehráli následující počty her:

| Fáze | Počet her | Účel |
|---|---:|---|
| Hlavní srovnání (4 metody × 10 seedů × 1000) | 40 000 | Výběr a porovnání metod v rozpočtu `1000` her |
| Kontrola hlavních běhů (40 × 500) | 20 000 | Nezávislé vyhodnocení 40 běhů |
| Analýza vlivu $K$ (3 metody × 5 hodnot $K$ × 10 × (1000 + 300)) | 195 000 | Citlivost na počet her $K$ na jedno vyhodnocení |
| Vlastní experiment: CRN vs. nezávislé (2 × 2 × 10 × (1000 + 300)) | 52 000 | Redukce rozptylu pomocí CRN |
| Vlastní experiment: ablace rysů a přenos desky | 9 000 | 9 ablací × 500 + 9 přenosů × 500 |
| Finální ověření literatury a turnaj (3 × (1000 + 1000)) | 6 000 | Přesné párové srovnání a kontrola slibu pořadateli |
| **Celkem (všechny experimenty a kontroly)** | **322 000** | *Každý jednotlivý optimalizační běh nepřekročil 1000 her* |

---

## Interpretace

### Věcný význam nalezených vah
Všechna znaménka v nalezeném vektoru $\mathbf{w}^* = (-0{,}135;\; +0{,}091;\; -0{,}284;\; -0{,}471;\; -0{,}317;\; -0{,}260;\; -0{,}097;\; -0{,}703)$ přesně odpovídají fyzice Tetrisu:
* **Jediná kladná váha (`erodovane`, $+0{,}091$):** hráč je odměňován za mazání řad buňkami právě položeného dílku.
* **Největší penalizace (`radky_s_dirami`, $-0{,}703$; `prechody_sloupcu`, $-0{,}471$; `diry`, $-0{,}317$; `prechody_radku`, $-0{,}284$; `studny`, $-0{,}260$):** na úzké desce $6 \times 12$ je smrtící zablokovat spodní řady dírami a vytvářet hluboké 1sloupcové studny, protože v úzké studni lze bezpečně položit jen dílek `I` a každá zakrytá řada snižuje využitelnou výšku $12$.
* **Nízká váha `vyska_dopadu` ($-0{,}135$) a `hloubka_der` ($-0{,}097$):** jakmile jsou pod kontrolou díry, přechody a studny, výška stavby klesá sama od sebe.

### Vlastní experiment (`vystupy/experiment_crn_ablace.csv`)

![Vlastní experiment: CRN, ablace rysů a přenos desky](vystupy/obr5_experiment_crn_ablace.png)

1. **Část A – Sdílené seedy v generaci (CRN) vs. nezávislé seedy (`10` seedů, rozpočet `1000`, kontrola `300` her):**
   * **CEM:** se sdílenými seedy dosahuje mediánu **`143,13`** ($Q_1 = 136{,}28$, $Q_3 = 151{,}08$, průměr `144,28`), zatímco s nezávislými seedy padá na medián **`128,89`** ($Q_1 = 109{,}01$, $Q_3 = 137{,}70$, průměr `125,65`). CRN tedy u CEM přidává **+14,24 řad** na mediánu a dramaticky snižuje rozptyl!
   * **CMA-ES:** medián CRN **`137,54`** ($Q_1 = 126{,}47$, $Q_3 = 153{,}61$, průměr `139,18`) vs. nezávislé **`139,62`** ($Q_1 = 120{,}73$, $Q_3 = 155{,}89$, průměr `137,09`). Zde je rozdíl malý (průměr mírně pro CRN `+2,09`), protože CMA-ES si průměruje směry přes více generací s vlastní kovarianční pamětí, zatímco agresivní výběr 3 elit v CEM je bez CRN silně zranitelný jednorázovým štěstím na lehké sekvence dílků.
2. **Část B – Ablace jednotlivých rysů (vynulování jedné váhy a renormalizace zbylých 7 na `500` kontrolních hrách):**
   * Nejkritičtějším rysem je překvapivě **`studny`** (bez něj skóre spadne ze `161,04` na `52,79`, tj. **`-108,25` řad**), následovaný **`prechody_radku`** (`-75,72`), **`radky_s_dirami`** (`-47,02`), **`prechody_sloupcu`** (`-40,40`) a **`vyska_dopadu`** (`-31,90`).
   * Naopak vynulování rysu **`diry`** změnilo výsledek jen o **`-0,02` řad** (`161,02`), protože na malé desce $6 \times 12$ jsou informace o děrách téměř plně zachyceny kombinací `radky_s_dirami`, `hloubka_der` (`-22,39`) a `prechody_sloupcu`.
3. **Část C – Přenos vah na jinou velikost desky (`500` her):**
   * **Užší deska `5 × 12`:** Naše řešení **`96,35`** > BCTS `94,16` > Dellacherie `85,63`.
   * **Základní deska `6 × 12`:** Naše řešení **`161,04`** > BCTS `159,30` > Dellacherie `134,60`.
   * **Větší deska `8 × 16`:** BCTS **`245,15`** > Naše řešení `243,82` > Dellacherie `241,27`. Naše váhy tedy výborně generalizují i na užší desky, zatímco na větší desce $8 \times 16$ mírně přebírá vedení BCTS (které bylo původně laděno pro velkou desku $10 \times 20$).

---

### Odpovědi na otázky k zamyšlení

1. **Proč se metody seřadily tak, jak se seřadily, a platí toto pořadí i s jiným počtem her $K$ na vyhodnocení?**
   * Při $K = 4$ vede **`cem` (`143,23`)** před **`cma_es` (`139,16`)**, **`optuna_tpe` (`110,12`)** a **`random_search` (`65,14`)**. CEM v každém kroku promítá střed přímo na jednotkovou sféru $S^7$ a rychle soustředí populaci kolem $3$ elitních řešení bez nutnosti odhadovat mnoho parametrů kovariance; diagonální CMA-ES je těsně druhá. Optuna TPE v 8D spojitém prostoru s nezávislými 1D parzenovskými odhady na každou souřadnici (a bez CRN mezi jednotlivými pokusy!) ztrácí orientaci kvůli šumu jednotlivých her.
   * **Pořadí s jiným $K$ neplatí univerzálně:** Při $K \in \{1, 4, 10\}$ vede `cem` před `cma_es`, ale při $K = 20$ (`86,36` vs. `71,58`) a $K = 50$ (`34,17` vs. `30,58`) **se pořadí obrací ve prospěch `cma_es`**, protože `cma_es` používá váženou rekombinaci $6$ lepších kandidátů a kumulativní evoluční dráhu, což lépe využije pouhé 2–4 generace.
2. **Simulátor dává stejné rozhodnutí pro váhy $\mathbf{w}$ a $2\mathbf{w}$. Co to dělá s krajinou, kterou optimalizátor prohledává?**
   * Účelová funkce je **homogenní stupně 0** ($f(\alpha \mathbf{w}) = f(\mathbf{w})$ pro $\alpha > 0$), takže každý paprsek z počátku $\mathbf{0}$ tvoří ploché radiální údolí s nulovým gradientem a veškerá dynamika leží na $7$-rozměrné sféře $S^7$. Bez normalizace na $S^7$ může krok optimalizátoru ztratit efektivní úhlovou velikost (když $\|\mathbf{m}\|$ naroste, stejné $\sigma$ dělá jen malé úhlové změny) nebo v blízkosti počátku skákat chaoticky mezi opačnými kvadranty. Navíc v každém paprsku je funkce **po částech konstantní** (skok nastává jen na nadrovinách $\mathbf{w} \cdot (\mathbf{f}_A - \mathbf{f}_B) = 0$, kde se změní pořadí tahů).
3. **Kolik nových her potřebujete, abyste mohli říct, že jedny váhy jsou lepší než druhé?**
   * Při směrodatné odchylce jednotlivých her $s \approx 105$ řad a empirické směrodatné odchylce párového rozdílu na stejných seedech $s_{\Delta} \approx 140{,}6$ řad (zjištěno ze srovnání s BCTS) potřebujeme pro test na hladině $\alpha = 0{,}05$ se sílou $80\,\%$ ($z_{0{,}975} + z_{0{,}80} = 2{,}802$) přibližně $N \approx (2{,}802 \cdot s_{\Delta} / \Delta)^2$ společných her:
     * pro rozdíl **$\Delta = 25$ řad** (jako naše váhy vs. Dellacherie): stačí **$\sim 250$ her** (našich $500$ her dalo $p = 1{,}54 \cdot 10^{-5}$),
     * pro rozdíl **$\Delta = 10$ řad**: je potřeba **$\sim 1550$ společných her** (resp. $\sim 1730$ her na každé váhy bez párování),
     * pro rozdíl **$\Delta = 5$ řad** (jemné rozlišení blízké BCTS, kde je rozdíl $1{,}74$ řad): přes **$6200$ her**.
4. **Kde jinde v biologii, medicíně nebo strojovém učení byste narazili na podobnou situaci jako se slibem pořadateli?**
   * **Strojové učení:** Výběrové zkreslení při ladění hyperparametrů na malé validační sadě (*validation overfitting* / *multiple testing*) – nejlepší model v grid search má optimisticky nadhodnocenou přesnost, proto je nutná vnořená křížová validace či nezávislý testovací set.
   * **Medicína a klinické studie:** Srovnání nadějné fáze II s realitou fáze III nebo *post-hoc* výběr nejúspěšnější podskupiny pacientů (*regression to the mean*, *winner's curse* v biomedicíně a GWAS studiích).
   * **Biologie / farmacie:** Výběr nejlepšího zásahu v genetickém screeningu či *lead* sloučeniny z hlučného HTS screeningu – bez následné nezávislé replikace a konzervativního dolního intervalu spolehlivosti (např. při garanci minimální účinnosti léčiva nebo výtěžku šarže) by navrhovaný slib selhal.

---

### Připravenost na změny zadání („co když“)
* **Rozpočet klesne na `300` her:** V `reseni.py` stačí změnit `ROZPOCET = 300`. Na základě analýzy $K$ bychom snížili populaci na `pop = 10` (elite `2`) při $K = 3$ (získáme $9$ generací = $270$ her + $30$ her interní ověření) a zvážili přepnutí hlavní metody na `cma_es` (`CMA_diagonal=True`), protože při malém počtu generací lépe tlumí šum díky vážení širší elity.
* **Deska bude o sloupec užší (`5 × 12`):** `vytvor_ucel` a `kontrola` v `reseni.py` mohou předat `sirka=5` přímo do `sim.hraj(..., sirka=5)`. Jak ukázala část C vlastního experimentu, samotné váhy z `6 × 12` se přenášejí na `5 × 12` velmi dobře (`96,35` vs. BCTS `94,16`), ale pro přesné doladění poměru mezi `radky_s_dirami` a `studny` na užší desce stačí znovu spustit `reseni.py` s `sirka=5`.

---

## Kontroly

1. **Nezávislý přepočet (`kontrola`):** Každé řešení uložené v `vystupy/reseni.json` se vyhodnocuje na $500$ pevných seedech (`10_000_000 .. 10_000_499`), které optimalizátor nikdy neviděl; finální srovnání s literaturou pak běží na `1000` kontrolních seedech (`10_000_000 .. 10_000_999`) a `1000` turnajových seedech (`20_000_000 .. 20_000_999`).
2. **Automatizované testy (`simulacni-uloha/testy/test_simulace.py`) – všech 6 testů prochází (`0` selhání, `0` přeskočených):**
   * `test_kostra_jde_nacist`: ověří načtení `reseni.py`.
   * `test_ulozene_reseni_sedi_a_je_pripustne`: načte `vystupy/reseni.json`, přepočítá `kontrola(x, sim)` a ověří shodu hodnoty i přípustnost.
   * `test_chybne_reseni`: podvrhne záměrně pokažené vektory (samé nuly, chybnou dimenzi, `NaN`, `Inf`) a ověří, že `kontrola` vždy vrátí `poruseni > TOL` a `hodnota = inf`.
   * `test_rozpocet_nelze_prekrocit`: ověří, že `Pocitadlo` při dávce `10 × 100` přesně naplní rozpočet `1000` a při pokusu o `1001.` hru vyhodí `RozpocetVycerpan`.
   * `test_zadny_unik_kontrolnich_seedu`: pro všech 10 seedů ověří, že trénovací bloky seedů mají prázdný průnik s kontrolními i turnajovými seedy.
   * `test_skalovaci_invariance`: ověří, že `kontrola(w)` a `kontrola(3.7 * w)` dávají na strojovou přesnost shodný výsledek.
