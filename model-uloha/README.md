# M04 – Segmentace jader: spojitá úloha, která vrátí černobílý obraz

Řešení modelové úlohy **M04** (segmentace zašuměných fluorescenčních snímků buněčných jader pomocí lineárního a celočíselného programování a minimálního řezu grafu).

## Struktura složky a spuštění

```text
model-uloha/
├── data/                 # Rozbalený obsah archivu data-M04.zip (instance/, navic/, mini_4x4.npz, ...)
├── vystupy/              # Automaticky generované CSV tabulky, souhrny a grafy (.png)
├── model.py              # Matematické modely (LP, MILP, min-řez, prahování, heuristiky, kontroly)
├── reseni.py             # Hlavní skript pro přepočet všech výsledků, tabulek a grafů
├── testy/
│   └── test_model.py     # Sada automatizovaných testů včetně testu na pokažené řešení
└── README.md             # Dokumentace modelu, výsledků, interpretací a kontrol
```

Přepočet všech výsledků, tabulek a grafů jedním příkazem z kořene repozitáře:

```bash
uv run python model-uloha/reseni.py
```

Spuštění automatizovaných testů:

```bash
uv run pytest model-uloha
```

---

## 1. Matematický model

### Značení a vstupní parametry
* Snímek o rozměru $H \times W$ má $n = H \cdot W$ pixelů indexovaných po řádcích $i = W r + c \in V = \{0, \dots, n-1\}$ s naměřenými jasy $I_i \in \mathbb{R}$ (bez ořezávání mimo $[0, 1]$).
* Množina $\mathcal{E}$ obsahuje všechny neorientované dvojice sousedních pixelů $\{i, j\}$ ve **4-okolí** (společná vodorovná nebo svislá hrana); pro mřížku $H \times W$ má $m = H(W-1) + (H-1)W$ hran (pro $48 \times 48$ je $n = 2304$, $m = 4512$).
* Zadané typické jasy pozadí $\mu_0$ a jádra $\mu_1$ určují datové ceny přiřazení pixelu $i$:
  $$c_{i,0} = (I_i - \mu_0)^2 \quad (\text{pozadí}), \qquad c_{i,1} = (I_i - \mu_1)^2 \quad (\text{jádro}).$$
* Váha délky hranice $\lambda > 0$ udává penalizaci za každý jednotkový schod mezi sousedním pixelem jádra a pozadí.

Pro přehledný zápis lineární účelové funkce označíme konstantní součet $C_0 = \sum_{i \in V} c_{i,0}$ a rozdíl cen $d_i = c_{i,1} - c_{i,0} = (I_i - \mu_1)^2 - (I_i - \mu_0)^2$.

---

### Základní model (lineární program – LP)

* **Proměnné ($n + m$ spojitých proměnných):**
  * $x_i \in [0, 1]$ pro $i \in V$ – příslušnost pixelu $i$ k jádru ($0$ = pozadí, $1$ = jádro, hodnoty mezi $0$ a $1$ značí spojitou relaxaci).
  * $z_{ij} \ge 0$ pro $\{i, j\} \in \mathcal{E}$ – pomocná proměnná na hraně $\{i, j\}$ linearizující absolutní hodnotu $|x_i - x_j|$.
* **Účelová funkce (minimalizace segmentační energie):**
  $$\min_{x, z} \; E(x, z) = C_0 + \sum_{i \in V} d_i x_i + \lambda \sum_{\{i,j\} \in \mathcal{E}} z_{ij}$$
* **Omezení:**
  $$\begin{aligned}
  x_i - x_j - z_{ij} &\le 0 && \forall \{i, j\} \in \mathcal{E}, \\
  x_j - x_i - z_{ij} &\le 0 && \forall \{i, j\} \in \mathcal{E}, \\
  0 \le x_i &\le 1 && \forall i \in V, \\
  z_{ij} &\ge 0 && \forall \{i, j\} \in \mathcal{E}.
  \end{aligned}$$
  Protože $\lambda > 0$ a minimalizujeme, platí v každém optimu $z_{ij} = \max(x_i - x_j, x_j - x_i) = |x_i - x_j|$ (nezápornost $z_{ij} \ge 0$ již plyne ze součtu obou hranových nerovností).

---

### Upravené modely (požadavek na plochu a černobílou masku)

1. **Přesná plocha (LP / MILP):** K základnímu modelu přidáme jedno lineární rovnostní omezení na známou plochu $A$:
   $$\sum_{i \in V} x_i = A.$$
2. **Plocha s tolerancí $\pm \tau$ (LP / MILP):** Pro relativní toleranci $\tau = 0{,}05$ ($\pm 5\,\%$, „pár procent“ dle biologa) požadujeme celočíselné meze $A_{\min} = \lceil (1 - \tau) A \rceil$ a $A_{\max} = \lfloor (1 + \tau) A \rfloor$:
   $$A_{\min} \le \sum_{i \in V} x_i \le A_{\max}.$$
3. **Uživatelské čmáranice (`fg`, `bg` – vlastní experiment):** Pixely označené uživatelem jako jisté jádro ($\text{fg}$) či pozadí ($\text{bg}$) zafixujeme změnou mezí proměnných:
   $$x_i = 1 \quad \forall i \in \text{fg}, \qquad x_i = 0 \quad \forall i \in \text{bg}.$$
4. **Podmínka černobílé masky (MILP):** V přesném celočíselném modelu nahradíme spojité meze $x_i \in [0, 1]$ binární podmínkou:
   $$x_i \in \{0, 1\} \quad \forall i \in V.$$
   Pomocné proměnné $z_{ij} \ge 0$ **nemusí** být deklarovány jako celočíselné – jakmile jsou $x_i \in \{0, 1\}$, je v optimu automaticky $z_{ij} = |x_i - x_j| \in \{0, 1\}$.

---

### Konvexita, celočíselnost a kde se konvexita ztratí

* **Která část je konvexní a proč:** Spojitá úloha (základní LP i LP s omezením na plochu a čmáranicemi) je **konvexní optimalizační úloha**. Její účelová funkce je afinní (lineární plus konstanta $C_0$, tedy konvexní) a přípustná množina je průnikem konečného počtu uzavřených poloprostorů a nadrovin – tedy konvexní polyedr. Ekvivalentně lze úlohu po eliminaci $z_{ij} = |x_i - x_j|$ chápat jako minimalizaci funkce $E(x) = C_0 + \sum_i d_i x_i + \lambda \sum_{\{i,j\}} |x_i - x_j|$ na $[0,1]^n$, která je součtem afinní funkce a nezáporných násobků konvexních seminorem $|x_i - x_j|$ (tzv. diskrétní totální variace / Lovászovo rozšíření).
* **Které proměnné jsou celočíselné a kde se konvexita ztratí:** V požadované černobílé úloze jsou binární proměnné $x_i \in \{0, 1\}$. **Konvexita se ztrácí právě omezením oboru proměnných $x_i$ z intervalu $[0, 1]$ na nekonvexní dvouprvkovou množinu $\{0, 1\}$** (průměr dvou různých černobílých masek obsahuje hodnoty $0{,}5 \notin \{0, 1\}$).
* **Proč přesto základní LP vrací černobílou masku, ale LP s plochou už ne:**
  * V **základní úloze** (a stejně tak při přidání čmáranic `fg`/`bg`) je matice soustavy omezení **totálně unimodulární** (po ekvivalentním zápisu $x_i - x_j = z_{ij}^+ - z_{ij}^-$ jde o transponovanou incidenční matici orientovaného grafu; duální úlohou je úloha maximálního $s$-$t$ toku). Všechny vrcholy přípustného polyedru jsou proto celočíselné ($\{0, 1\}$) a spojité LP vyřeší nekonvexní binární úlohu **exaktně**.
  * Přidáním globálního součtového omezení $\sum_{i \in V} x_i = A$ (hustý řádek samých jedniček) se **totální unimodularita poruší**. Nadrovina $\sum_i x_i = A$ protne hrany původního $0$-$1$ polyedru uvnitř, čímž vzniknou neceločíselné vrcholy.

---

## 2. Základní úloha a zdůvodnění volby $\lambda$

### Chování základního LP, prahování a minimálního řezu
* Pro $\lambda = 0$ se pixely vůbec neovlivňují a minimum energie dává prosté **prahování** $I_i > (\mu_0 + \mu_1)/2$ (při $\mu_1 > \mu_0$). Na zašuměných snímcích ($\sigma = 0{,}25$) vytváří prahování husté „sítko“ falešných ostrůvků v pozadí (průměrná plocha je $1{,}48 \times A$ a průměrné $\text{IoU} = 0{,}429$).
* Na všech 9 instancích vrátilo základní LP (sestavené v `CVXPY` a řešené simplexovou metodou v `HiGHS`) **čistě černobílou masku** (`0` zlomkových pixelů) a jeho energie i maska se na strojovou přesnost ($< 10^{-11}$) shodují s kombinatorickým **minimálním řezem grafu** (`networkx.minimum_cut`).
* **Záleží na algoritmu řešení LP?** **Ano, v případě nejednoznačného optima.** Simplexová metoda (`metoda_lp="simplex"`) vždy skončí ve vrcholu polyedru, který je zaručeně binární $\{0, 1\}$. Metoda vnitřního bodu (*interior-point*, `metoda_lp="ipm"`) **bez závěrečného crossoveru** naproti tomu konverguje do vnitřního bodu optimální stěny – pokud mají dvě černobílé masky shodnou minimální energii, vrátí šedou masku uvnitř $(0, 1)$. Tento jev přímo ověřuje test `test_vliv_algoritmu_lp_simplex_vs_vnitrni_bod` v `test_reseni.py`. Na reálných datech se spojitým šumem je však optimum prakticky vždy jednoznačné (optimální stěna je jediný bod), takže i metoda vnitřního bodu konverguje k binární masce.

### Závislost na $\lambda$ a zdůvodnění hodnoty $\lambda = 0{,}12$

![Volba váhy hranice lambda](vystupy/obr2_volba_lambda.png)

Hodnotu $\lambda$ zdůvodňujeme kombinací fyzikálního měřítka šumu a ověření na **nezávislé validační sadě** `navic/sim_s025_1001..1010` (abychom neladili hyperparametr přímo na testovacích anotacích 9 hlavních instancí):
1. **Statistické měřítko šumu:** Kontrast mezi jádrem a pozadím je $\mu_1 - \mu_0 \approx 0{,}40$, takže datový rozdíl cen $d_i = (\mu_1 - \mu_0)(\mu_0 + \mu_1 - 2I_i)$ má při šumu $\sigma = 0{,}25$ směrodatnou odchylku $\sigma_d = 2(\mu_1 - \mu_0)\sigma \approx 0{,}20$. Izolovaný šumový pixel v pozadí vytvoří $4$ schody hranice (cena $4\lambda$); aby byly spolehlivě potlačeny $2\sigma$ špičky šumu i dvourozměrné shluky ($2$–$3$ pixely), potřebujeme $4\lambda \gtrsim 2\sigma_d = 0{,}40$, tedy $\lambda \in [0{,}10; 0{,}14]$.
2. **Empirický průběh – rovnoměrný mřížkový průchod s krokem $0{,}01$ (Obrázek 2):** Na intervalu $\lambda \in [0{,}00; 0{,}25]$ jsme vyhodnotili rovnoměrný grid search s krokem $\Delta\lambda = 0{,}01$. Pro jediný skalární hyperparametr na malém datasetu (10 validačních snímků) a pro diskrétní binární masky o omezeném rozlišení $48 \times 48$ pixelů je takový mřížkový průchod plně dostačující – závislost $\text{IoU}(\lambda)$ je po částech konstantní (schodovitá) funkce a přirozený výběrový rozptyl mezi snímky řádově převyšuje jemnější rozdíly pod $\Delta\lambda < 0{,}01$. Na validační sadě `navic/sim_s025_*` i na 9 instancích roste IoU strmě až k plochému maximu kolem $\lambda \in [0{,}10; 0{,}15]$. Zároveň graf b) ukazuje systematický efekt hranicového členu: od $\lambda \approx 0{,}07$ klesá nalezená plocha pod skutečnou plochu $A$. Volíme **$\lambda = 0{,}12$**, kde je šum v pozadí již spolehlivě vyhlazen ($\text{IoU} = 0{,}766$), ale zároveň je dobře patrné ~14% smrštění masky ($\text{plocha}/A \approx 0{,}86$), na němž se následně jasně ukáže přínos požadavku na plochu. *(Na kontrolní instanci `mini_4x4.npz` používáme její přiloženou hodnotu `lam = 0,05`.)*

---

## 3. Upravený model s plochou: výsledky a interpretace

### Srovnání na všech 9 instancích ($\lambda = 0{,}12$)

| Instance | $A$ (anot.) | Plocha zákl. LP | $E$ zákl. LP | $E$ MILP ($A$) | $E$ MILP ($\pm 5\,\%$) | IoU prah. | IoU zákl. LP | IoU hladová ($A$) | IoU MILP ($A$) | IoU MILP ($\pm 5\,\%$) | Zlomk. px LP($A$) | $\alpha$ v LP($A$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bbbc_A02` | 633 | 573 | 156,265 | 156,852 | 156,497 | 0,4337 | 0,7840 | 0,8242 | 0,8242 | 0,7795 | 34 | 0,9412 ($32/34$) |
| `bbbc_E05` | 605 | 535 | 157,150 | 158,889 | 158,137 | 0,3592 | 0,7352 | 0,7236 | 0,6923 | 0,7404 | 53 | 0,6604 ($35/53$) |
| `bbbc_I01` | 666 | 629 | 165,408 | 166,146 | 165,426 | 0,5557 | 0,8714 | 0,8894 | 0,8894 | 0,8718 | 0 | – |
| `bbbc_L21` | 813 | 727 | 171,218 | 172,702 | 171,729 | 0,5294 | 0,8421 | 0,8690 | 0,8690 | 0,8703 | 0 | – |
| `sim_0` | 441 | 335 | 164,346 | 166,813 | 165,885 | 0,3545 | 0,7055 | 0,7963 | 0,7927 | 0,8029 | 6 | 0,5000 ($3/6$) |
| `sim_1` | 521 | 449 | 162,605 | 164,467 | 163,491 | 0,4059 | 0,7701 | 0,8217 | 0,8217 | 0,7982 | 2 | 0,5000 ($1/2$) |
| `sim_2` | 515 | 424 | 165,102 | 167,329 | 166,284 | 0,3874 | 0,7551 | 0,7517 | 0,7517 | 0,7725 | 0 | – |
| `sim_3` | 571 | 456 | 157,743 | 159,541 | 158,545 | 0,4450 | 0,7117 | 0,7489 | 0,7356 | 0,7406 | 13 | 0,3846 ($5/13$) |
| `sim_4` | 474 | 411 | 160,007 | 161,070 | 160,372 | 0,3925 | 0,7184 | 0,7426 | 0,7459 | 0,7519 | 4 | 0,2500 ($1/4$) |
| **Průměr** | **582,1** | **504,3** | **162,205** | **163,756** | **162,929** | **0,4293** | **0,7659** | **0,7964** | **0,7914** | **0,7920** | **12,4** | – |

*(Kompletní číselné výstupy včetně prostého seřazení a porovnání chyb odhadu plochy jsou v `vystupy/vysledky_9_instanci.csv`.)*

![Srovnání 9 instancí](vystupy/obr4_srovnani_9_instanci.png)

* **Co požadavek na plochu stál v energii a co přinesl v IoU:**
  * Každé přidané omezení zvětšuje (nebo zachovává) minimální energii: vynucení přesné plochy $A$ zvýšilo energii v průměru o $\Delta E = +1{,}55$ (necelé $1\,\%$), zatímco povolení tolerance $\pm 5\,\%$ stálo v energii méně než polovinu ($\Delta E = +0{,}72$), protože model skončil na dolní mezi $A_{\min} = \lceil 0{,}95 A \rceil$.
  * V kvalitě segmentace přinesla plocha skokové zlepšení průměrného IoU z **`0,7659` na `0,7914`** (přesná $A$) a **`0,7920`** (tolerance $\pm 5\,\%$). Největší zisk nastal na simulovaných snímcích (`sim_0`: $+8{,}7$ p. b. až $+9{,}7$ p. b.), kde základní model kvůli penalizaci hranice zcela vypustil dvě malá slabě barvená jaderná tělíska, zatímco požadavek na plochu je vrátil do masky.
* **Je srovnání poctivé, když plocha $A$ pochází z anotace?**
  * **Přesná plocha $A$ z anotace není zcela poctivá**, protože do modelu přenáší informaci ze správné odpovědi (`pravda`), kterou v reálném experimentu nemáme. Biolog zná plochu pouze z úvodního kvalitního snímku a během sledování se jádro mírně mění (buněčný cyklus, zploštění buňky, posun ohniska).
  * Proto jsme v `reseni.py` otestovali i realistický scénář, kdy se biologův odhad splete o $-8\,\%$ nebo $+8\,\%$ (s tolerancí $\pm 5\,\%$): průměrné IoU vyšlo **`0,7867`** (při podhodnocení) a **`0,7926`** (při nadhodnocení) – stále výrazně nad základním modelem (`0,7659`)! Za pozornost stojí i snímek `bbbc_E05`: vynucení *přesné* plochy $A=605$ na něm IoU zhoršilo (`0,7352` $\to$ `0,6923`), protože lokální šum v pozadí byl jasnější než zastíněný okraj skutečného jádra a model „dohonil“ chybějící pixely falešným lalokem; varianta s **tolerancí $\pm 5\,\%$** tomuto přetlačení zabránila (`IoU = 0,7404`).

---

### Co se stane s výsledkem LP po přidání plochy a proč

![Konvexní obal na mini_4x4](vystupy/obr1_mini_4x4_konvexni_obal.png)
![Ukázka segmentace a šedých LP masek](vystupy/obr3_ukazka_segmentace_a_lp.png)

* **Jak přesně řešení LP vypadá a z čeho se skládá:**
  Na všech testovaných instancích (jak na `mini_4x4`, tak na všech 9 snímcích $48 \times 48$) má vrcholové řešení LP s plochou $\sum_i x_i = A$ pozoruhodně čistou strukturu: nabývá **nejvýše tří hodnot** – $0$ (jisté pozadí), $1$ (jisté jádro) a **jediné konstantní šedé hodnoty $\alpha \in (0, 1)$** na souvislém ostrůvku nebo lemu o $m$ pixelech! Například na `sim_3` (Obrázek 3 uprostřed) má všech $13$ zlomkových pixelů přesně hodnotu $\alpha = 5/13 \approx 0{,}3846$ a tvoří celé horní malé tělísko; na `bbbc_A02` tvoří $34$ pixelů s hodnotou $\alpha = 32/34 \approx 0{,}9412$ druhé jádro v horním rohu.
* **Matematické vysvětlení (výklad pomocí černobílých masek):**
  Přidáme-li plochu do účelové funkce přes Lagrangeův multiplikátor $\nu \in \mathbb{R}$, minimalizujeme $E(x) + \nu(\sum_i x_i - A)$, což je pro každé pevné $\nu$ opět **základní úloha s upravenými datovými cenami $d_i + \nu$** (a tedy má čistě černobílé optimum!). Při spojité změně $\nu$ od $+\infty$ do $-\infty$ však optimální černobílé masky nerostou po jednom pixelu, ale v **diskrétních skocích** $x^{(1)} \subset x^{(2)}$ o plochách $A_1 < A_2$: přilepit jediný pixel stojí na hranici až $4\lambda$, zatímco připojit celý kompaktní ostrůvek o $m = A_2 - A_1$ pixelech má mnohem menší poměr obvodu k ploše.
  Padne-li požadovaná plocha $A$ dovnitř takového skoku ($A_1 < A < A_2$), existuje kritické $\nu^*$, při němž jsou obě vnořené černobílé masky $x^{(1)}$ a $x^{(2)}$ stejně výhodné. Spojité LP pak vytvoří jejich **konvexní kombinaci**:
  $$x^{\text{LP}} = (1 - \alpha)\, x^{(1)} + \alpha\, x^{(2)}, \qquad \alpha = \frac{A - A_1}{A_2 - A_1} \in (0, 1).$$
  Protože $x^{(1)} \le x^{(2)}$ po složkách, platí $|x_i^{\text{LP}} - x_j^{\text{LP}}| = (1 - \alpha)|x_i^{(1)} - x_j^{(1)}| + \alpha|x_i^{(2)} - x_j^{(2)}|$, a funkce $E_{\text{LP}}(A)$ tak tvoří přesný **dolní konvexní obal** diskrétní funkce $E_{\text{ILP}}(A)$ (Obrázek 1a). Geometricky protíná jedna nadrovina $\sum_i x_i = A$ hrany původního celočíselného polyedru, a každý vrchol průniku proto leží na úsečce spojující nejvýše dva $0$-$1$ vrcholy $x^{(1)}, x^{(2)}$.

---

### Dvě cesty k černobílé masce a jak daleko jsou od optima

Implementovali jsme a porovnali dvě rychlé heuristiky vycházející ze spojitého LP a exaktní řešič:
1. **Heuristika 1 – Prosté seřazení (`zaokrouhli_serazenim`):** Seřadí pixely sestupně podle $x_i^{\text{LP}}$ (a v rámci šedé hladiny $\alpha$ podle jasu $I_i$) a vybere prvních $A_{\text{cíl}}$ pixelů. Nevýhoda: uvnitř šedého ostrůvku vybírá nejjasnější pixely bez ohledu na sousedství, takže může vytvořit zubatou hranici (např. na `bbbc_E05` má energii $162{,}24$ oproti optimu $158{,}89$).
2. **Heuristika 2 – Hladové dorůstání (`zaokrouhli_hladove`):** Vychází z jistého jádra $x^{(1)} = \mathbb{I}[x^{\text{LP}} = 1]$ (u tolerance nejprve zkontroluje, zda samotné binární konce $x^{(1)}$ či $x^{(2)}$ již nesplňují $[A_{\min}, A_{\max}]$) a z šedého ostrůvku $x^{(2)} \setminus x^{(1)}$ přidává pixely s nejmenším mezním přírůstkem skutečné energie $\Delta E$. Tím zachová kompaktní hranici a na 9 instancích se od globálního optima MILP liší v průměru jen o **`0,164`** v energii (u tolerance $\pm 5\,\%$ dokonce jen o **`0,078`**, tj. $< 0{,}05\,\%$)!
3. **Přesné řešení – MILP (`vyres_model(..., celociselne=True)`):** Model v `CVXPY` (`boolean=True`, řešič `cp.HIGHS`) najde globálně optimální binární masku na mřížce $48 \times 48$ za $0{,}3$–$0{,}9\text{ s}$.

* **Co víme o vzdálenosti heuristiky od nejlepší možné masky, aniž bychom přesné řešení spočítali?**
  Každá černobílá maska splňující požadavek na plochu je přípustným řešením spojité LP relaxace, takže platí řetězec nerovností:
  $$E_{\text{LP}}^* \le E_{\text{MILP}}^* \le E(x_{\text{heur}}) \quad \Longrightarrow \quad 0 \le E(x_{\text{heur}}) - E_{\text{MILP}}^* \le \underbrace{E(x_{\text{heur}}) - E_{\text{LP}}^*}_{\text{apriorní horní mez chyby}}.$$
  Rozdíl $E(x_{\text{heur}}) - E_{\text{LP}}^*$ tak dává **zaručený certifikát suboptimality bez jediného volání celočíselného řešiče**. Na našich 9 instancích činí tato apriorní mez u hladové heuristiky pro přesnou plochu v průměru jen $0{,}169$ z celkové energie $\sim 162$ (relativní odchylka od optima je tedy zaručeně pod **$0{,}11\,\%$**; na `bbbc_I01`, `bbbc_L21` a `sim_2` je dokonce přesně **$0$**, takže víme, že heuristika našla globální optimum!).

---

### Shrnutí odpovědí na otázky k zamyšlení
* **Kdy je LP dobrou dolní mezí pro černobílou úlohu a kdy ne?**
  LP je výbornou (dokonce exaktní) dolní mezí vždy, když požadovaná plocha $A$ leží přímo na dolním konvexním obalu funkce $E_{\text{ILP}}(A)$ (např. `bbbc_I01`, `bbbc_L21`, `sim_2`), nebo když má přeskočený šedý ostrůvek $x^{(2)} \setminus x^{(1)}$ malý počet pixelů $m = A_2 - A_1$ vzhledem k celé masce. Naopak znatelná mezera mezi LP a černobílou úlohou vznikne při **velkém $\lambda$ a malé mřížce či velkém kompaktním bloku** (kdy $E_{\text{ILP}}(A)$ má hlubokou nekonvexní proláklinu mezi $A_1=0$ a velkým kompaktním útvarem $A_2$ – LP si neoprávněně započte jen zlomek $\alpha$ jeho obvodu, zatímco každá černobílá maska s plochou $A = \alpha A_2$ má kvůli izoperimetrické nerovnosti obvod úměrný $\sqrt{\alpha}$, nikoli $\alpha$, neboť $\sqrt{\alpha} > \alpha$ pro $\alpha \in (0, 1)$).
* **Jak zachází hranicový člen s plochou jádra a jaký požadavek na plochu je rozumný?**
  Hranicový člen $\lambda \sum |x_i - x_j|$ má systematickou tendenci **masku smršťovat** (*shrinking bias*): osekává ostré rohy a zcela maže menší či slaběji barvená jaderná tělíska, u nichž datový zisk nepřeváží jejich obvod. Požadavek na plochu tomu účinně brání, ale **rozumný je požadavek s tolerancí (např. $\pm 5\,\%$) nebo měkká penalizace**, nikoli tvrdá rovnost $\sum x_i = A$: tvrdá rovnost při nepřesném odhadu nutí model buď ukousnout kus jádra, nebo naopak přilepit nejjasnější šumový shluk z pozadí.

---

## 4. Nezávislé kontroly a testy

1. **Nezávislý přepočet energie (`spocitej_energii`):** Vypočítává datovou i hranicovou složku přímo z matic `obraz` a `maska` pomocí maticových diferencí v NumPy, zcela nezávisle na optimalizačním modelu v `CVXPY` i na grafových strukturách `networkx`. U každého modelu ověřujeme shodu s účelovou funkcí řešiče.
2. **Úplný výčet na `mini_4x4.npz` (`vystupy/kontrola_mini_4x4.csv`):** Prošli jsme všech $2^{16} = 65\,536$ černobílých masek. Globální minimum ($E = 0{,}679827$, plocha $6$) se shoduje se základním LP i minimálním řezem. Pro **všech 15 ploch $A = 1, \dots, 15$** se přesný MILP shoduje s úplným výčtem na 6 desetinných míst; pro $A \in \{3, 5, 9, 12, 13, 14\}$ leží diskrétní energie nad přímkou konvexního obalu LP (viz Obrázek 1a).
3. **Shoda LP a minimálního řezu:** V `minimalni_rez()` převádíme kapacity vynásobením konstantou $10^8$ a zaokrouhlením na `int64` (kvůli chybám `networkx` v plovoucí čárce) a energii řezu vždy přepočítáváme v `float64`. Na všech 9 instancích se energie LP a minimálního řezu shodují s přesností $< 10^{-8}$.
4. **Automatizované testy (`test_reseni.py`):** Test `test_odhali_zamerne_pokazene_reseni` cíleně podvrhne čtyři typy chybných řešení (prohozené $\mu_0 \leftrightarrow \mu_1$ odhalené porušením lokálního 1-pixelového optima, chybějící polovinu hran v účelové funkci řešiče, nezaokrouhlené šedé pixely v černobílém výstupu a nedodržení předepsané plochy) a ověří, že je kontrolní audit všechny zachytí.

---

## 5. Vlastní experiment: Odolnost vůči šumu a uživatelské čmáranice (`fg`/`bg`)

* **Výzkumná otázka:** *Jak rychle degraduje kvalita segmentace při zvyšování šumu $\sigma \in [0{,}10; 0{,}40]$ (zkracování expozice v šumové řadě `navic/sim_s010` až `sim_s040`), kdy více pomůže globální znalost plochy ($A \pm 5\,\%$) a kdy lokální čmáranice uživatele (`fg`/`bg`)? Poruší čmáranice celočíselnost LP?*

| Směrodatná odchylka šumu $\sigma$ | IoU prahování ($\lambda=0$) | IoU základní LP | IoU plocha $\pm 5\,\%$ (MILP) | IoU čmáranice `fg`/`bg` (čisté LP) | IoU čmáranice + plocha $\pm 5\,\%$ | Zlomk. px v LP s čmáranicemi |
|---:|---:|---:|---:|---:|---:|---:|
| 0,10 | 0,7414 | 0,7877 | 0,8203 | 0,8042 | **0,8395** | 0 |
| 0,15 | 0,6011 | 0,7691 | 0,8298 | 0,7927 | **0,8499** | 0 |
| 0,20 | 0,4846 | 0,7536 | 0,8202 | 0,7792 | **0,8326** | 0 |
| 0,25 | 0,4088 | 0,7532 | 0,7941 | 0,7786 | **0,8209** | 0 |
| 0,30 | 0,3721 | 0,7534 | 0,7583 | 0,7659 | **0,7864** | 0 |
| 0,35 | 0,3392 | 0,6774 | 0,6717 | **0,6802** | 0,6743 | 0 |
| 0,40 | 0,3149 | 0,5923 | 0,5935 | 0,6062 | **0,6079** | 0 |

![Experiment: šumová řada a čmáranice](vystupy/obr5_experiment_sum_cmaranice.png)

* **Závěr experimentu:**
  1. **Matematická vlastnost čmáranic:** Na všech 21 snímcích šumové řady i na všech 9 hlavních instancích vrátilo spojité LP s čmáranicemi **0 zlomkových pixelů** (a zvýšilo průměrné IoU na 9 instancích z `0,7659` na `0,7900`). Fixace mezí jednotlivých proměnných ($x_i = 1$, $x_j = 0$) totiž **zachovává totální unimodularitu** (v grafovém řezu odpovídá hranám s nekonečnou kapacitou ze zdroje / do stoku, přesně jako v nástrojích GrabCut a ilastik).
  2. **Plocha vs. čmáranice podle síly šumu:** Při nízkém až středním šumu ($\sigma \le 0{,}25$) je hlavní chybou základního modelu smršťování hranicí, takže globální informace o **ploše** přináší větší zisk než samotné čmáranice (`0,820` vs. `0,779` při $\sigma = 0{,}20$). Při extrémním šumu ($\sigma \ge 0{,}30$) už v pozadí vznikají falešné jasné shluky srovnatelné s jádrem – samotná plocha neví, *kde* v obraze jádro leží, zatímco **čmáranice** ho prostorově ukotví a získávají navrch. Kombinace obou informací dosahuje nejvyšší přesnosti (`IoU = 0,8058` na 9 hlavních instancích).

---

## 6. Co jsme oproti zadání upřesnili a připravenost na změny modelu

* **Upřesnění a volby oproti volnému zadání:**
  * Váhu délky hranice pro snímky $48 \times 48$ jsme stanovili na $\lambda = 0{,}12$ na základě statistického rozboru šumu a validace na `navic/sim_s025_*`.
  * „Pár procent“ v požadavku biologa jsme formalizovali jako symetrickou toleranci $\tau = \pm 5\,\%$ se zaokrouhlením na celočíselné počty pixelů $[\lceil 0{,}95 A \rceil, \lfloor 1{,}05 A \rfloor]$.
  * V `minimalni_rez()` jsme kapacity škálovali celočíselnou konstantou $10^8$ pro eliminaci numerických chyb `networkx.minimum_cut`.
* **Jak se do modelu v `CVXPY` promítnou typické obměny zadání („co když“):**
  * *Jádro musí obsahovat daný pixel $(r, c)$ (nebo nesmí obsahovat $(r', c')$):* Přidání rovnosti `omezeni.append(x[r, c] == 1)` (resp. `x[r', c'] == 0` nebo indexů do `fg`/`bg`) – totální unimodularita zůstane zachována.
  * *Plocha smí být nejvýš $A$ (nebo aspoň $A$):* Jednostranná nerovnost `cp.sum(x) <= A` (volání `vyres_model(..., plocha_max=A)`).
  * *8-okolí (započtení úhlopříčných sousedů s vahou např. $\lambda / \sqrt{2}$):* V `CVXPY` stačí přidat dvě nezáporné maticové proměnné pro obě úhlopříčky (`x[:-1, :-1] - x[1:, 1:] <= z_d1` a `x[:-1, 1:] - x[1:, :-1] <= z_d2`, plus opačná znaménka). Protože každá hrana stále váže jen dva pixely se submodulární cenou $\lambda_{\text{diag}}|x_i - x_j|$ ($\lambda_{\text{diag}} > 0$), **zůstává matice základního LP totálně unimodulární a nadále exaktně funguje i minimální řez grafu!**
  * *Měkká penalizace plochy $\gamma |\sum_i x_i - A|$ v účelové funkci:* Zavede se jediná nezáporná proměnná `t = cp.Variable(nonneg=True)` s omezeními `cp.sum(x) - A <= t`, `A - cp.sum(x) <= t` a členem `+ gamma * t` v cíli (případně v `CVXPY` přímo `+ gamma * cp.abs(cp.sum(x) - A)`).
