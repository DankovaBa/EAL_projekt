# B04 – String art: Cajal z nití

Řešení bonusové úlohy [B04 – String art: Cajal z nití](https://tomasvicar.github.io/OMM-public/projekt/bonusy/B04.html). Cílem bylo vybrat nejvýše 2 000 tětiv tak, aby se výsledný obraz co nejlépe shodoval s předlohou. Zpracovali jsme všechny tři cíle: Cajalův portrét, Grace Hopper a kresbu neuronu.

![Cajal – finální výsledek a průběh tkaní](vystupy/cajal_prubeh.gif)

## Spuštění jedním příkazem

Z kořene repozitáře:

```bash
uv run --project bonus-B04 python bonus-B04/reseni.py
```

`uv` vytvoří prostředí podle `pyproject.toml`, nainstaluje závislosti a spustí tři optimalizace i LP relaxaci. Výsledky uloží do `bonus-04/vystupy/`.

## Co jsme zkusili

1. **Úplný deterministický hladový výběr** pro všechny tři obrázky. Předpočítali jsme řídké krytí všech 14 490 tětiv a v každém kroku vyhodnotili všechny dosud nepoužité možnosti. Krytí nití skládáme násobením světla podle zadání. Výběr počítáme na mřížce 40 × 40 vytvořené průměrováním bloků 4 × 4 px, jak doporučuje nápověda; finální obraz i jeho MAE vyhodnocujeme v plném rozlišení 160 × 160 po rozmazání σ = 1 px.
2. **LP relaxaci a dvě zaokrouhlení** pro Cajalův obraz. Na mřížce 40 × 40 jsme minimalizovali aditivní L1 chybu při 0 ≤ wⱼ ≤ 1 a Σwⱼ ≤ 2 000. Zaokrouhlovali jsme prahem 0,5 a výběrem vah nejbližším zaokrouhlenému součtu LP řešení. Zaokrouhlené nitě jsme následně vykreslili saturovaným modelem a změřili jejich plnou MAE.
3. **Souvislou nit** pro Cajalův obraz. Po první globálně nejlepší tětivě jsme povolili jen další tětivy navazující na aktuální hřebík. Vyzkoušeli jsme oba směry začátku a ponechali cestu s nižší plnou MAE.
4. **Počet hřebíků a krytí α** pro Cajalův obraz. Změnili jsme počet hřebíků z 180 na 120 a 240 a α z 0,06 na 0,03 a 0,09. Také jsme změřili bílou nit na černém podkladu; v tomto případě jsme fitovali jas cílového obrázku.
5. ** Pozorování ruznych snímek a ich srovnání ** Fotografie obličeje obsahuje velké, plynulé plochy světla a stínu, které lze dobře přiblížit překryvem dlouhých tětiv. Kresba neuronu je tvořená tenkými, větvícími se čarami. Tětivy jsou rovné a musí spojovat hřebíky vzdálené alespoň 10 pozic, takže jemné větve nelze snadno vykreslit bez vzniku dalších nežádoucích čar. Rozmazání a optimalizace na rastru 40 × 40 navíc potlačují část detailů.

## Výsledky hlavního běhu

Chybu počítáme jako MAE po Gaussově rozmazání uvnitř kruhu. Uvádíme chybu prázdného plátna i chybu dodaného počátečního výběru 2 000 náhodných nití ze `ukaz_start.py` se seedem 0.

| Motiv | Nití ve výsledku | Prázdné plátno | `ukaz_start.py` (2 000 nití) | Výsledná MAE |
|---|---:|---:|---:|---:|
| Cajal | 1 948 | 0,4466 | 0,2136 | **0,0835** |
| Grace Hopper | 2 000 | 0,5959 | 0,2201 | **0,1403** |
| Neuron | 757 | 0,2418 | 0,2673 | **0,1060** |

### Cajal

![Cajal – první snímek je výsledek, poté průběh tkaní](vystupy/cajal_prubeh.gif)

### Grace Hopper

![Grace Hopperová – první snímek je výsledek, poté průběh tkaní](vystupy/hopper_prubeh.gif)

### Neuron

![Neuron – první snímek je výsledek, poté průběh tkaní](vystupy/neuron_prubeh.gif)

### Průběh optimalizace a počáteční stav

![MAE během úplného hladového výběru a počáteční MAE](vystupy/optimalizace_srovnani.png)

Graf zobrazuje MAE výsledku po plném vykreslení a rozmazání každých 100 nití. Přerušovaná čára značí počáteční stav ze `ukaz_start.py`; tečkovaná čára prázdné plátno.

## Doplňkové měření na Cajalovi

### LP relaxace a zaokrouhlení

HiGHS vyřešil aditivní LP s optimální hodnotou součtu absolutních odchylek 38,9611 na 1 228 pixelech mřížky. Z 14 490 vah bylo **828 zlomkových** při toleranci 10⁻⁶; nenulových vah bylo 1 830 a jejich součet 1 389,43, takže limit K nebyl aktivní.

| Řešení | Počet nití | Plná MAE po saturaci a rozmazání |
|---|---:|---:|
| Prahové zaokrouhlení w ≥ 0,5 | 1 375 | 0,13437 |
| Nejvyšší váhy, počet = round(Σw) | 1 389 | 0,13248 |
| Úplný hladový výběr | 1 948 | **0,08353** |

LP model používá aditivní krytí a ignoruje saturaci. Jeho řešení proto není přímo utkatelné; po zaokrouhlení jsme chybu znovu spočítali původním násobným modelem.

### Jedna souvislá nit

Nejlepší z obou otestovaných orientací použila 2 000 navazujících tětiv a dosáhla MAE **0,083597**. Úplný hladový výběr bez podmínky souvislosti měl MAE 0,083533 při 1 948 nitích. V tomto pokusu tedy souvislá trasa dosáhla téměř stejné chyby. Jde o výsledek konkrétního hladového postupu se dvěma orientacemi první tětivy, ne o globální optimum tras.

### Počet hřebíků, krytí nitě a podklad

Krytí α je v modelu proxy pro tloušťku nitě, nikoli fyzikálně kalibrovaný průměr. Ve všech případech jsme měnili jen uvedené nastavení a použili úplný hladový výběr.

| Nastavení | Přípustných tětiv | Nití | Výsledná MAE | Počáteční MAE |
|---|---:|---:|---:|---:|
| 120 hřebíků, α = 0,06 | 6 060 | 1 805 | 0,10088 | 0,22313 |
| 180 hřebíků, α = 0,06 | 14 490 | 1 948 | 0,08353 | 0,21362 |
| 240 hřebíků, α = 0,06 | 26 520 | 2 000 | **0,08001** | 0,22336 |
| 180 hřebíků, α = 0,03 | 14 490 | 2 000 | 0,16913 | 0,25907 |
| 180 hřebíků, α = 0,09 | 14 490 | 1 331 | **0,08147** | 0,25628 |
| Bílá nit na černém, α = 0,06 | 14 490 | 2 000 | 0,13859 | 0,25663 |

Vyšší počet hřebíků zlepšil MAE jen mírně a zvýšil počet možností. Krytí α = 0,03 bylo při limitu 2 000 nití příliš slabé; α = 0,09 dosáhlo podobné MAE s méně nitěmi. Bílá nit na černém podkladu obraz také přiblížila cíli, ale v tomto běhu měla vyšší MAE než černá nit na bílém. Barevné nitě jsme neměřili, protože všechny dodané cíle jsou černobílé a chybí nám barevný referenční obraz.

## Co fungovalo a co ne

- **Fungovalo úplné prohledání kandidátů.** V každém kroku jsme s využitím předpočítaného řídkého krytí vyhodnotili všechny dosud nepoužité tětivy a obraz průběžně aktualizovali. Vybraný tah je nejlepší další tah v hladovém postupu na mřížce 40 × 40; tento postup ale nezaručuje globální optimum.
- **LP relaxace poskytla řešení s mnoha zlomkovými vahami.** Obě testovaná zaokrouhlení dala horší plnou MAE než hladový výběr, ale umožnila nám změřit dopad relaxace a zaokrouhlení.
- **Souvislá nit byla pro Cajalův motiv dosažitelná** s téměř stejnou MAE jako nesouvislý výběr v našem konkrétním pokusu.
- **Více hřebíků a vyšší α pomohly jen omezeně.** Větší množina tětiv zvyšuje výpočetní náročnost; nízké α potřebovalo celý limit nití a přesto zůstalo méně přesné.

## Soubory

- `reseni.py` – hlavní běh pro všechny tři cíle včetně LP experimentu.
- `lp_relaxace.py` – LP model, který volá hlavní skript.
- `data/` – cílové obrázky, parametry, původ obrázků a dodaný `ukaz_start.py`.
- `vystupy/*_vysledek.png`, `*_prubeh.gif` – finální kresby a GIFy.
- `vystupy/optimalizace_srovnani.png` – společný graf průběhu a počáteční MAE.
- `vystupy/*_tetivy.csv`, `*_metriky.json`, `porovnani.csv`, `souhrn.json` – vybrané tětivy a výsledky běhů.
- `vystupy/cajal_lp_relaxace.json`, `cajal_lp_zaokrouhleni.csv` – výsledky LP relaxace a zaokrouhlení.
