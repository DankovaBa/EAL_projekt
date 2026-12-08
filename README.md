# Projekt z optimalizace 2026 – tým 9

| Člen | Login |
|---|---|
| Adam Tvrz | 247 312 |
| Barbora Daňková | 247 216 |
| Hana Lišková | 247 265 |

## Struktura

| Složka | Obsah |
|---|---|
| `model-uloha/` | modelová úloha (M, přesný model LP/QP/MILP a řešič): M04 – Segmentace jader: spojitá úloha, která vrátí černobílý obraz |
| `simulacni-uloha/` | simulační úloha (S, black box se simulátorem): S05 – Tetris: váhy, které vydrží i na nových hrách |
| `blackbox/` | řešič společné black-box soutěže (`blackbox/solve.py`) |
| `bonus-B09/` | vizuální bonus B09 – Evoluce autíček (`bonus-B09/reseni.py`, `bonus-B09/evoluce.gif`) |

```
model-uloha/       reseni.py, README.md, data/, vystupy/, testy/test_model.py
simulacni-uloha/   reseni.py, simulator.py a data/ (z archivu úlohy), README.md,
                   vystupy/, testy/test_simulace.py
blackbox/          solve.py, spust_lokalne.py, README.md, vystupy/, testy/
```

Každá složka má vlastní `README.md` s modelem, výsledky a interpretací.

## Spuštění

Potřebujete [uv](https://docs.astral.sh/uv/). Na čistém stroji:

```bash
uv sync
uv run python spust_vse.py      # obě úlohy + lokální test black boxu
uv run pytest                   # všechny kontroly
```

Vše, co je v README modelové a simulační úlohy uvedeno jako výsledek,
musí tento příkaz znovu vytvořit (tabulky a grafy v `*/vystupy/`).
`spust_vse.py` jde spustit z libovolného adresáře. Black box v něm jen
rychle vyzkouší, že `blackbox/solve.py` běží, a nic neukládá; experimenty
pro `blackbox/README.md` pouštějte zvlášť přes
`uv run python blackbox/spust_lokalne.py` (zapisuje do `blackbox/vystupy/`).

V nevyplněné šabloně `spust_vse.py` u obou úloh záměrně skončí chybou
(`NotImplementedError`, u simulační úlohy nejdřív chybějící `simulator.py`):
kostru je potřeba doplnit.
`uv run pytest` s prázdnou kostrou neselže, ale zelená není: testy, které
máte doplnit, se hlásí jako přeskočené („doplňte test chybného řešení“),
a test simulační úlohy se přeskočí, dokud ve složce není `simulator.py`
a uložené řešení `vystupy/reseni.json`.

### Modul black boxu

Modul `omm-blackbox` se instaluje sám při `uv sync` z wheelu ve vydání
[blackbox-v0.1.0](https://github.com/tomasvicar/OMM-public/releases/tag/blackbox-v0.1.0).
Wheely jsou pro Linux (x86_64, aarch64), Windows (64bit) a macOS (Apple
Silicon i Intel); `uv` vybere ten pro váš systém. Kdyby instalace na vašem
systému selhala, napište vyučujícímu.

### Vlastní knihovny

Prostředí si upravte, jak potřebujete: další knihovnu přidáte příkazem
`uv add <balík>` (zapíše se do `pyproject.toml` i `uv.lock`, commitněte
obojí). Šablona už obsahuje i hotové optimalizátory `cma` (CMA-ES)
a `optuna`; v simulační úloze je smíte použít. Výjimkou je **řešič
black-box soutěže** v `blackbox/`: tam hotové optimalizační algoritmy (`scipy.optimize`, `cma`, `optuna`, …)
povolené nejsou, viz pravidla soutěže.

## Co patří do repozitáře

- **`uv.lock`** – vznikne při `uv sync`; commitněte ho, aby se na čistém
  stroji nainstalovaly přesně stejné verze knihoven.
- **Data úloh** v `model-uloha/data/` a `simulacni-uloha/data/` a simulátor
  `simulacni-uloha/simulator.py` (z archivu úlohy) – commitněte je (jsou malá), aby
  `spust_vse.py` prošel bez dalšího stahování.
- **Vybrané řešení simulační úlohy** (výchozí `simulacni-uloha/vystupy/reseni.json`,
  zapíše ho `reseni.py`) – test ho přepočítá simulátorem.
- Kód, testy, README složek a výstupy, na které se v README odkazujete.
- Nepatří sem `.venv/` ani mezivýsledky (hlídá `.gitignore`).

Složky úloh mají v názvu pomlčku, takže nejsou balíky: testy načítají
`reseni.py` ze souboru (funkce `nacti_reseni` v `testy/`). Samotné
`import reseni` nepoužívejte – obě úlohy mají soubor `reseni.py` a test by
mohl tiše testovat kód druhé úlohy.

## Použití AI

Z pohledu samotných výstupů udělaly AI nástroje a agenti (Codex a Antigravity) prakticky všechno – od orientace v zadání a formulace modelu přes texty až po samotný kód a jeho ladění. Kódu nakonec nebylo tolik, ale projekt byl zadán natolik široce, že se na něj podle nás bez širokého zapojení AI ani rozumně odpovědět nedá.
Naše práce se tak změnila v nekonečné promptování, balancování s usage quotas a kontextovým oknem a promazávání balastu. Z pohledu studenta je tento přístup trochu depresivní – oproti vlastní cesty, jsme měli často pocit, že nám vlak tempa projektu ujel a my se jen snažíme udržet nad celkem kontrolu. Možná je to ale jen prostě nejasná doba jak to vlastně má všechno vypadat. Ale fér přiznat že v každém případě bychom k AI použití asi stejně sklouzli...

Ověřování výstupů proto spočívalo hlavně v neustálých diskuzích o metodologii. Nechávali jsme si od AI použité metody a kroky opakovaně vysvětlovat, zpětně ji konfrontovali se zadáním, testovali funkčnost (nebo spíš i ji nechali testovat funkčnost) a vraceli ji z různých slepých uliček a over-confident tvrzení. Ale dost možná je to nakonec stejně nějak špatně. Přínosem tohoto stylu práce tak možná nakonec bylo, že jsme se o metodách alespoň něco dozvěděli právě tím, že jsme se AI dokola ptali, co a proč vlastně dělá. Díky těmto zpětným revizím a společnému rozebírání výsledků v týmu  částem projektu rámcově snad rozumíme a nějak ji obhájíme.

