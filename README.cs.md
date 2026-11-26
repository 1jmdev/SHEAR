# SHEAR

[English](README.md) · **Čeština**

**SHEAR zmenšuje velké jazykové modely tím, že z jejich expertů odstraní části, které model potřebuje nejméně.**

Z modelu Qwen3.5-35B-A3B odstraní **25 % parametrů expertů** (32,2 → 24,2 miliardy) za **méně než 10 minut** na jedné grafické kartě H200. Všichni experti zůstanou, jen budou užší.

## 1. Co je Mixture of Experts?

Jazykový model je program, který dostane text a hádá, co bude dál. Obsahuje miliardy čísel, kterým se říká **parametry**. Nikdo je nepsal ručně, vznikly při **tréninku**: model hádal další slova v obrovském množství textů a po každé chybě se parametry trochu upravily.

Výpočet probíhá v krocích za sebou, kterým se říká **vrstvy**. Výstup jedné vrstvy je vstupem další, jako v pipeline. Qwen3.5-35B-A3B jich má 40.

Model typu Mixture of Experts (MoE, „směs expertů“) má v každé vrstvě místo jednoho velkého výpočtu mnoho malých. Říká se jim **experti** a každý má vlastní parametry. Pro každé slovo se spustí jen někteří. Vybírá je **router**, podobně jako load balancer vybírá servery, jen podle obsahu požadavku.

![Router oboduje všechny experty, výstup tvoří ti nejlepší a sdílený expert](docs/images/01_moe.cs.svg)

Model píše text po tokenech (token je slovo nebo jeho část). Na obrázku už má napsáno „Na okně sedí **kočka**“ a hledá, co bude dál.

**„Kočka“ je poslední token, který už v textu je.** Ten teď prochází modelem. **Nový token** je ten, který v textu ještě není, na obrázku „?“. Model ho odhadne až na konci.

V každé vrstvě se s tokenem „kočka“ stane toto:

1. **Router** dá každému expertovi skóre.
2. Spustí se jen **experti s nejlepším skóre**. Čím vyšší skóre, tím větší vliv na výsledek.
3. **Sdílený expert** běží pro každý token.
4. Jejich výstupy se **sečtou** a pokračují do další vrstvy.

Po poslední vrstvě model odhadne nový token, třeba „a“, a připíše ho k textu. Posledním tokenem je teď „a“ a celé se to opakuje.

Obrázek je zjednodušený. Qwen3.5-35B-A3B vybírá v každé ze 40 vrstev **8 nejlepších z 256** expertů a k nim přidá jednoho sdíleného.

**V čem je problém:** najednou běží jen pár expertů, ale v paměti musí být všichni.

## 2. Jak router vybírá experty?

Pomocí jednoho **matrix multiplication**:

![Matrix routeru vynásobený vektorem tokenu dá skóre každého experta](docs/images/02_router.cs.svg)

1. **Token je pole 2048 čísel** (vektor). Počítač neumí počítat se slovem „kočka“, proto má model tabulku, kde má každý token svůj řádek s 2048 čísly. Je to jako lookup podle ID. Každá vrstva pak tato čísla upraví podle předchozích slov, takže „koruna“ jako peníze a „koruna“ stromu skončí s jinými čísly.
2. **Router je matrix 256 × 2048 parametrů.** Každý řádek patří jednomu expertovi a má **2048 parametrů**. Vektor se s každým tokenem mění, parametry routeru jsou pro všechny tokeny stejné.
3. **Matrix × vektor = 256 skóre**, jedno pro každého experta. Čím víc se řádek s vektorem shoduje, tím vyšší skóre vyjde.
4. **Spustí se 8 expertů s nejvyšším skóre** (na obrázku 3).

**Proč vyhrál expert 2?** Jeho řádek má stejné barvy jako vektor „kočka“, takže mu vyšlo nejvyšší skóre. Expert 5 má většinu barev jiných, takže mu vyšlo nízké.

**Kde se vzaly parametry routeru?** Naučily se při tréninku původního modelu, stejně jako všechny ostatní. Pokaždé, když model špatně předpověděl další token, se parametry routeru i expertů trochu upravily. Řádky tak postupně začaly odpovídat tokenům, se kterými jejich expert umí pomoct.

<details>
<summary>Vyhraje expert 2 i u jiných tokenů?</summary>

Ne nutně. Jiný token se podobá jiným řádkům, takže vyhrají jiní experti.

</details>

<details>
<summary>Je jeden expert na matematiku a jiný na kód?</summary>

Nikdo jim témata nepřiděluje. Každý expert si specializaci najde sám při tréninku a často nemá jednoduché pojmenování.

</details>

## 3. Co odstraňujeme?

Uvnitř každého experta prochází vstup přes **skryté kanály** na výstup. Každá čára na obrázku je parametr, tedy číslo, které se model naučil.

S kanálem zmizí i **všechny parametry, které k němu vedou a které z něj vycházejí**:

![Dva z osmi skrytých kanálů zmizí i se svými parametry](docs/images/03_channels.cs.svg)

Parametry jsou uložené v matrixech. S kanálem smažeme jeho řádek a sloupec, takže se matrixy opravdu **zmenší**. Nejsou jen vyplněné nulami.

![Odstranění kanálů smaže řádky a sloupce matrixů parametrů](docs/images/04_matrices.cs.svg)

Kanály odstraňujeme jen ze směrovaných expertů, tedy těch, které vybírá router. Sdílený expert si svou velikost nechá.

<details>
<summary>Co je skrytý kanál?</summary>

Jeden malý detektor uvnitř experta. Reaguje na něco v tokenu a výstupní parametry určují, jak tato reakce změní výsledek.

</details>

<details>
<summary>Proč 25 %?</summary>

Je to výchozí hodnota, kterou můžete změnit. Když odstraníme víc, ušetříme víc paměti, ale ztratíme víc kvality.

</details>

<details>
<summary>Proč neodstranit celé experty?</summary>

Každého experta mohou některé tokeny potřebovat. Zúžením odstraníme nahraditelné části každého z nich a zbytek necháme.

</details>

## 4. Jak vybíráme, které kanály odstranit?

Necháme model pracovat a sledujeme, které kanály potřebuje. Pustíme do něj **prompty a texty z 8 oblastí**, kterým říkáme **kalibrační data**. Je to jako profiler: pustíme program na typických vstupech a měříme, co opravdu používá.

U každého kanálu se ptáme: **jak moc by se změnil výstup, kdyby kanál zmizel a ostatní se ho pokusily nahradit?**

- **Velká změna:** kanál je důležitý, necháme ho.
- **Malá změna:** ostatní ho dokážou nahradit, odstraníme ho.

### Jak to vypadá v praxi?

![Kanál B je kopie kanálu A, kanál C je jedinečný](docs/images/05_importance.cs.svg)

- **B reaguje stejně jako A.** B odstraníme a u A zesílíme výstupní parametry, aby zastal práci obou.
- **C reaguje jinak.** Nikdo ho nenahradí, takže zůstane.

Jakmile B zmizí, A už nemá kopii a stane se důležitým. Proto **po každém odstranění odhady přepočítáme**.

### Proč prompty z více oblastí?

Jedna oblast nestačí. Kanál, který vypadá zbytečně u běžného textu, může být zásadní pro kód. Každá oblast má proto **podíl**, který určuje, jak moc se počítá.

![Prompty z osmi oblastí rozhodují, které kanály odstraníme](docs/images/06_calibration.cs.svg)

<details>
<summary>Jaké datasety používáme?</summary>

| Oblast | Dataset | Podíl |
|---|---|---|
| Obecný text | WikiText-2 | 40 % |
| Více jazyků | Aya | 15 % |
| Znalosti | pomocná trénovací sada MMLU | 15 % |
| Uvažování | GSM8K, MathQA | 6 % |
| Matematika | MATH | 6 % |
| Kód | MBPP | 6 % |
| Přírodní vědy | SciQ | 6 % |
| Dialog | UltraChat 200k | 6 % |

Ke kalibraci používáme jen trénovací data. Kvalitu měříme na oddělených testovacích datech.

</details>

<details>
<summary>Opravdu zkoušíme odstranit každý kanál a znovu spustit model?</summary>

Ne, trvalo by to příliš dlouho. Zaznamenáme, jak silně kanály reagují a jak často reagují společně. Z toho lze dopad každého odstranění přímo spočítat.

</details>

<details>
<summary>Proč má obecný text 40 %?</summary>

Podíly jsou naše volba, ne pravidlo. Obecný text je nejširší oblast. Změnit je můžete pomocí <code>--domain-weights</code>.

</details>

<details>
<summary>Naučí se model odpovědi z těchto promptů?</summary>

Při výběru slouží jen k měření kanálů. Doladění pak vrstvu učí napodobit na nich výstup původní vrstvy, ne správné odpovědi.

</details>

## 5. Přijde každý expert o stejnou část?

Ne. Všechny kanály ve vrstvě soutěží mezi sebou. **Důležitější experti zůstanou širocí, ostatní se zúží.**

![Experti si nechají různý počet kanálů](docs/images/07_widths.cs.svg)

Ve skutečném modelu má každý expert na začátku 512 kanálů a nechá si jich **alespoň 128**. Z každé vrstvy ale celkem odstraníme vždy stejný podíl: 25 %.

<details>
<summary>Proč alespoň 128 kanálů?</summary>

Aby fungovali i experti, které naše prompty používají zřídka. Mohou být potřeba pro text, který jsme neměřili.

</details>

## 6. Jak napravíme škody?

Model zpracováváme po jednotlivých vrstvách:

![Měření, odstranění, kompenzace a doladění každé vrstvy](docs/images/08_steps.cs.svg)

1. **Měření:** zjistíme, jak moc je který kanál potřeba.
2. **Odstranění:** zahodíme ty nejméně potřebné.
3. **Kompenzace:** přepočítáme zbylé výstupní parametry tak, aby převzaly práci odstraněných kanálů.
4. **Doladění:** vrstvu včetně routeru a sdíleného experta krátce dotrénujeme, aby dávala téměř stejný výstup jako původní.

Další vrstvu měříme až za **už zmenšenými** vrstvami před ní, takže může část jejich chyby opravit.

<details>
<summary>Proč je to tak rychlé?</summary>

Netrénujeme znovu celý model. Každá vrstva potřebuje jedno měření, jeden výpočet a 64 krátkých tréninkových kroků.

</details>

## 7. Jak dobrý je výsledek?

**Perplexita** je běžná metrika jazykových modelů. Říká, jak moc si model není jistý dalším slovem. Nižší je lepší, takže malý nárůst znamená malou ztrátu kvality.

![Nárůst perplexity podle oblasti](docs/images/09_results.cs.svg)

Úspěšnost na 1 710 otázkách ze znalostního testu MMLU klesla oproti původnímu modelu relativně o **2,1 %**.

- **Nejvíc trpí vícejazyčný text**, a to o +6,7 %.
- **Čím méně odstraníme, tím menší je ztráta.** Při 10 % se vše kromě vícejazyčného textu zhorší nejvýše asi o 1 %.
- **Zatím neběží rychleji.** Model zabírá méně paměti, ale pro rychlý běh je ještě potřeba specializovaný kód pro různě široké experty.
- **Vyzkoušeno jen na jednom modelu**, Qwen3.5-35B-A3B.

## 8. Spuštění

Potřebujete [uv](https://docs.astral.sh/uv/) a účet na [Modalu](https://modal.com), kde běží grafická karta.

```sh
# 1. Stažení modelu a příprava dat (jednou, bez GPU)
uv run modal run modal_app.py::prefetch_assets

# 2. Kontrola, že vše funguje
uv run modal run modal_app.py::smoke_test

# 3. Zmenšení modelu
uv run modal run modal_app.py::prune_model
```

Pokud chcete odstranit jiný podíl, například 10 %:

```sh
uv run modal run modal_app.py::prune_model --ratio 0.1
```

Zmenšený model a zpráva o kvalitě se uloží do `/cache/runs/` na Modal volume `shear-cache`. Model načtete pomocí `shear.packing.load_packed`.
