# Expert Compact i upstream 3.0.6 · 14 grudnia 2026

**W 85 z 85 odczytów Rust i upstream wybrały tę samą opcję.** W wersji
`078d2bb0` średnia bezwzględna różnica prawdopodobieństw spadła z 0,561 do
0,256 punktu procentowego, a największa z 14,48 do 3,96 punktu. Przy progu
0,90 pozostał jeden przypadek, w którym tylko Rust zaakceptowałby odpowiedź.

## Co się zmieniło

W domyślnym profilu CUDA Expert Compact oblicza uwagę kaflami po 64 klucze
wstecz w warstwach lokalnych i po 32 do przodu w globalnych. Akumulatory
i mianownik softmax pozostają w FP32. Przed mnożeniem przez V silnik
zaokrągla nienormalizowane wagi do BF16. Dzieli wynik po ostatnim kaflu.
Końcowy odczyt z jednego tokenu zachowuje grupowaną uwagę FP32.
RMSNorm dla szerokości 256, 512 i 2816 w dekoderze odtwarza kolejność
redukcji z kodu Tritona. Wagi modelu, progi i temperatury pozostały bez zmian.

Profil `cortex-expert-compact.v1` ma oddzielny identyfikator zestawu kerneli.
Diagnostyczne dopasowanie z zaokrąglonym odczytem i nową uwagą wymaga
`attention_kernel` w sekcji `basal_rs`. Domyślna kalibracja upstream
zachowuje własny format.

## Rozkład błędów

Pierwsze 49 odczytów pochodzi z [poprzedniego pomiaru](../upstream-306-2026-12-14/README.md).
Dodaliśmy 36 odczytów z 15 innych żądań. Oba zestawy służyły do oceny
wariantów. Wyniki nie są oceną na niezależnym zbiorze produkcyjnym.

W tabeli każde prawdopodobieństwo opcji po kalibracji ma tę samą wagę.
Mediana, średnia, p95 i maksimum dotyczą bezwzględnych różnic w punktach
procentowych. Dla p95 bierzemy element o pozycji `ceil(0,95 × N)` po
sortowaniu rosnącym, licząc od 1. Ostatnia kolumna podaje największą
bezwzględną różnicę logitu przed temperaturą.

| Próba | Rust | Opcje | Mediana | Średnia | p95 | Maksimum | Logit |
|---|---|---:|---:|---:|---:|---:|---:|
| 49 | `d166c5fc` | 147 | 0,0117 | 0,3463 | 1,0853 | 12,8857 | 1,8020 |
| 49 | `078d2bb0` | 147 | 0,0062 | 0,2256 | 1,5330 | 3,2988 | 0,5541 |
| 36 | `d166c5fc` | 99 | 0,0168 | 0,8785 | 5,0201 | 14,4823 | 0,8869 |
| 36 | `078d2bb0` | 99 | 0,0277 | 0,3023 | 1,3100 | 3,9635 | 0,9043 |
| 85 | `d166c5fc` | 246 | 0,0127 | 0,5605 | 2,5131 | 14,4823 | 1,8020 |
| 85 | `078d2bb0` | 246 | 0,0106 | 0,2564 | 1,3100 | 3,9635 | 0,9043 |

W 45 odczytach największa różnica wśród opcji zmalała, w 40 wzrosła.
Największe pogorszenie wystąpiło pod indeksem 31, z 0,70 do 3,30 punktu
procentowego. W pierwotnej próbie wzrosło p95, a w dodatkowej mediana
i maksymalny błąd logitu. Na obu próbach razem zmalały wszystkie metryki
z tabeli. Trafność decyzji wymaga osobnego badania z etykietami.

| Odczyt | Upstream | Przed | Po |
|---|---:|---:|---:|
| 4 · `ch-04` | 0,818498 | 0,947355 | 0,806656 |
| 61 · `so-structured-state/refund` | 0,598684 | 0,743506 | 0,587921 |
| 68 · `so-empty-structures/empty_obj_choice` | 0,897621 | 0,902848 | 0,910721 |

Próg 0,90 przykładamy do najwyższego `p_cal`. Rozbieżności dotyczą indeksów
4 i 68 przed zmianą oraz 68 po zmianie. To przykład reguły aplikacji.
Wewnętrzny próg 0,95 dotyczy surowego softmaxu przed kalibracją.

## Diagnostyka i odrzucone warianty

- Dla `ch-04` (196 tokenów) w osobnym przebiegu diagnostycznym Rust przed
  zmianą uzyskał 0,788169 na bramce i 0,952101 przed kalibracją po P1.
  Zakończył obliczenia na P1. Referencja miała około 0,7611 i 0,9377,
  więc wykonała P2. Wymuszenie P2 wyłącznie w diagnostyce dało w Rust
  0,834261 po kalibracji. Właściwe eksporty stosują standardowe bramki.
- Porównanie tensorów na kopii grafu pokazało identyczne wejście pierwszej
  warstwy. Po projekcji Q, normalizacji i RoPE różniło się 247 z 802 816
  elementów, po uwadze 161 971. Te liczby obejmują różnice wcześniejszych
  operacji. Po podaniu identycznych Q, K i V z referencji do końcowego
  kernela na RTX 4060 różniło się 25 z 802 816 elementów warstwy 0
  i 19 z 1 605 632 warstwy 5.
- Samo przejście na uwagę z BF16 bez zmian RMSNorm (`att`) zmieniło argmax
  indeksu 79. Wariant z osobnymi redukcjami FA2 i Tritona (`aligned`,
  `718becdc`) odtworzył bitowo oba izolowane wyjścia, lecz zmienił argmax
  indeksu 61. Oba warianty uzyskały 84/85. Wybrany wariant stosuje wspólny
  sposób aktualizacji maksimum i redukuje mianownik między wątkami raz na
  końcu. Każde binarium ma w archiwum osobną sumę SHA-256.

## Warunki i odtworzenie

- RTX 6000 Ada 48 GB, Rust CUDA 12.9.1 SM89. Baza `d166c5fc` odpowiada
  kodowi `e95796bc`. Pomiędzy nimi zmieniała się tylko dokumentacja.
  Powtórzenie bazowe dało identyczne logity i `p_cal` dla wszystkich 85 odczytów.
- Upstream 3.0.6 `76042bdeda3c02fb42fc82f8148647edc0cc4ca0`,
  Python 3.12.3, PyTorch 2.13.0+cu130, Transformers 5.17.0, Tokenizers 0.23.3.
  Graf CUDA BF16, `fast-nocompile`. Rewizja Expert Compact
  `57ee4ce3a55f415017b7ed508f2f0b21018d29de`, identyfikator wag
  `a384f761aa0b713d`, opublikowana kalibracja, jedna kolejność opcji.
  Upstream wybrał P1 w 70 i P2 w 15 odczytach. Długości wynosiły od 73 do
  10 040 tokenów. Upstream może grupować pytania, Rust liczy je pojedynczo.
- Zgadzają się prompty, tokeny, kody, permutacje i tryb dwukierunkowy.
  Porównanie odpowiedzi API w eksporcie potwierdziło zgodność pól i wyborów
  dla 39 pytań w 18 żądaniach. Kontrola Max Compact na rewizji
  `0b06f55698322bbc20f687cde8c08c782058c0f1` obejmuje pierwsze 49 odczytów.
  Logity i prawdopodobieństwa po kalibracji pozostały identyczne.
- Upstream nie obsługuje eager FP32 dla tych fizycznie spakowanych modeli.
  Mierzymy odległość od dostępnego wykonania BF16. Zgodność z FP32, wydajność,
  zużycie pamięci i zachowanie innych kart pozostają niepotwierdzone.

Ustaw `BASAL_UPSTREAM` zgodnie z [procedurą eksportu](../../docs/BENCHMARKS.md#cortex-compact),
`model` na katalog wag, a `basal` na ścieżkę do binarium CUDA z wybranej
rewizji Rust. Uruchom w nowym katalogu wynikowym dla każdej wersji.

```sh
set -eu
d=.cache/measurement-artifacts/expert-replay-$(date +%Y%m%d-%H%M%S)
mkdir -p "$d"
{ head -n 1 tools/reference/requests_fanout.jsonl
  sed -n '1p;7p' tools/bench/long_states.jsonl
} >"$d/main.jsonl"
{ sed -n '2,5p' tools/reference/requests_fanout.jsonl
  head -n 9 tools/reference/systemone_cases.jsonl
  sed -n '2,3p' tools/bench/long_states.jsonl
} >"$d/extra.jsonl"
export BASAL_TOKEN_BUDGET=4096 PYTORCH_ALLOC_CONF=expandable_segments:True
for part in main extra; do
  if [ "$part" = main ]; then set -- --n 44 --exact-cases
  else set -- --cases-only
  fi
  python -B tools/reference/export_reference_v3.py --model "$model" \
    --mode fast-nocompile --device cuda --dtype bfloat16 --orders 1 \
    "$@" --cases "$d/$part.jsonl" --out "$d/$part"
done
mkdir "$d/ref"
cp "$d/main/bench.jsonl" "$d/main/manifest.json" "$d/ref/"
cat "$d/main/systemone.jsonl" "$d/extra/systemone.jsonl" >"$d/ref/systemone.jsonl"
"$basal" export --model "$model" --inputs "$d/ref" --dtype bf16 --batching single \
  --gemm-table none --upstream --orders 1 --strict-calibration --out "$d/rust"
"$basal" compare --a "$d/ref" --b "$d/rust" --out "$d/compare.json"
```

Dla Max użyj wyłącznie eksportu z katalogu `main` jako `--inputs` i argumentu `--a` przy porównaniu z upstream. W odtworzeniu próby Expert indeksy 0–43 to bench,
44–48 to pierwsze trzy żądania, a 49–84 to dodatkowa próba.

## Dane

Archiwum zawiera wyniki w `reports/compact-numerics-2026-12-14/`.
Pary JSON i JSONL zawierają odpowiednio podsumowania i wszystkie odczyty
z logitami oraz rozkładem `p_cal`. Pliki `last` oznaczają bazę, `verified`
wybraną wersję, `att` i `aligned` odrzucone warianty, a `both` roboczy
wariant wspólnej redukcji z RMSNorm przed wersjonowaniem profilu.
`expert-repeat.json` i `max-regression.json` podają sumy kontrolne powtórzeń.
Dwa warianty uwagi z commitów `718becdc` i `078d2bb0` mają ten sam
identyfikator profilu. Do rozróżnienia pomiarów służą SHA kodu i binariów.

URI archiwum

```text
hf://buckets/itsoltech/basal-rs/measurements/compact-numerics-2026-12-14/3e6b1296f2643c767f94a134196ea7a0731b51c6b6d23d226adad31623ab1920/measurement-data.tar.gz
```

Pobrania z autoryzacją i anonimowe potwierdziły SHA-256 archiwum i wszystkie
wpisy w `SHA256SUMS`. W pustym katalogu wykonaj

```sh
sha=3e6b1296f2643c767f94a134196ea7a0731b51c6b6d23d226adad31623ab1920
hf buckets cp "hf://buckets/itsoltech/basal-rs/measurements/compact-numerics-2026-12-14/$sha/measurement-data.tar.gz" measurement-data.tar.gz
echo "$sha  measurement-data.tar.gz" | sha256sum -c -
tar -xzf measurement-data.tar.gz
sha256sum -c SHA256SUMS
```
