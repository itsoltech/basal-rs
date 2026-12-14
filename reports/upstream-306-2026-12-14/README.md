# Cortex Compact i Basal 3.0.6 · 14 grudnia 2026

Na RTX 6000 Ada każdy z trzech modeli wskazał tę samą opcję co graf CUDA
upstreamu w 49 z 49 odczytów. **Expert Compact wymaga osobnej oceny przy
automatyzacji opartej na progach.** Dla pytania `ch-04` (indeks 4, drugi
przebieg w referencji) zwycięska opcja dostała 0,818498 w Pythonie i 0,947355
w Rust. Na tym samym pytaniu Ultra Compact zwrócił odpowiednio 0,898343
i 0,915520. Przy progu 0,90 oba modele zaakceptowałyby odpowiedź tylko
w Rust. Ultra zachowuje tu wynik v0.1.18. W Max Compact żadna para wyników
nie przecinała tego progu. Ten przykład nie rozstrzyga poprawności odpowiedzi.

## Wyniki

Porównaliśmy po 44 pytania z `basal-bench` i pięć pytań z trzech żądań
w formacie upstream. Dla każdego modelu zgadzają się prompty, tokeny, litery,
permutacje, tryb dwukierunkowy i wyniki argmax po kalibracji. Kontrola
odpowiedzi endpointu objęła również typy i zestawy pól. W tabeli podajemy
bezwzględne różnice prawdopodobieństw po kalibracji w punktach procentowych
dla wszystkich 147 składowych rozkładów każdego modelu. P95 to element na
pozycji `ceil(0,95 × n)` po uporządkowaniu rosnąco, licząc od jednego.

| Model | Zgodny argmax | Mediana | P95 | Maksimum | Maks. różnica logitu | P1 / P2 upstream |
|---|---:|---:|---:|---:|---:|---:|
| Max Compact | 49/49 | 0,0123 | 0,6280 | 1,5646 | 0,2485 | 42 / 7 |
| Expert Compact | 49/49 | 0,0117 | 1,0853 | 12,8857 | 1,8020 | 42 / 7 |
| Ultra Compact | 49/49 | 0,0061 | 0,9184 | 4,5626 | 1,6347 | 45 / 4 |

Na dwóch nowych modelach `check-prompts --strict-calibration` potwierdził
po 49 porządków bez rozbieżności. Natywny serwer załadował oba jednocześnie
przy włączonej ścisłej kalibracji. Sprawdziliśmy `/health`, `/v1/models` oraz
`POST /v1/basal`. Oba modele przypisały zgłoszenie pękniętego ekranu do
`screen`. Ten dodatkowy odczyt HTTP nie wchodzi do tabeli.

**Regresja starszych modeli.** Porównanie z publicznym CUDA v0.1.18
(`d26dfd91`) dało bajtowo identyczne pary `bench.jsonl` i `systemone.jsonl`
dla Ultra Compact na RTX 6000 Ada oraz Omni Nano na RTX 4060. W obu próbach
było po 49 odczytów. Nano korzystał z wcześniejszych wejść `nano-wide`
z [pomiaru 3.0.5](../upstream-305-2026-12-12/README.md), `--batching tree`
i `--gemma-host-layers 1`.

## Wersje i ograniczenia

- Referencja [Basal 3.0.6](https://github.com/rkinas/basal/tree/76042bdeda3c02fb42fc82f8148647edc0cc4ca0),
  Python 3.12.3, PyTorch 2.13.0+cu130, Transformers 5.17.0, Tokenizers 0.23.3,
  `fast-nocompile`, graf CUDA BF16, `BASAL_TOKEN_BUDGET=4096`, jedna karta 48 GB.
- Rewizje Hugging Face Max `0b06f55698322bbc20f687cde8c08c782058c0f1`,
  Expert `57ee4ce3a55f415017b7ed508f2f0b21018d29de`,
  Ultra `fefa299ac98508860e43f744e1954021d48caa91`. Każdy model korzystał
  z własnego `CALIBRATION.json`. Referencje nie zgłosiły ostrzeżeń kalibracji.
- Rust CUDA 12.9.1, SM89. Pierwsze uruchomienie na `6d874fc2` zakończyło się
  **FAIL** przy ładowaniu nowych modeli. Kontrola dodatniości odrzucała
  prawidłowe ujemne skale FP16. W Max i Expert format MSE dopuszcza obie
  polaryzacje. Wyniki tych modeli i HTTP pochodzą z `9a5d83ff`.
  Dla Ultra i Nano porównano `6d874fc2` (wbudowany identyfikator z wcześniejszej
  kompilacji `f7360b03`, właściwy skrót binarium w archiwum).
  Późniejsze zabezpieczenia przenoszenia planów i reguł oraz domyślna data
  wydania API nie były częścią tego pomiaru. W zapisanej odpowiedzi HTTP
  widnieje wcześniejsza data.
- Maksymalna długość wyniosła 10 040 tokenów. Oba długie dokumenty zakończyły
  się w referencji na P1. Żaden odczyt, który kwalifikował się do WorkSet,
  nie wybrał P2 w referencji. Nie sprawdziliśmy drugiej karty ani wyboru ekspertów warstwa
  po warstwie. Nie ustaliliśmy przyczyny różnicy dla `ch-04`. Eksporter
  zapisuje przebiegi Pythona, Rust nie zapisuje ich w tym porównaniu.
- Fizyczne Compact nie udostępniają referencyjnej ścieżki eager FP32.
  Porównanie BF16 nie potwierdza zgodności z FP32, certyfikacji ryzyka,
  wydajności ani szczytowej pamięci. Zestaw nie reprezentuje ruchu produkcyjnego.

## Odtworzenie

Przygotuj [środowisko eksportera](../../docs/BENCHMARKS.md#cortex-compact),
ustaw `BASAL_UPSTREAM` na checkout wskazanej rewizji i zbuduj binarium CUDA.
W zmiennej `model` podaj katalog jednej z powyższych rewizji. Każde
uruchomienie wymaga nowego katalogu wynikowego.

```sh
d=.cache/measurement-artifacts/compact-replay-$(date +%Y%m%d-%H%M%S)
mkdir -p "$d"
{ head -n 1 tools/reference/requests_fanout.jsonl
  sed -n '1p;7p' tools/bench/long_states.jsonl
} > "$d/cases.jsonl"
BASAL_TOKEN_BUDGET=4096 PYTORCH_ALLOC_CONF=expandable_segments:True \
python -B tools/reference/export_reference_v3.py --model "$model" \
  --mode fast-nocompile --device cuda --dtype bfloat16 --orders 1 \
  --n 44 --exact-cases --cases "$d/cases.jsonl" --out "$d/python"
target/release/basal export --model "$model" --inputs "$d/python" \
  --dtype bf16 --batching single --gemm-table none --upstream --orders 1 \
  --strict-calibration --out "$d/rust"
target/release/basal compare --a "$d/python" --b "$d/rust" --out "$d/compare.json"
```

[Archiwum](hf://buckets/itsoltech/basal-rs/measurements/upstream-306-2026-12-14/0ff4e7abf958f9f2c3ef92e4a0a3fcb527cdeaad222de582c3678281556f84c4/measurement-data.tar.gz)
ma SHA-256 `0ff4e7abf958f9f2c3ef92e4a0a3fcb527cdeaad222de582c3678281556f84c4`.
Pobranie z uwierzytelnieniem i anonimowe potwierdziło w obu kopiach skrót
archiwum i 12/12 sum z `SHA256SUMS`.

W `reports/upstream-306-2026-12-14/` są pliki `max`, `expert`, `ultra`,
`ultra-regression` i `nano-regression`. JSON zawiera podsumowanie i sumy
oryginalnych eksportów. JSONL zawiera kolejne odczyty bez treści promptów.
Pole `a` oznacza upstream lub poprzednie wydanie Rust w próbach regresji,
`b` oznacza porównywany Rust. Aby odtworzyć tabelę, zestaw odpowiadające
sobie elementy `a.p_cal` i `b.p_cal` oraz osobno `a.logits` i `b.logits`
w każdym wierszu. Porównaj indeks pierwszego
maksimum `p_cal` i policz statystyki ze wszystkich różnic bezwzględnych.
`http.json` zawiera wybrane pola odpowiedzi serwera, a `binaries.json`
sumy binariów i eksportera.
