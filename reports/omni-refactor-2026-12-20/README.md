# Omni v5 po uproszczeniu kodu

20 grudnia 2026 r. **W 4752 porównywalnych parach odpowiedzi Nano i Mini zachowały klasę i identyczne bity obu sprawdzonych liczb.** Dla danego modelu i karty obie wersje miały ten sam identyfikator planu wykonania i tę samą kalibrację. Nie stwierdziliśmy powtarzalnego spowolnienia całej próby po odwróceniu kolejności wersji. Niewielkie regresje dla konkretnych długości pozostają możliwe.

## Wynik i ograniczenia

- **Zgodność** obejmuje 4148 par sekwencyjnych, w tym 56 par rozgrzewkowych, oraz 604 pary przy czterech klientach. Wszystkie żądania zakończyły się HTTP 200. Wykluczyliśmy z porównania dziewięć grup po cztery odpowiedzi, bo rozmiar partii różnił się od czterech. Na każdą konfigurację przypadają 333 indeksy i 331 różnych treści żądań. Indeksy 259 i 261 dają identyczny JSON, podobnie 330 i 332. Powtórzenia nie zwiększają liczby niezależnych przykładów.
- **Mini na RTX 4060** miał największy wzrost mediany czasu dla jednego klienta, z 50,88 do 51,41 ms (+1,04%). W pierwszej serii zmiana wyniosła +2,23%, w drugiej −0,25% dla tych samych 507 żądań do 4097 tokenów. Mediana zmian dla 1014 par wyniosła +0,12%. Przy czterech klientach mediana czasu Mini wzrósł o 0,75% na RTX 4060 i 0,40% na RTX 6000 Ada.
- **Przy 256 tokenach** mediana wzrosła w trzech konfiguracjach. Największą różnicę odnotowaliśmy dla Mini na RTX 6000 Ada (+0,21 ms). Przy 131 072 tokenach wzrost wystąpił w jednym przypadku, dla Nano na RTX 6000 Ada (+0,49%). Pojedyncze próby długich dokumentów potwierdzają obsługę pełnego kontekstu i zgodność odpowiedzi. Nie wystarczają do oceny tak małych różnic czasu.
- **Najwyższa próbka pamięci GPU** dla Nano na RTX 6000 Ada po zmianie była o 288 MiB wyższa. Wartość 9224 MiB wystąpiła raz i odpowiada maksimum sprzed refaktoryzacji w [poprzednim pomiarze v5](../omni-five-2026-12-20/README.md#długi-kontekst-i-pamięć). Próbkowanie co 100 ms może pominąć krótkie skoki. Pozostałe trzy maksima są identyczne.

Zachowujemy uproszczenie i numer profilu v5. Dwa uruchomienia każdej wersji pozwalają ocenić wpływ kolejności na czasy krótkich żądań w ograniczonym zakresie. Nie ustaliliśmy statystycznej równoważności czasu ani szczytowej pamięci. Wyniki dotyczą tekstowych żądań Nano i Mini na tych dwóch kartach.

## Czas odpowiedzi

Wartości przed → po podajemy w milisekundach, z wyjątkiem tabeli dla długich dokumentów. Wiersze pierwszej tabeli obejmują obie kolejności uruchomień, bez rozgrzewki i dziewięciu długich dokumentów. Kolumna Δ pokazuje zmianę mediany HTTP. Dwie kolejne kolumny podają mediany zmian procentowych wyliczonych osobno dla każdej pary żądań. W ostatniej kolumnie podajemy maksymalną obserwowaną zajętość pamięci z pełnego przebiegu, próbkowaną co 100 ms.

| GPU i model | C1, mediana HTTP | Δ | Pary, pierwsza seria | Pary, po odwróceniu | MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4060 Nano | 24,73 → 24,61 | -0,49% | -0,49% | +0,13% | 5158 → 5158 |
| 4060 Mini | 50,88 → 51,41 | +1,04% | +0,52% | -0,10% | 7206 → 7206 |
| 6000 Ada Nano | 12,59 → 12,50 | -0,68% | -1,48% | -1,33% | 8936 → 9224 |
| 6000 Ada Mini | 22,15 → 21,84 | -1,37% | +0,85% | -0,33% | 13736 → 13736 |

### Wybrane długości, C1

| Tokeny | Par na konfigurację | 4060 Nano | 4060 Mini | 6000 Ada Nano | 6000 Ada Mini |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64 | 30 | 21,97 → 22,02 | 36,74 → 36,86 | 12,09 → 11,80 | 20,20 → 20,32 |
| 68 | 60 | 24,30 → 24,34 | 50,25 → 50,30 | 12,43 → 12,36 | 21,63 → 21,77 |
| 128 | 60 | 24,20 → 24,28 | 50,33 → 50,24 | 12,37 → 12,25 | 21,61 → 21,72 |
| 192 | 60 | 28,61 → 28,71 | 63,54 → 63,58 | 15,03 → 14,96 | 24,32 → 24,12 |
| 255 | 66 | 31,92 → 32,02 | 79,37 → 79,28 | 15,48 → 15,30 | 27,38 → 27,61 |
| 256 | 66 | 31,70 → 31,80 | 78,67 → 78,82 | 15,27 → 15,19 | 27,03 → 27,24 |
| 257 | 66 | 37,59 → 37,66 | 83,68 → 83,52 | 16,77 → 16,54 | 31,02 → 31,29 |
| 512 | 6 | 50,41 → 50,31 | 122,53 → 123,69 | 22,57 → 21,40 | 40,46 → 40,62 |
| 513 | 6 | 55,98 → 55,52 | 132,30 → 134,34 | 23,79 → 22,59 | 46,54 → 46,44 |
| 1024 | 6 | 90,49 → 90,36 | 239,10 → 238,91 | 36,07 → 35,68 | 72,78 → 73,23 |
| 4096 | 6 | 393,97 → 391,43 | 1013,93 → 1013,97 | 133,08 → 133,72 | 298,10 → 299,97 |
| 4097 | 6 | 344,59 → 344,46 | 969,27 → 968,53 | 210,80 → 209,40 | 405,39 → 408,98 |

### Długie dokumenty, C1

Czasy w sekundach. Dla każdej komórki wykonaliśmy jedno żądanie na wersję.

| Tokeny | 4060 Nano | 4060 Mini | 6000 Ada Nano | 6000 Ada Mini |
| --- | ---: | ---: | ---: | ---: |
| 8192 | 0,70 → 0,71 | 1,95 → 1,95 | 0,36 → 0,36 | 0,75 → 0,75 |
| 16384 | 1,56 → 1,56 | 4,18 → 4,19 | 0,76 → 0,73 | 1,52 → 1,52 |
| 32767 | 3,73 → 3,76 | 9,39 → 9,40 | 2,02 → 2,00 | 3,55 → 3,54 |
| 32768 | 3,75 → 3,74 | 9,40 → 9,38 | 1,77 → 1,76 | 3,39 → 3,39 |
| 32769 | 3,75 → 3,71 | 9,37 → 9,38 | 2,01 → 1,98 | 3,47 → 3,52 |
| 41913 | 5,42 → 5,36 | 12,80 → 12,89 | 2,59 → 2,57 | 4,76 → 4,80 |
| 51399 | 7,47 → 7,35 | 17,12 → 17,28 | 3,48 → 3,41 | 6,21 → 6,32 |
| 65536 | 10,78 → 10,73 | 23,88 → 24,07 | 4,81 → 4,89 | 8,56 → 8,57 |
| 131072 | 35,31 → 35,24 | 69,87 → 69,84 | 14,38 → 14,45 | 23,73 → 23,70 |

### Porównywalne partie, C4

| GPU i model | Pary odpowiedzi | Pominięte grupy | Mediana HTTP | Δ |
| --- | ---: | ---: | ---: | ---: |
| 4060 Nano | 152 | 2 | 81,99 → 81,74 | -0,31% |
| 4060 Mini | 152 | 2 | 182,30 → 183,67 | +0,75% |
| 6000 Ada Nano | 148 | 3 | 38,03 → 37,90 | -0,35% |
| 6000 Ada Mini | 152 | 2 | 69,21 → 69,49 | +0,40% |

## Co porównaliśmy

Uproszczenie łączy dwa wejścia do pakowania tensorów i współdzieli warunek kształtu dla pakowania K i scalania głów. Uwaga dwukierunkowa i przyczynowa rozdzielają się w jednym miejscu. Obie ścieżki iloczynu P·V pobierają zakres V we wspólnym kodzie. CLI i `doctor` stosują jeden predykat dla granicy 10 GiB przy automatycznym wyborze tabel na hoście.

| Wersja | Rewizja | SHA-256 po `strip` |
|---|---|---|
| Przed | [4526322e](https://github.com/itsoltech/basal-rs/tree/4526322e78c1c59f6dbb76da4978dcd1cf25ac48) | `2992c284687adee99a05e3ac408026427df2c482457413707b634b86c6a18971` |
| Po | [7d585f81](https://github.com/itsoltech/basal-rs/tree/7d585f8151ac94ca2aa9b9436203d9c548081bc5) | `dcfcaa63124dc8b9ecaf08dd6551b50209f0a15ff74479bd5686958ba46d6ce5` |

Wykorzystaliśmy ponownie binarkę z [pomiaru v5](../omni-five-2026-12-20/README.md). Do `9914c503` zmieniła się tylko dokumentacja. W obu binarkach znaleźliśmy ten sam blok `kernels_89.ptx` o SHA-256 `289ca1e183d0795ad410aa3ea1d05df3f0e10834aa63329d4c8fea93bf880655`. Weryfikacja polegała na wyszukaniu pełnego ciągu bajtów pliku PTX z kompilacji w każdym pliku wykonywalnym.

Linux x86_64, CUDA 12.9.1, SM89. GeForce RTX 4060 8 GB ze sterownikiem 615.78.08 oraz RTX 6000 Ada 48 GB ze sterownikiem 580.159.03. Użyliśmy [Nano](https://huggingface.co/Remek/basal-omni-2.0-nano/tree/bac6fe4106361459088a42e6038106f6993b9802) i [Mini](https://huggingface.co/Remek/basal-omni-2.0-mini/tree/b536a8ad60f8dde12560378b4f36042197387012). Automatyczny profil Omni v5 używał tabel na hoście, W8A16 dla Mini na RTX 4060 oraz BF16 w pozostałych konfiguracjach.

### Przebieg

Na każdej karcie działał jeden serwer pomiarowy naraz. Każda seria zaczynała się uruchomieniem nowego procesu i siedmioma żądaniami rozgrzewki. Mierzyliśmy czas od rozpoczęcia wysyłania przez nawiązane połączenie HTTP do odczytu całej odpowiedzi przed dekodowaniem JSON. Użyliśmy natywnego API, `orders=1`, ścisłej kalibracji, bez `recheck` i bez skracania kontekstu.

- Na RTX 4060 najpierw porównaliśmy Nano w kolejności przed → po, następnie Mini w kolejności po → przed. Na RTX 6000 Ada odwróciliśmy obie kolejności.
- Druga seria na każdej karcie odwracała kolejność wersji względem pierwszej. Pominęliśmy w niej dziewięć długich dokumentów. W obu seriach po żądaniach sekwencyjnych (C1) wysyłaliśmy grupy czterech równoczesnych żądań (C4).
- [330 wejść z v5](../omni-five-2026-12-20/README.md#wejścia-i-jakość) obejmuje MASSIVE PL, raporty syntetyczne, dokumentację, polecenia biznesowe oraz dwa działy ustaw. Dodaliśmy trzy warianty raportów o długości 192 tokenów. Numery 256–258 mają 68 tokenów po renderowaniu, zgodnie z mapowaniem. [Źródło i licencja MASSIVE PL](../../examples/optimize-massive-pl/NOTICE.md).
- C1 porównujemy parami dla tego samego wejścia, modelu, karty i miejsca w serii. Przy C4 porównujemy grupę tylko wtedy, gdy wszystkie cztery żądania po obu stronach trafiły do jednej partii. Pięć grup dla każdej długości po dopełnieniu (64, 128, 192, 256) w każdej serii służy kontroli wyników. Liczba prób jest zbyt mała do oceny ogona rozkładu czasu.

Sprawdzamy klasę oraz bity prawdopodobieństwa wskazanej klasy i `confidence` po wczytaniu liczb z JSON jako binary64. Zgodność dotyczy tych pól odpowiedzi. Nie porównywaliśmy tensorów pośrednich, trafności względem etykiet ani zgodności z FP32. Porównanie v5 z FP32 i znane rozbieżności opisuje [wcześniejszy raport](../omni-five-2026-12-20/README.md#jakość-pojedynczych-decyzji).

## Dane i odtworzenie

- URI `hf://buckets/itsoltech/basal-rs/measurements/omni-refactor-2026-12-20/639232c2b3bfb6229067e8f85aa206063dccd7b52c60f48f640152910e34a9e2/measurement-data.tar.gz`
- SHA-256 `639232c2b3bfb6229067e8f85aa206063dccd7b52c60f48f640152910e34a9e2`

W katalogu `reports/omni-refactor-2026-12-20/` archiwum znajdują się skrypty tworzące wejścia, indeksy, `mapping.json` dla pierwszych 330 wejść, klienci, `audit.py` i `summary.json`. Skrypt `shapes.py` dodaje przypadki 330–332. Katalogi `4060/` i `ada/` zawierają po osiem serii. Każda zawiera `identity.json`, `trace.jsonl`, `shapes.jsonl` i `samples.gpu`. Kolumny próbek co 100 ms to zajętość pamięci w MiB, wykorzystanie GPU w procentach, zegary SM i pamięci w MHz, temperatura w °C oraz limit mocy w W.

W podsumowaniu pola `http` i `compute` zawierają medianę przed i po zmianie w ms oraz zmianę procentową mediany. Pole `paired_pct` zawiera medianę zmian procentowych dla par HTTP. Pola `initial` i `reverse` oddzielają pierwszą i drugą serię. Pole `long` obejmuje dziewięć dokumentów obecnych wyłącznie w pierwszej serii. Skrypt przerywa pracę przy rozbieżności odpowiedzi w porównywanej parze.

Pobraliśmy archiwum z kontem i anonimowo. W obu przypadkach potwierdziliśmy SHA-256 archiwum, wszystkie 74 wpisy manifestu i identyczność odtworzonego podsumowania. Generatory z anonimowej kopii odtworzyły trzy pliki wejściowe o podanych niżej sumach SHA-256.

W katalogu repozytorium z historią Git zawierającą `6dd4b90f` użyj Pythona 3.11+, `tokenizers==0.23.3` i narzędzia `hf`. Ustaw `NANO` na katalog modelu Nano. Do sprawdzenia samych wyników wystarczy wykonać polecenia do `cmp` włącznie.

```bash
set -eu
key=omni-refactor-2026-12-20
sha=639232c2b3bfb6229067e8f85aa206063dccd7b52c60f48f640152910e34a9e2
dir=$(mktemp -d)
uri="hf://buckets/itsoltech/basal-rs/measurements/$key/$sha/measurement-data.tar.gz"
hf buckets cp "$uri" "$dir/data.tar.gz"
(
  cd "$dir"
  echo "$sha  data.tar.gz" | sha256sum -c -
  tar -xzf data.tar.gz
  sha256sum -c SHA256SUMS
)
data="$dir/reports/$key"
python3 -I "$data/audit.py" "$data" > "$dir/check.json"
cmp "$data/summary.json" "$dir/check.json"
python3 "$data/generate.py" "$NANO/tokenizer.json" "$dir/cases.jsonl"
python3 "$data/business.py" > "$dir/biz.jsonl"
python3 "$data/official.py" > "$dir/official.jsonl"
(
  cd "$dir"
  sha256sum -c - <<'SUMS'
27e07b3fbd512ba9c2ad48fdb04564423991ab66fb58aea9b5b26c7d2e1aa09a  cases.jsonl
ffa9d67cad2cb2cab501dc438f0544bb7666926b40b12aa816e18fab67b08329  biz.jsonl
a966de5eaf07fa816fca7cce4c97e48c36dc6c7a8ed5f7a2fc7cdb33324f3ab8  official.jsonl
SUMS
)
```

Dla obu rewizji z tabeli wykonaj poniższe polecenia w odpowiednim drzewie źródeł. Na każdej karcie użyj tych samych dwóch binarek. Ustaw `MODEL` na katalog Nano albo Mini, `LOOPBACK` na adres pętli zwrotnej i `PORT` na wolny port. Udostępnij jedną kartę o indeksie NVML 0.

```bash
export BASAL_GIT_SHA="$(git rev-parse HEAD)"
export CUDA_COMPUTE_CAP=89 CUDA_COMPUTE_CAPS=89 CARGO_BUILD_JOBS=1 CUDAFORGE_THREADS=1
cargo build --locked --release --features basal-cli/cuda -p basal-cli
strip -o "$dir/basal" target/release/basal
"$dir/basal" serve --model "$MODEL" --addr "$LOOPBACK:$PORT" --orders 1 --strict-calibration
```

W drugiej powłoce ustaw te same wartości `dir`, `data`, `LOOPBACK` i `PORT`. Nazwa `label` łączy model (`nano` lub `mini`) i wariant łącznikiem. Dla pierwszej serii wybierz `base` przed zmianą i `trial` po zmianie. W serii z odwróconą kolejnością użyj odpowiednio `again` i `replay`. Uruchom klientów z nowym katalogiem wyników dla każdej karty.

```bash
export LOOPBACK PORT
cd "$dir"
python3 "$data/client4.py" "${label:?}" "$label.jsonl"
python3 "$data/shapes.py" "$label" "$label.shapes"
```
