# Basal 3.0.5. Decyzje, narzędzia i przepustowość

**60/60 zgodnych decyzji w `selfcheck` i 24/24 zgodnych wyników pytań
w porównaniu API FP32.** Przy czterech klientach dla krótkich żądań
Basal 2.0 Mini osiągnął w Rust 39,63 żądania/s w BF16 i 42,70 w FP16.
Upstream w BF16 osiągnął 24,48. Próbki nie wystarczają do potwierdzenia
gwarancji kalibracji, wydajności innych modeli ani zgodności dla każdej paczki.

## Warunki

- 12 grudnia 2026. Rust `9de34077`, punkt odniesienia sprzed zmian `bddcc468`,
  kompilacje release z CUDA 12.9 dla SM89. Upstream
  [Basal 3.0.5](https://github.com/rkinas/basal/tree/88d443447eb8bdf759ba9cd68100082a95e9db10),
  Python 3.12, PyTorch 2.11.0+cu128 i Transformers 5.17.0.
- RTX 4060 8 GiB. Model `basal-2.0-mini`, rewizja
  `cb81b32ce89b0b87e62fcdad28f0435e25c953f3`, jedna kolejność opcji.
  Referencja FP32 używała `eager`, a pomiar wydajności upstreamu
  `fast-nocompile`. Natywne FP16 korzystało z tabeli GEMM z repozytorium
  dla tego modelu i karty, BF16 i FP32 z `--gemm-table none`.
  CPU serwera miał ustawione cztery wątki Rayon, OMP i MKL oraz jeden OpenBLAS.
- Pomiar HTTP przez loopback, `POST /v1/basal`, trwałe połączenie na klienta.
  Po odpowiedzi klient od razu wysyłał kolejne żądanie. Dwie rundy rozgrzewki
  i osiem mierzonych na klienta, przesunięcie listy o indeks klienta.
  Liczymy każde żądanie od wysłania do odczytu całej odpowiedzi.
  Przepustowość to liczba ukończonych odpowiedzi HTTP 200 podzielona
  przez czas między początkiem pierwszej i końcem ostatniej.
  W Rust ustawiono FIFO. Oba serwery działały bez toru długich żądań,
  cache prefiksów i cache stanu. Cache odpowiedzi miał osobny pomiar.
- Miarą wykorzystania CPU jest czas procesora grupy procesów serwera
  w przeliczeniu na odpowiedź. RSS i pamięć GPU są maksimami z próbek.
  NVML wskazał pojedynczy nowy proces GPU. Czas startu i ładowania wag
  nie wchodzi do pomiaru HTTP.

## Poprawność

1. `basal selfcheck --make-reference` na upstreamie bez kalibracji
   wygenerował 20 żądań po polsku i angielsku. Natywny serwer Rust
   z `--no-calibration --dtype f32 --systemone-dialect upstream` odpowiedział
   na wszystkie. W każdym z typów `choice`, `noul` i `score` zgadzało się
   20/20 pierwszych wskazań. Brak obciętych wejść. Maksymalna różnica
   prawdopodobieństwa po zaokrągleniu narzędzia do czterech miejsc wyniosła
   0,0000. To nie jest porównanie bitowe.
2. Przy włączonej kalibracji 11 żądań obejmowało wszystkie siedem typów,
   klucze liczbowe, grupy rankingu, przechodnie zależności, `trace`,
   `coverage`, `max_error` i reguły decyzji. Zgadzało się 19 wyników,
   jedno pominięcie i cztery błędy pytań. Porównano też kolejność
   rankingu, zbiory odpowiedzi i liczniki `usage` poza czasem.
   Maksymalna różnica w 38 prawdopodobieństwach wyniosła 3,49 × 10⁻⁶
   przez HTTP oraz 4,67 × 10⁻⁶ w osobnym `basal export`.
   Dla pola `score` rankingu odpowiednio 5,52 × 10⁻⁶ i 2,17 × 10⁻⁶.
3. Dla `--reread 0.995` cztery żądania dały osiem zgodnych odpowiedzi,
   jedno pominięcie i jeden błąd pytania. Liczniki dodatkowych odczytów
   zgadzały się z upstreamem. Maksymalna różnica w 17 prawdopodobieństwach
   wyniosła 3,82 × 10⁻⁶. Ten pomiar nie obejmował `--reread-image`.
4. Oba serwery zwróciły identyczne 422 `INVALID_REQUEST` dla
   `classify`, `verify`, `compress`, `extract` oraz `facts` o wartości
   `null`, `"auto"`, `"off"` i `false`.
5. Audyt klientów Python, TypeScript, C# 0.8.0 i Rust 0.9.0 na natywnym
   serwerze FP16 objął 34 obserwacje odpowiedzi, siedem odczytów metadanych
   i 14 przypadków błędów. Audyt nie odnotował rozbieżności.
   [Korpus i procedura](../../tools/sdk/live-basal2-omni/README.md).
6. `check-prompts` dla 13 modeli porównał 391 kolejności opcji
   w 25 zestawach bez różnic. W porównaniu ze stanem `bddcc468`
   wszystkie osiem plików `bench.jsonl` i `systemone.jsonl` z czterech
   eksportów było identycznych bajt po bajcie. Łącznie 106 odczytów
   w Basal 2.0 Mini FP16 oraz Omni 2.0 Nano FP32 i FP16, w tym obraz i audio.
   Dla Nano zastosowano `--gemma-host-layers 1`. Zestawy i rewizje
   checkpointów pochodzą z [pomiaru 13 modeli](../upstream-305-2026-12-12/README.md).

## HTTP i koszt obsługi

Zestaw zawierał cztery żądania z korpusu SDK i cztery krótkie wiadomości
z pytaniami `choice` oraz `noul`. To 64 lub 256 zmierzonych odpowiedzi
na wariant. Liczymy całą odpowiedź na ranking jako jedno żądanie klienta,
łącznie z czasem podżądań modelu.

| Silnik | Klienci | Żądania/s | p50 ms | p95 ms | CPU ms/odp. | RSS MiB | VRAM MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Upstream BF16 | 1 | 21,30 | 40,04 | 86,43 | 46,09 | 2885 | 7040 |
| Rust BF16 | 1 | 33,88 | 24,51 | 54,28 | 28,91 | 769 | 3228 |
| Rust FP16 | 1 | 36,02 | 22,78 | 53,77 | 27,50 | 780 | 3228 |
| Upstream BF16 | 4 | 24,48 | 150,00 | 310,91 | 52,07 | 2882 | 7110 |
| Rust BF16 | 4 | 39,63 | 88,67 | 191,97 | 25,27 | 769 | 3260 |
| Rust FP16 | 4 | 42,70 | 84,77 | 187,52 | 23,48 | 781 | 3260 |

W 960 mierzonych odpowiedziach trzech wariantów zgadzały się wybrane
odpowiedzi i kolejność rankingu z FP32. Nie oznacza to identycznych rozkładów.
W pojedynczym odczycie ośmiu żądań przed rozgrzewką największe różnice
prawdopodobieństw względem FP32 wyniosły 0,00668 dla upstream BF16,
0,02509 dla Rust BF16 i 0,00300 dla Rust FP16. FP16 i BF16 korzystały
z różnych ścieżek GEMM. Nie da się z tej próby oddzielić ich wpływu od precyzji.

W dodatkowym przebiegu pełnych 11 żądań FP16 zachowało wszystkie
wskazania FP32. W BF16 oba serwery dały zgodne decyzje, ale zmieniła
się trzecia pozycja w rankingu `groups`. FP32 i Rust FP16 wskazały
kolejno klucze `0, 1, 3`, a oba warianty BF16 wskazały `0, 1, 2`.
Zwycięzca pozostał ten sam. Pliki `api/reference-bf16`, `api/rust-bf16`
i `api/rust-f16` zawierają te odczyty.

Przy włączonym `--response-cache-mb 16` i trafieniu przy każdym żądaniu
800 rund dało 9164 odpowiedzi/s dla jednego klienta i 10 430 dla czterech.
Potwierdzono nagłówek `X-Basal-Cache: hit` dla 32 000 mierzonych odpowiedzi.
Ten wynik dotyczy wyłącznie odczytu gotowych odpowiedzi.

### Porównanie z wcześniejszą wersją Rust

Wspólny podzbiór czterech krótkich wiadomości był obsługiwany również
przez `bddcc468`. W pierwszej serii po osiem rund FP16 dało 47,23 i 47,24
żądania/s z jednym klientem oraz 57,15 i 59,25 z czterema
(kolejno przed i po zmianach). BF16 dało 42,86 i 44,48 oraz 60,24 i 58,02.
Ostatnia para to spadek o 3,7%.

Powtórzyliśmy BF16 w kolejności A–B–B–A, z osobnym startem serwera
przed każdym pomiarem. A oznacza `bddcc468`, B oznacza `9de34077`.
Każdy klient wykonał dwie rundy rozgrzewki i 40 rund mierzonych.
Połączona przepustowość dzieli liczbę odpowiedzi przez sumę czasów serii.
Percentyle dotyczą połączonych próbek.

| Wersja | Klienci | Odpowiedzi | Żądania/s w seriach | Łącznie/s | p50 ms | p95 ms |
|---|---:|---:|---|---:|---:|---:|
| A | 1 | 320 | 44,22 i 44,25 | 44,24 | 23,92 | 24,77 |
| B | 1 | 320 | 44,40 i 44,21 | 44,30 | 23,86 | 24,78 |
| A | 4 | 1280 | 57,72 i 55,74 | 56,71 | 71,48 | 83,17 |
| B | 4 | 1280 | 58,11 i 57,84 | 57,98 | 71,27 | 72,90 |

Spadek z krótkiej serii nie powtórzył się. W 3200 odpowiedziach zachowano
wskazania FP32. Między uruchomieniami zmieniały się niektóre
prawdopodobieństwa. W BF16 wybór GEMM jest adaptacyjny. Dwie serie
na wariant nie wystarczają do przypisania różnic wydajności zmianie kodu.

### Wbudowany profil mieszany v3

Profil v3 zachowuje 900 żądań. W 22 z nich `act` zastępuje przypadki
z wycofanym polem `facts`. Opis i sposób odtworzenia zawiera
[dokumentacja benchmarku](../../docs/BENCHMARKS.md#osadzony-profil-v3).

- **2.0 Mini, pomiar nie wystartował.** Planowanie `features/14` wykryło
  brak głowicy `evidence_head.pt` wymaganej przez profil. Komenda
  przerwała pracę przed zmierzeniem ruchu.
- **1.5 Mini, 846/846 odpowiedzi HTTP 200.** Użyto skrótu `--model mini`,
  rewizji `1978d0705ce09cd2d7d8d3e87b304468121e7255`, tej samej tabeli
  FP16 i jednej kolejności. Uruchomiono `benchmark --scenario mixed
  --concurrency 4 --warmup 1 --long-tokens 0` z domyślną polityką HRRN.
  Przed pomiarem odpadły 54 żądania przekraczające kontekst, w tym 36
  z klasy `doc-4k-8k` i 18 z `doc-16k`. Wykonano wszystkie 90 z klasy
  `features`. Uzyskano 9,85 żądania/s i 22,20 pytania/s. Mediana wyniosła
  353,33 ms, p95 992,59 ms i p99 1172,85 ms. Pełne odpowiedzi na powtórzone
  wejścia nie zmieniły się według licznika benchmarku. W czasie pracy
  globalna zajętość swap wzrosła o 14,29 MiB.

Wyniki są w `mixed/`. Ten profil używa TypeSafe przez `/v1/systemone`,
innego modelu i dłuższych dokumentów niż pomiar ośmiu krótkich żądań.

## Cortex Edge, koszt i różnice obliczeń

RTX 6000 Ada, Cortex 1.0 Edge, BF16, `--orders 1 --batching tree --gemm-table none`.
Referencja FP32 to `edge-stream` z
[poprzedniego pomiaru](../upstream-305-2026-12-12/README.md).
Wykorzystuje `VarLoopForward` i dekwantyzację U1 do FP32. Porównanie
obejmuje cztery odczyty bench i dwa w jednym żądaniu System One.
Maksima bezwzględne obejmują obie części. Czas to mediana 16 powtórzeń
tego samego żądania z dwoma pytaniami i 195 tokenami w `bench-requests`,
bez HTTP. Wartości w kolumnie Δp dotyczą rozkładu przed kalibracją.

| Wariant | Odczyty zgodne z FP32 | Maks. Δ logitu | Maks. Δp | Mediana ms |
|---|---:|---:|---:|---:|
| Rozpakowanie U1 przed GEMM | 6/6 | 0,158 | 0,00409 | 119,68 |
| U1 fused | 6/6 | 0,129 | 0,00531 | 74,82 |
| FP8 row | 6/6 | 0,740 | 0,01306 | 120,80 |
| FP8 row i U1 fused | 6/6 | 1,164 | 0,01843 | 77,86 |
| FP8 row, współdzielone wejścia | 6/6 | 0,740 | 0,01306 | 120,36 |
| FP8 row i U1 fused, współdzielone wejścia | 6/6 | 1,164 | 0,01843 | 76,85 |

Pierwsze cztery wiersze pochodzą z wcześniejszej kompilacji kerneli
`2d499549` i `ad28900b`. Ostatnie dwa z `9de34077` po współdzieleniu
przygotowanych aktywacji gate/up i Q/K/V. Dla każdej pary z FP8 plik
`bench.jsonl` był bitowo identyczny. W `systemone.jsonl` zgadzały się
wszystkie wartości, w tym zapis każdej liczby. Zamieniła się kolejność
pól `usage` i `answers` w JSON, więc pliki różnią się bajtowo.
Pierwsze dwa warianty mierzono przy zatrzymanej drugiej usłudze GPU,
pozostałe przy działającej. Porównuj czasy w obrębie tych grup.
Nie ma tu podstaw do domyślnego włączenia FP8. Wzrost błędu względem
referencji i mała próba mają znaczenie przy stosowaniu progów decyzji.

## Cache, logi i narzędzia

- Dla tego samego stanu i dwóch pytań wykonano po siedem odczytów przed
  restartem i po nim, z budżetem 64 MiB i prywatnym katalogiem na dysku.
  W obu wariantach wszystkie trafienia, także pierwsze po restarcie,
  odtworzyły te same wartości odpowiedzi. Przy 16 bitach zgadzał się też
  odczyt początkowy. Przy 8 bitach największa zmiana prawdopodobieństwa
  między pierwszym odczytem i trafieniem wyniosła 0,000643.
- Klasyfikacja wiadomości o dwukrotnej płatności wybrała dział płatności
  i zwróciła `logprobs`. Przy `--review-sample 1` cztery żądania z korpusu
  SDK dały siedem rekordów z uwzględnieniem podżądań rankingu.
  `basal feedback` połączył podaną etykietę z jednym żądaniem i zapisał
  je w formacie wejściowym kalibracji. Surowe logi i pliki KV pozostały prywatne.
- Na wersji integracyjnej `ffe3de46` wszystkie 20 poleceń wywołało
  `--help` z pakietu 3.0.5. `navigate build` z pypdf 6.21.2 przetworzył
  dwie strony syntetycznego PDF na dwie strony drzewa i dwa fragmenty.
  `finetune` z PEFT 0.22.0 wykonał jeden krok LoRA na GPU w BF16
  (`--batch 1 --rank 2 --alpha 4 --max-steps 1 --grad-checkpointing --seed 0 --eval-max 2`).
  Z 12 syntetycznych wierszy pięć trafiło do treningu, siedem odłożono.
  Powstał adapter i scalony model bez kalibracji. Wynik 2/2 przed i po
  na dwóch ocenionych przykładach nie pozwala wnioskować o jakości treningu.
- Kompilacja, Clippy i Rustdoc przeszły dla Linux, Intel i CUDA.
  Nie mierzono Metal ani Intel, routingu wielomodelowego, zewnętrznego
  czatu, obciążenia MCP i całego zestawu wariantów GPU.
  [Zakres wykonania natywnego i przez Python](../../docs/UPSTREAM_3.0.md).

## Dane i odtworzenie

- URI `hf://buckets/itsoltech/basal-rs/measurements/contract-305-2026-12-12/ae9a8acbe7bb67757e4a66a76b724d949b5273ffc7abade1bb20368fc6009dd8/measurement-data.tar.gz`
- SHA-256 `ae9a8acbe7bb67757e4a66a76b724d949b5273ffc7abade1bb20368fc6009dd8`

Po wysłaniu zweryfikowano pobranie z autoryzacją i anonimowo,
w obu przypadkach także sumy wszystkich plików.

```sh
hash=ae9a8acbe7bb67757e4a66a76b724d949b5273ffc7abade1bb20368fc6009dd8
base=hf://buckets/itsoltech/basal-rs/measurements/contract-305-2026-12-12
mkdir -p contract-305
cd contract-305
hf buckets cp "$base/$hash/measurement-data.tar.gz" measurement-data.tar.gz
echo "$hash  measurement-data.tar.gz" | sha256sum -c -
tar -xzf measurement-data.tar.gz
sha256sum -c SHA256SUMS
d=reports/contract-305-2026-12-12
basal compare --a "$d/api/reference-f32" --b "$d/api/rust-f32" --out api.json
basal compare --a "$d/edge/reference" --b "$d/edge/fused-2" --out edge.json
```


Archiwum zawiera katalog `reports/contract-305-2026-12-12/`.
`versions.json` zawiera identyfikatory wersji i SHA-256 binariów. W `api/`
są referencje i odpowiedzi, w `compare/` wyniki porównań, w `sdk/` korpus
i audyt, w `features/` odczyty cache, ponowne odczyty, czat i podsumowanie
feedbacku. W `tools/` są dane przykładowego treningu i wynik nawigacji.
`prompts/` przechowuje wyniki `check-prompts`, a `before/` i `after/`
eksporty sprzed zmian i po nich. W `edge/` są referencja FP32, eksporty
i czasy. Pliki `perf/*/http-{1,4}.json` zawierają próbki i podsumowania.
Każdy wiersz `requests` podaje kolejno indeks klienta, nazwę sprawy,
czas rozpoczęcia względem startu i czas wykonania w ns oraz indeks wariantu
w `answers`. Żądania są w sąsiednim `systemone.jsonl`.
