# Dobór konfiguracji serwera na własnych żądaniach

`basal optimize` uruchamia lokalny serwer HTTP kolejno z kilkoma ustawieniami
jednego modelu. Mierzy p99, przepustowość, pamięć i, gdy jest dostępny licznik,
energię GPU. Sprawdza zgodność odpowiedzi z przebiegiem bazowym. Najlepszą alternatywę
porównuje z bazą w dwóch parach przy odwróconej kolejności. Tylko powtarzalna
poprawa daje YAML do uruchomienia przez `basal serve --config`. Gdy baza
wygrywa lub pomiar nie rozstrzyga wyboru, pozostaje raport bez nowego YAML.

```sh
basal optimize --model cortex-1.0-max-compact --workload requests.jsonl --target-p99 100
```

Wartości `100` i `100ms` oznaczają ten sam limit w milisekundach. Wymagana
jest dodatnia, skończona liczba. Polecenie wypisuje raport JSON na stdout,
a postęp na stderr. Nie zmienia działającego serwera ani domyślnego pliku
konfiguracji. Pierwsze uruchomienie może pobrać wagi z Hugging Face i dobrać
tabelę GEMM jak przy starcie serwera. Model z przykładu wymaga CUDA z BF16.

## Pierwszy pomiar na otwartych danych

[Zestaw MASSIVE PL](../examples/optimize-massive-pl/README.md) zawiera
2526 różnych polskich poleceń z MASSIVE 1.1 (Amazon, na podstawie SLURP,
[CC BY 4.0](../examples/optimize-massive-pl/LICENSE)). Pytanie jest stałe.
Model rozpoznaje, czy polecenie dotyczy kalendarza. Każda konfiguracja czyta
te same 1231 przykładów, dzięki czemu porównujesz ją z bazą na tym samym ruchu.

Zacznij w katalogu głównym repozytorium z wolnym GPU i programem `basal`
w `PATH`. Sprawdź `basal optimize --help`. Wydanie v0.1.19 jeszcze nie
zawiera tego polecenia. Przykład kopiuje zestaw do nowego katalogu roboczego.

```sh
mkdir -p .cache/measurement-artifacts
run=$(mktemp -d "$PWD/.cache/measurement-artifacts/optimize-$(date +%F)-XXXXXX")
sample=examples/optimize-massive-pl
cp "$sample/fit.jsonl" "$sample/warm.jsonl" "$sample/holdout.jsonl" "$sample/labels.json" "$sample/check.sh" "$run/"
cd "$run"
pwd
workload=fit.jsonl

basal optimize --model 2.0-mini --dtype f16 --orders 1 --workload "$workload" \
  --target-p99 250 --concurrency 4 --objective throughput \
  --out "$run/report.json" --config-out "$run/serve.yml"
```

Pozostań w katalogu wypisanym przez `pwd`. W drugim terminalu przejdź
do tego samego katalogu. Przy `status: confirmed` porównaj bazę
i wygenerowany `serve.yml` na 1263 innych
poleceniach według [instrukcji sprawdzenia](../examples/optimize-massive-pl/README.md#sprawdzenie-na-nowych-danych).
Skrypt rozgrzewa serwer na 32 osobnych tekstach i sprawdza trafność przy użyciu
lokalnych etykiet. Przy braku rekomendacji pozostaje raport i niezerowy kod
wyjścia. [Sprawdź przyczynę](#odczyt-i-wdrożenie) przed kolejną próbą.

## Własne żądania

Do decyzji wdrożeniowej wybierz próbkę odpowiadającą długościom, typom pytań,
kolejności i współbieżności Twojego ruchu. Powtórzenia tekstów są potrzebne tylko
wtedy, gdy występują w aplikacji. Ustaw `workload` na ścieżkę do własnego pliku.

Polecenie przyjmuje JSONL w UTF-8. Każdy niepusty wiersz zawiera jeden
obiekt [TypeSafe System One](SYSTEM_ONE.md#v1systemone) lub rekord
`{"id": "...", "class": "...", "request": {...}}` jak w `basal benchmark`.
W rekordzie wymagane jest tylko `request`. Bez klasy pomiar dzieli żądania
według rozmiaru ciała po zakodowaniu. Pole `model` w żądaniu zawsze wskazuje
załadowany model. Poniżej przykład bez opakowania i bez pola `model`.

```json
{"state":"My parcel is late.","questions":{"topic":{"type":"choice","criteria":{"delivery":"Delivery issue","payment":"Payment issue"}}}}
```

Plik może mieć do 64 MiB i zawierać od 1 do 100 000 żądań. Używaj JSON,
który można wysłać bez dodatkowych nagłówków. Pole `assets` jest odrzucane
przed ładowaniem modelu. Multipart również nie jest obsługiwany. Polecenie dotyczy jednej fizycznej konfiguracji modelu,
bez kaskad, replik, baz danych, Batch API i UI. Działa na backendach
obsługiwanych przez `basal benchmark` dla tego modelu.

## Wybór celu i ograniczeń

W każdym trybie p99 musi zmieścić się w limicie na **każdym** poziomie
współbieżności. Wariant musi obsłużyć wszystkie żądania i przejść kontrolę
odpowiedzi. Przy remisie zostaje wcześniejszy wariant, najpierw bazowy.

| `--objective` | Kryterium wśród zakwalifikowanych wariantów |
| --- | --- |
| `throughput` (domyślne) | Najwięcej żądań na sekundę. Liczba żądań ze wszystkich poziomów podzielona przez sumę czasów ich faz HTTP. |
| `latency` | Najmniejsza z wartości `worst_p99_ms`, czyli najniższe p99 na najwolniejszym poziomie. |
| `energy` | Najmniej Wh GPU na 1000 pytań. Suma Wh podzielona przez sumę liczby pytań i pomnożona przez 1000. |

```sh
basal optimize --model 2.0-mini --workload "$workload" \
  --target-p99 100ms --objective latency --concurrency 1,4,8 \
  --batch-window-ms 2 --max-candidates 12 --out "$run/latency.json"

basal optimize --model 2.0-mini --workload "$workload" \
  --target-p99 100 --objective energy --concurrency 4 \
  --ram-reserve-gib 3 --gpu-reserve-gib 1.5 --out "$run/energy.json"
```

- `--concurrency` przyjmuje do ośmiu rosnących poziomów od 1 do 256.
  Każdy musi być co najwyżej równy liczbie wierszy z żądaniami. Domyślnie
  pomiar używa 1 i 4 klientów. Dla 2–3 wierszy drugi poziom maleje do liczby
  wierszy, dla jednego zostaje tylko 1 klient.
- `--warmup` ustala liczbę powtórzeń pierwszego żądania z każdej klasy przed
  pierwszą fazą danego przebiegu (0–10, domyślnie 1). Fazy kolejnych poziomów
  korzystają z tego samego rozgrzanego serwera. Przy zmianie konfiguracji
  i potwierdzaniu zwycięzcy silnik startuje od nowa.
- `--timeout-ms` dotyczy pojedynczego żądania, domyślnie 120 000 ms.
  `--max-large-inflight` to limit dużych żądań w serwerze (domyślnie 4).
  Zwiększaj go tylko przy wystarczającej pamięci hosta.
- `--ram-reserve-gib` i `--gpu-reserve-gib` pozostawiają domyślnie 2 GiB RAM
  i 1 GiB na każdym GPU. Działają zabezpieczenia benchmarku przed ładowaniem
  i po nim, obserwacja presji pamięci, swapu i próbkowanie co 200 ms. Pomiary
  mogą ominąć chwilowy szczyt. W trakcie pojedynczej operacji wciąż może
  zabraknąć pamięci. Wejście, wzorcowe odpowiedzi i odpowiedzi bieżącej fazy
  zajmują RAM w tym samym procesie.

## Co się zmienia

Punktem wyjścia są opcje modelu z CLI i domyślne limity `serve`. Każdy
kandydat zmienia jeden parametr względem bazy. `--max-candidates` (2–12,
domyślnie 12) ogranicza liczbę konfiguracji wraz z bazą. Cztery przebiegi
potwierdzające są dodatkowe. Poniżej kolejność po pominięciu wariantów bez zastosowania.

| Wariant | Zmiana |
| --- | --- |
| `baseline` | 8192 pakowane tokeny, HRRN, osobna kolejka powyżej 4096 tokenów, okno z profilu. |
| `small_batch`, `large_batch` | Limit 2048 lub 16 384 pakowanych tokenów. Większe żądanie może wykonać się samodzielnie. |
| `fifo` | Kolejność przyjścia zamiast HRRN, jeśli pomiar obejmuje wielu klientów. |
| `single_lane` | Jedna kolejka dla wszystkich długości (`long_tokens: 0`). |
| `no_prefix_cache` | Wyłączenie obliczonych wcześniej prefiksów szablonu, jeśli są używane. |
| `no_state_cache` | Wyłączenie cache K/V stanów, jeśli podano dodatnie `--state-cache-mb`. |
| `shorter_tree` | Maksymalnie 4096 tokenów w wierszu drzewa Llama, jeśli limit był większy. |
| `accurate_attention`, `balanced_attention` | Alternatywne tryby obliczeń kerneli CUDA przy `--inference-mode auto`. Dla Cortex Max Compact i Expert Compact pomiar zachowuje tryb zgodny z kalibracją. `balanced` dotyczy Llama FP16, gdy nie został wybrany automatycznie i nie podano `--think-numerics`. |
| `runtime_gemm` | `gemm_table: none` przy automatycznie dobranej tabeli. Jawna opcja `--gemm-table` pozostaje bez zmian. |
| `batch_window` | Jawne okno powrotu klientów przy współbieżności powyżej 1, jeśli różni się od okna bazowego. |

`--batch-window-ms` (0–1000, domyślnie 1) określa wariant do porównania.
Pole `batch_window_ms` trafia do wpisu modelu w YAML, jeżeli wariant wygra.
Brak pola zachowuje politykę profilu. Zero uruchamia kolejne partie bez
czekania. Dodatnia wartość pozwala na krótkie zbieranie powracających żądań
po partii z wieloma klientami, gdy nie została kolejka i od zakończenia
partii do nowej pracy minęło mniej niż 50 ms. Pierwsze żądanie po dłuższej
bezczynności startuje bez tego oczekiwania.

Dla samodzielnego YAML wymagane są domyślne `--kernels fused` i `--readout f32`,
16-bitowy tryb cache bez zapisu na dysk. [Cache stanu](STATE_CACHE.md)
pozostaje wyłączony, dopóki jawnie nie przyznasz mu pamięci. Silnik nie
zmienia wag, kwantyzacji, precyzji, kalibracji, polityki wyjścia ani porządku
opcji. Tryby obliczeń i wybór GEMM mogą zmienić numerykę. Wyniki bez tabeli
GEMM mogą też zależeć od składu partii. Faktycznie wybrane kernele i skrót
tabeli sprawdzisz w `execution_plan`.

## Pomiar i kontrola odpowiedzi

Każdy wariant otrzymuje ten sam plik w kolejności wierszy i te same poziomy
współbieżności. Klienci HTTP na adresie zwrotnym działają w pętli zamkniętej.
Po odpowiedzi klient wysyła następne żądanie. Kolejność zakończeń i faktyczne
partie mogą się różnić. Ładowanie, rozgrzewka i porównanie odpowiedzi są
poza czasem pomiaru. Opóźnienie żądania obejmuje wysłanie i odczyt całego
ciała odpowiedzi. p99 to element o numerze `ceil(0.99 × n)` w rosnącej
próbce, licząc od 1. Przy mniej niż 100 próbkach jest to maksimum.
Raport oznacza taki przebieg polem `p99_is_sample_maximum: true`. CLI ostrzega o małej
próbie wstępnej. Do oceny ogona rozkładu zbierz więcej żądań.

Referencją dla każdego unikatowego ciała jest jego pierwsza odpowiedź
w kolejności wejścia na pierwszym poziomie bazy. Kluczem jest SHA-256
zakodowanego żądania. Dalsze powtórzenia, także w bazie, podlegają kontroli.
Zmiana liczby pytań, tokenów lub innych pól `usage` dyskwalifikuje wynik.
Pominięte przy porównaniu są `usage.lane`, `usage.latency_ms` i czas
`think.ms` w odpowiedzi.

Domyślnie wartości JSON w `answers` muszą być identyczne. Opcjonalne
`--max-abs-diff` od 0 do 1 dopuszcza bezwzględną różnicę w polach
`probabilities`, `confidence`, `set_confidence`, `noul`, `score`,
`expected_score` i `expected_costs`. Pozostałe wartości, m.in. wybór,
akcja, zaznaczone elementy, decyzja o wstrzymaniu i dowody, muszą pozostać
identyczne. `noul` musi pozostać po tej samej stronie progu `>= 0.5`.
Dla `score` kontrolowany jest także najbardziej prawdopodobny poziom.
Przy remisie wygrywa pierwszy poziom w kolejności kryteriów.
Nie jest to porównanie logitów z FP32 upstream. Do takiej oceny służą
[`basal export` i `basal compare`](BENCHMARKS.md).

Energia to przyrost sprzętowego licznika NVML całej fizycznej karty CUDA,
włącznie z innymi procesami. Dla podziału warstw wynik obejmuje wszystkie
karty, każdą raz. Brak lub zatrzymanie licznika dla jednej z nich oznacza
`null` dla fazy i całego wariantu. Gdy wszystkie liczniki ruszyły, ale w krótkiej
próbie bazowej nie ma dodatniego odczytu, program jeden raz wydłuża pomiar
bazowy i stosuje tę samą liczbę powtórzeń dla wariantów. Pierwszą próbę
oznacza jako `energy_probe: true`. Brak pomiaru dla bazy wyklucza wybór według
energii. Pozostałe tryby działają również bez telemetrii energii.

## Kiedy powstaje rekomendacja

1. **Wybór do porównania.** Najpierw każda konfiguracja dostaje cały plik.
   Jeśli baza spełnia warunki i ma najlepszy wynik lub remis, program kończy
   z `inconclusive` i powodem `baseline_best`. Nie zaleca wtedy zmiany.
   Jeśli baza przekracza limit p99, do dalszej oceny może przejść najlepsza
   alternatywa spełniająca limit. Nadal musi poprawić cel wybrany przez operatora.
2. **Dobór długości.** Dla potwierdzenia potrzeba co najmniej 200 odpowiedzi na
   każdym poziomie oraz co najmniej 5 s mierzonego ruchu HTTP na poziom
   (10 s dla `energy`). Z czasu najkrótszej fazy obu ustawień program wyznacza
   liczbę powtórzeń całego pliku z zapasem do 25% czasu. Liczba powtórzeń jest
   wspólna dla wszystkich poziomów i obu konfiguracji. Powtórzenie tych samych
   danych wydłuża pomiar, ale nie zwiększa różnorodności próby.
3. **Dwie pary.** A to baza, B to wybrana alternatywa. Program od nowa ładuje
   model i rozgrzewa serwer w kolejności A, B, B, A. Porównuje pierwsze A
   z pierwszym B oraz drugie A z drugim B. Wyniki wstępne służą wyłącznie
   do wyboru wariantu i zaplanowania potwierdzenia. Program ponownie sprawdza
   rzeczywiste czasy, liczbę żądań, odpowiedzi, kalibrację, ustawienia i plan.
4. **Warunki decyzji.** W każdej parze B musi poprawić wybrany wskaźnik
   o co najmniej 3% względem A. W żadnej parze na żadnym poziomie
   przepustowość nie może spaść o więcej niż 3%. Kandydat musi spełnić limit
   p99 w obu przebiegach. Baza musi pozostać po tej samej stronie limitu,
   co podczas wyboru do porównania. To kryteria powtarzalności, bez gwarancji
   istotności statystycznej.

Program przewiduje do 100 000 żądań na poziom w jednym przebiegu i do 600 s
łącznego czasu mierzonego HTTP we wszystkich czterech przebiegach.
To limit prognozy. Faktyczny czas może być dłuższy, zwłaszcza po doliczeniu
ładowania modelu, rozgrzewki i sprawdzania odpowiedzi. Każda automatycznie
wydłużona faza ma limit 64 MiB treści odpowiedzi HTTP. Program sprawdza
prognozę i liczy odebrane bajty w trakcie pracy. Zdekodowany JSON zajmuje
dodatkowy RAM. Gdy minima przekraczają budżet, spróbuj ograniczyć liczbę
poziomów lub wybrać mniejszy reprezentatywny zestaw.

## Odczyt i wdrożenie

`source.sha256` identyfikuje plik wejściowy. Dla każdej próby w `candidates`
znajdziesz parametry w `settings`, skrót wag w `model.content_sha256`,
skrót kolejnych ciał w `workloads.mixed.ordered_payloads_sha256`, próbki
zagregowane według poziomu w `phases` i stan pamięci w `resources`.
`phases[].verification` podaje liczbę sprawdzonych odpowiedzi i zmian
oraz największą różnicę liczbową. `summary` zawiera wynik dla wszystkich
poziomów łącznie. W formacie `schema_version: 2`
każdy przebieg podaje `workload_repeats` i `p99_is_sample_maximum`.
Skrót wejścia dotyczy jednego pliku. Cztery wpisy z `confirmation: true`
pokazują świeże pomiary. Pole `confirmation.pairs` zawiera względne zmiany
w procentach. Wartość dodatnia oznacza poprawę. Tablica
`throughput_gain_pct_by_level` odpowiada kolejności `methodology.concurrency`.

| `status` | Interpretacja |
| --- | --- |
| `confirmed` | Obie pary potwierdziły zmianę. Dostępne są `recommendation` i `config_yaml`. |
| `inconclusive` | Brak wystarczających podstaw do zmiany ustawień. Szczegóły podaje `reason`. |
| `target_unmet` | Żaden zgodny wariant nie zmieścił się w limicie na wszystkich poziomach. |
| `verification_failed` | Nie udało się potwierdzić zgodności odpowiedzi lub kalibracji bazy albo potwierdzanego wariantu. |
| `energy_unavailable` | Do oceny celu energetycznego brakuje wymaganych odczytów. |
| `confirmation_failed` | W potwierdzeniu kandydat przekroczył limit p99. |
| `aborted` | Pomiar przerwany, np. po błędzie HTTP, przekroczeniu budżetu pamięci lub zmianie planu. Szczegóły zawiera `reason`. |

Przy `inconclusive` możliwe są brak lepszej alternatywy dla bazy
(`baseline_best`, `no_eligible_alternative`), przekroczenie prognozowanego
budżetu (`replay_budget_exceeded`), zbyt krótka faza (`phase_too_short`),
zmiana kwalifikacji bazy (`baseline_target_changed`), spadek przepustowości
(`throughput_regression`) lub zbyt mała bądź niepowtarzalna przewaga
(`insufficient_gain`).

Tylko `confirmed` daje kod wyjścia 0 i pozwala zapisać `--config-out`.
Brak rekomendacji pozostawia raport i kończy polecenie błędem.
Błędy argumentów, wejścia lub ścieżek mogą przerwać pracę przed raportem.
`--out` i `--config-out` wymagają nowych plików w istniejących katalogach.
Na systemach Unix polecenie tworzy oba pliki z uprawnieniami najwyżej
`0600`. Chroni to tylko te pliki. Chroń również wejście i przekierowany stdout.
Diagnostyka żądań używa numerów wierszy, statusów i kategorii błędu bez
identyfikatorów klienta ani odrzuconych wartości pól. Do odczytu JSON
możesz użyć `jq`.

```sh
jq '{status, reason, target_met, recommendation, confirmation, trials: [.candidates[] | {name, confirmation, summary}]}' "$run/report.json"
if jq -e '.status == "confirmed"' "$run/report.json" >/dev/null; then
  basal serve --config "$run/serve.yml"
fi
```

Użyj tego samego sprzętu, katalogu roboczego, środowiska, wersji programu,
wag i cache GEMM. Gdy katalog pobranych wag pozwala ustalić rewizję
Hugging Face, YAML przypina ją do skrótu commitu. W pozostałych przypadkach
pozostaje rewizja z konfiguracji wejściowej, która może wskazywać ruchomą
gałąź. Lokalne ścieżki względne są interpretowane względem katalogu
uruchomienia. `CUDA_VISIBLE_DEVICES` wpływa na numerację kart. Zmiana
`BASAL_GEMMA_FP8`, `BASAL_U1_GEMM`, diagnostycznych przełączników kerneli
lub zawartości cache dla `gemm_table: auto` może zmienić plan i wyniki.
YAML nie ustawia tych zmiennych środowiska.

Konfiguracja obejmuje jeden model i limity serwera. Przed
udostępnieniem go klientom sprawdź też [kontrolę dostępu](AUTH.md).
Raport może zawierać ścieżki i komunikaty diagnostyczne. Przed publikacją
zastosuj [zasady dla artefaktów](MEASUREMENT_ARTIFACTS.md).

Wniosek dotyczy sprawdzonych ustawień i obciążenia w czasie pomiaru.
Nie obejmuje wszystkich kombinacji parametrów ani ruchu o niezależnie
zadanym tempie napływu. Potwierdzenie nie gwarantuje utrzymania p99
po zmianie obciążenia, temperatury lub współdzielenia GPU.
