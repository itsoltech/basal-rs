# Basal 3.0, Omni 2.0 i Cortex 1.0

Silnik obsługuje natywne checkpointy decyzji z [Basal 3.0.7](https://github.com/rkinas/basal/tree/f871378959c4dbe8c72fdc4af035fcb4ed73fafc).
Dla każdego skrótu [katalog](../crates/basal-cli/src/models.rs) przypina rewizję repozytorium
`Remek/basal-<skrót>`. Starsze skróty i model domyślny zachowują poprzednie znaczenie.

| Rodzina | Wartości `--model` | Wejście |
|---|---|---|
| Bielik | `3.0-mini`, `3.0-max` | tekst |
| Omni | `omni-2.0-nano`, `omni-2.0-mini-preview`, `omni-2.0-mini`, `omni-2.0-max` | tekst, z `--media` także obraz i audio |
| Cortex Max | `cortex-1.0-max`, `cortex-1.0-edge`, `cortex-1.0-max-compact` | tekst |
| Cortex Expert | `cortex-1.0-expert`, `cortex-1.0-expert-edge`, `cortex-1.0-expert-compact` | tekst |
| Cortex Ultra | `cortex-1.0-ultra`, `cortex-1.0-ultra-edge`, `cortex-1.0-ultra-compact` | tekst |

Przykłady uruchomienia pojedynczego modelu w kompilacji CUDA

```sh
basal serve --model 3.0-mini
basal serve --model omni-2.0-nano --gemma-host-layers 1 --media
basal serve --model cortex-1.0-max
basal serve --model cortex-1.0-expert-edge --gemma-host-layers 10
```

Każde polecenie uruchamia osobny serwer. Można też wskazać katalog checkpointu
z kompletem oryginalnych plików.

Dla Omni 2.0 Nano i Mini dostępne są też tekstowe tryby z upstreamu 3.0.7.
[Instrukcja Edge](EDGE.md) opisuje wybór między lokalnym GGUF a checkpointem
safetensors z tabelami na hoście, konfigurację YAML oraz dobór kalibracji.

## Apple Silicon

W [kompilacji z bieżących źródeł](../README.md#budowanie) macOS wybiera Metal
i urządzenie 0. Poniższe polecenia uruchamiają osobne serwery. Obsługa nowych
modeli na Macu jest eksperymentalna. Na [M1 Pro z 32 GiB RAM](../reports/metal-m1-pr44-2026-12-21/README.md)
potwierdziliśmy zgodność decyzji z upstream FP32 dla krótkich tekstów w Nano
z tabelami na hoście (48/48) i w Pico (56/56). W [osobnym pomiarze](../reports/metal-mini-2026-12-21/README.md)
Bielik 3.0 Mini FP16 uzyskał 48/48 zgodnych decyzji, a Omni 2.0 Mini BF16
z tabelami na hoście 46/46. Dla Omni Mini użyliśmy wszystkich tensorów
tekstowych bez koderów mediów. Zmieniony skrót wyłączył certyfikowane
progi. Próby nie obejmowały mediów ani Cortex. Nie ustaliliśmy minimalnej
ilości pamięci potrzebnej do uruchomienia modeli na Macu.

Na Apple Silicon Nano w BF16 i FP16 (`nano-last-token.v2`) przetwarza tylko
pozycję odpowiedzi w ostatnich 20 warstwach dla pojedynczego tekstu
dwukierunkowego od 2 do 512 tokenów. Wcześniejsze warstwy korzystają ze
wspólnych macierzy kluczy i wartości dla ośmiu głów przy wejściu bez
dopełnienia. Pico w FP32 (`pico-deltanet.v3`) wykonuje rekurencję DeltaNet
całego fragmentu w jednym wywołaniu GPU. Dla wejść do 512 tokenów łączy
też konwolucję z SiLU i liczy wspólnie głowy uwagi.

Obie ścieżki wymagają domyślnych ustawień `--kernels fused`
i `--inference-mode auto` oraz adaptacyjnego planu. Zmieniają kolejność
obliczeń i sygnaturę planu. Opcja `--kernels candle` wyłącza zmiany opisane
w [pierwszym](../reports/metal-fast-2026-12-21/README.md)
i [drugim pomiarze czasu na M1 Pro](../reports/metal-second-2026-12-21/README.md).

Na M1 Pro z `--table-offload on` i `--dtype auto` tekstowy Omni 2.0
Mini wybiera FP16 przy tych samych ustawieniach, bez kwantyzacji.
Jawne `--dtype bf16` zachowuje BF16. Wybór FP16 przez `auto` wymaga
jawnego `on` dla tabel. Pozostałe układy Apple zachowują domyślną
precyzję BF16. Ostatni pomiar jakości Omni Mini w BF16 dotyczy v9.
Dla v14 nie powtórzyliśmy tego pomiaru. `--kernels candle` wyłącza też automatyczny wybór FP16
w tym modelu. Żeby porównać obie ścieżki w tej samej precyzji,
ustaw ją jawnie.

Profil `mini-last-token.v14` obsługuje BF16 na Apple Silicon i FP16
na M1 Pro. Dla pojedynczego tekstu bez dopełnienia cztery głowy
zapytania współdzielą klucze i wartości. Przy odczycie ostatniego
tokenu ostatnie 18 warstw aktualizuje tylko pozycję odpowiedzi.
Do 4096 tokenów globalna uwaga jest dwukierunkowa. Dłuższy tekst
dzielimy na fragmenty z przyczynową uwagą globalną i zachowujemy
klucze i wartości poprzednich fragmentów. Warstwy z oknem widzą
do 512 tokenów. W FP16 iloczyny uwagi używają akumulacji FP32,
a softmax zaokrągla wynik do FP16. Mini Preview pozostaje przy
ogólnej ścieżce Gemmy.

W Mini FP16 na M1 Pro przy 32–512 wierszach MLP może dopełnić
wejście zerami do wielokrotności 32. Dopełnienie obejmuje najwyżej
1/16 liczby wierszy albo, przy maksymalnie 256 wierszach, kończy
ostatni kafel 64 zajęty w ponad połowie. Po MLP odcinamy dodane wiersze.
Trzy kafle po 64 wiersze liczymy bez grupowania w pary. Dla niepełnych
kafli projekcji przy 32–256 wierszach kernel Clamp powtarza przy odczycie
ostatni wiersz i pomija nadmiarowe wyniki przy zapisie. Gdy potok
jest niedostępny, silnik używa wcześniejszej ścieżki Steel.
[Pomiar względem Edge](../reports/metal-mini-short-2026-12-26/README.md)
dotyczy wersji Clamp przed dodaniem tego powrotu do Steel.

Bielik 3.0 Mini w FP16 na M1 Pro przy adaptacyjnym planie, domyślnych
kernelach i trybie inferencji, bez kwantyzacji i diagnostycznych zmian
uwagi, używa `bielik-sdpa.v4`. SDPA w FP16 obsługuje pełne sekwencje
dwukierunkowe od 2 do 4096 tokenów i pojedyncze dłuższe sekwencje
przyczynowe bez prefiksu. Pozostałe układy drzewa korzystają z uwagi
FP32. Odczyt logitów liter w partii używa takiej samej redukcji
GEMV w FP32 jak pojedyncze pytanie.

[Porównanie z Edge i MLX na M1 Pro](../reports/metal-context-2026-12-21/README.md)
podaje czasy, różnice względem FP32, granice kontekstu i zużycie pamięci.
Wersje planów zmieniają ich sygnatury. Pomiary dotyczą tekstu,
jednego klienta i pełnych wag wydawcy.

W [pomiarze na M1 Pro](../reports/metal-mini-norm-2026-12-21/README.md)
mediany czasu odpowiedzi Omni Mini w v2 spadły o 15–21% względem v1.
Użyliśmy tabel na hoście i kopii wag z pominięciem nieużywanych bloków
tabeli osadzeń warstw. Wynik dotyczy czterech sprawdzonych tekstów.
Do pracy używaj pełnych wag wydawcy. Dla Bielika oba warianty łączące
normalizację z dodawaniem dały niestabilne wyniki lub wydłużyły czas,
więc nie wprowadziliśmy tej fuzji.

Na [pełnych wagach na M1 Pro](../reports/metal-mini-full-2026-12-21/README.md)
Omni Mini w BF16 z `--table-offload on` skrócił medianę czasu o 14,68–20,05%
względem v1 na czterech tekstach od 64 do 512 tokenów. W osobnej serii
przy przejściu z 512 na 513 tokenów mediana v2 wzrosła z 1,08 do 2,56 s.
Przy 513, 640, 768 i 1024 tokenach `--dtype f16` skróciło czas względem
BF16 o 12,76–13,54%. Dla tych wejść porównaliśmy decyzje obu precyzji
bez osobnej referencji FP32. W Bieliku SDPA dało 1,85–2,79% krótsze czasy
i większe maksymalne odchylenie prawdopodobieństwa po kalibracji
od FP32 na zestawie bench.

```sh
basal serve --model 3.0-mini
basal serve --model omni-2.0-mini --table-offload on
basal serve --model omni-2.0-nano --table-offload on
basal serve --model omni-2.0-mini --media
basal serve --model cortex-1.0-max-compact
```

| Rodzina | Domyślna precyzja na Metal | Ograniczenia |
|---|---|---|
| Bielik 3.0 | FP16 | Wejście tekstowe. |
| [Pico](PICO.md) | FP32 | Tekst. Można wybrać FP16. |
| [Omni](OMNI.md) | Dekoder BF16, dla tekstowego Mini 2.0 na M1 Pro z `--table-offload on` domyślnie FP16. Kodery obrazu i audio FP32 | Dla tekstu w Nano i Mini 2.0 opcja `--table-offload on` wczytuje z pliku wybrane wiersze osadzeń. Wyłącz ją przy `--media`. |
| Cortex 1.0 | BF16 | Tekst. Max Compact i Expert Compact wymagają BF16. |

Dla Gemmy zalecamy macOS 14 lub nowszy z obsługą BF16 w Metal.
CPU i GPU korzystają ze wspólnej pamięci. Silnik rozwija wagi [U1](U1.md)
przy ładowaniu. W Expert Compact dotyczy to także wszystkich ekspertów.
Rozmiar pliku Compact może więc znacznie zaniżać pamięć potrzebną do pracy.
Do wag dolicz bufory robocze, kontekst i ewentualne kodery mediów.

Max Compact i Expert Compact zapisują w `varloop_options.basal_rs`
`backend: metal` oraz `u1_gemm: dense`. Przy kalibracji dla CUDA silnik zachowuje
temperatury i wyłącza progi. Z `--strict-calibration` odrzuca taką konfigurację.
Reguły decyzyjne muszą odpowiadać rzeczywistemu trybowi wykonania.

Zostaw `quantization: none` i `state_cache_mb: 0`. Metal nie używa profilu
Omni v5 ani jego `recheck`. W8A16 (`--mode int8`), fuzje U1, FP8, podział warstw
i repliki wymagają CUDA. [Edge z GGUF](EDGE.md) korzysta z oddzielnej biblioteki.

## Max Compact i Expert Compact

Oba modele wymagają jednego GPU z BF16. Dla [Apple Silicon](#apple-silicon)
obowiązują opisane wyżej zasady pamięci i kalibracji. Poniższe wyniki dotyczą CUDA.
Po [kompilacji CUDA](../README.md#budowanie) wybierz jedno z poniższych
poleceń. Opcjonalne `--device N` wskazuje kartę.

```sh
basal serve --model cortex-1.0-max-compact
basal serve --model cortex-1.0-expert-compact
```

| Model | Architektura | Rozmiar checkpointu | Próg bramki VarLoop | WorkSet v2 |
|---|---|---:|---:|---|
| [Max Compact](https://huggingface.co/Remek/basal-cortex-1.0-max-compact/tree/0b06f55698322bbc20f687cde8c08c782058c0f1) | Gemma 4 Unified 12B | 7,49 GiB | 0,80 | od 384 tokenów |
| [Expert Compact](https://huggingface.co/Remek/basal-cortex-1.0-expert-compact/tree/57ee4ce3a55f415017b7ed508f2f0b21018d29de) | Gemma 4 26B-A4B MoE, 8 ze 128 ekspertów na token | 13,70 GiB | 0,88 | wyłączony |

Rozmiary pochodzą z [opisu wydania upstream](https://github.com/rkinas/basal/blob/v3.0.6/docs/RELEASE_NOTES_3_0_6.md).
Zapotrzebowanie na VRAM zależy też od długości promptu i buforów roboczych.
[Max Compact](../reports/upstream-306-2026-12-14/README.md) wskazał tę samą
opcję co graf CUDA BF16 w 49 z 49 odczytów. Po zmianie obliczeń uwagi i RMSNorm
[Expert Compact](../reports/compact-numerics-2026-12-14/README.md) uzyskał
85 z 85 zgodnych wyborów. W Expert największa różnica prawdopodobieństwa
wyniosła 3,96 punktu procentowego. W jednym przypadku tylko Rust przekroczył
próg 0,90. Przed włączeniem automatyzacji sprawdź progi na własnych danych.

- Użyj `dtype: auto` lub `dtype: bf16` z domyślnymi `quantization: none` i
  `state_cache_mb: 0`. Na CUDA silnik automatycznie wybiera `fused` dla spakowanych
  wag [U1](U1.md). Nie włączaj `BASAL_GEMMA_FP8`, `--inference-mode balanced`,
  `--media`, `--replica-devices` ani `--layer-split`.
- Expert Compact trzyma wszystkich ekspertów na GPU i wymaga `gemma_host_layers: 0`.
  W Max Compact można [przenieść MLP do RAM](U1.md#wagi-mlp-w-ram-i-kalibracja).
- Na CUDA użyj `CALIBRATION.json` z tej samej rewizji i domyślnego `--orders 1`.
  `--strict-calibration` odrzuca niedopasowaną kalibrację. Zasady porównania
  z grafem CUDA BF16 opisuje [eksport referencji](BENCHMARKS.md#cortex-compact).

<a id="zakres-zgodności-z-306"></a>

## Zakres integracji z 3.0.7

Natywny serwer Rust działa samodzielnie. Narzędzia korzystające z Pythona
uruchamia się oddzielnie. Wymagają ustawienia `BASAL_PYTHON` i zainstalowania
`basal-engine` oraz `basal-sdk` w wersji 3.0.7. [Instrukcja instalacji](TOOLS.md)
opisuje wszystkie 20 poleceń, wymagania sprzętowe i dodatkowe pakiety.

| Funkcja | Wykonanie |
|---|---|
| Pytania i odpowiedzi | Rust obsługuje `choice`, `noul`, `score`, `multi`, `act`, `tool`, `rank`, zależności, pomijanie, błędy pojedynczych pytań i `trace`. Zobacz [API](SYSTEM_ONE.md#v1basal), [migrację](TASKS.md) i [cztery SDK](SDK.md). |
| Kalibracja i reguły | Rust stosuje `coverage`, `max_error`, zbiory odpowiedzi, abstencję i reguły decyzji. [Log i dobór próby](REVIEW.md) obsługuje serwer. `calibrate`, `fit-decisions` i `feedback` wykonuje Python. |
| HTTP i media | Rust udostępnia `/v1/capabilities`, multipart, cache odpowiedzi z TTL i [klasyfikację czatu](CHAT.md). Może też przekazywać czat do osobnego serwera. Zarządzanie procesem vLLM zapewnia `serve-upstream`. |
| Ponowny odczyt i routing | Rust wykonuje warunkowy drugi odczyt tekstu i obrazów. `basal router` uruchamia w Pythonie kaskady, eskalację, łączenie odpowiedzi i model zapasowy. |
| Obliczenia i pamięć | Rust udostępnia [VarLoop i podstawowy LoopCD dla Cortex](#sterowanie-varloop), [kontrolery V6 i V7](#kontrolery-v6-i-v7), [FP8 row](FP8.md), [U1 W4A16](U1.md) i [cache stanu Llama](STATE_CACHE.md). Tryby `dual`, `prefix_bidir` i izolacja opcji wymagają zgodnego modelu oraz `serve-upstream`. |
| Omni 2.0 Nano i Mini | [Edge](EDGE.md) wywołuje bibliotekę upstream przez ABI 1. CUDA i Metal obsługują tabele na hoście. W8A16 dla Mini wymaga CUDA od SM80. |
| Nawigacja | [MCP w Rust](MCP.md) obsługuje `navigate` i `read_page` przez HTTP i stdio. Budowanie drzewa i czytanie PDF przez `basal navigate` wymaga Pythona. |
| Trening i narzędzia | Trening LoRA, adaptery, interpolację, eksport GGUF, `selfcheck`, `agree` i `viz` wykonują oryginalne narzędzia Pythona. Serwer Rust czyta GGUF wyłącznie w trybie Edge. Nie przyjmuje dystrybucji MLX ani ModelOpt FP8. |

`basal serve --model 2.0-mini --reread 0.9` włącza drugi odczyt dla
mało pewnych decyzji w modelu przyczynowym formatu 2. Domyślne
`--reread-combine mean` łączy rozkłady obu odczytów przed kalibracją.
`second` zachowuje tylko drugi. `--reread-max-tokens` ogranicza drugi
prompt do 2048 tokenów domyślnie. Z procesorem obrazu i `--media` można
ustawić `--reread-image` na 70, 140, 280, 560 lub 1120 tokenów.
Ponowny odczyt wyklucza modele dwukierunkowe i obsługę Batch.

`rank` działa w trybie online. Łączny limit to domyślnie 10 000 kandydatów
na żądanie. Po rozwinięciu promptów obowiązuje także budżet 32 MiB liczony
dla dwóch możliwych kolejności. Przy `chunk: 0` może on wymusić inny podział
kandydatów niż u serwera Python. Zasady pracy w tle opisuje [Batch](BATCHES.md).

## Odczyt i kalibracja

- `two_way` w `basal.json` pozwala czytać przyszłe tokeny w ramach jednego promptu.
  Opublikowane modele mają limity 4096 tokenów na prompt i 8192 na rekord.
  Limit rekordu uwzględnia wspólny prefiks raz w danej rundzie żądania.
  Przekroczenie limitu rekordu przełącza rundę na maskę przyczynową.
  Limit promptu dotyczy jego wiersza. Kolejne porządki opcji pozostają odizolowane
  także po zmianie maski. Nie można ponownie użyć KV stanu ani prefiksu.
  Pozostaw `state_cache_mb` równe zero.
- W Omni 2.0 i Cortex model czyta dwukierunkowo warstwy globalne.
  Tekst w oknie przesuwnym zachowuje maskę przyczynową.
  [Omni](OMNI.md) opisuje obsługiwane wejścia multimedialne.
- Przy `auto` dla safetensors na CUDA Bielik i Omni Nano używają FP16, pozostałe modele z tabeli
  BF16. Wieże mediów zachowują BF16 w trybie FP16 dekodera. Max Compact i Expert
  Compact wykluczają `--dtype f32`. `--inference-mode accurate` dla Gemmy
  wyłącza m.in. fuzję RoPE i grupowanie dwukierunkowych promptów, zachowując wybrany dtype.
  W trybie adaptacyjnym skład paczki może zmieniać zaokrąglenia.
- Dla Omni 2.0 pojedyncza karta CUDA może grupować krótkie dwukierunkowe wejścia
  tekstowe do 512 tokenów w przedziałach po 64 tokeny. Limit wynosi 32 wiersze
  i 2048 tokenów z dopełnieniem. Maska wyklucza dopełnienie z odczytu. Repliki
  i podział warstw używają osobnych wierszy. Po równoczesnej obsłudze kilku żądań
  serwer może poczekać do 3 ms na powracających klientów, jeżeli kolejka była
  pusta, a przerwa krótsza niż 50 ms. Pierwsze żądanie po dłuższej bezczynności
  rusza od razu. Cortex wykonuje każdy prompt oddzielnie.
- W Bieliku dobór temperatury uwzględnia kalibrację LlamaGraph i liczbę porządków.
  W Gemmie silnik sprawdza metadane kalibracji, w tym ustawienia VarLoop dla Cortex.
  Przy niezgodności lub braku potwierdzenia pochodzenia progów silnik oznacza
  kalibrację jako niezweryfikowaną i nie stosuje jej progów. Temperatury mogą
  nadal obowiązywać. Dotyczy to m.in. Preview i profili Cortex Edge dopasowanych
  do arytmetyki FP8. `--no-calibration` wyłącza także temperatury.
  Zgodność decyzji na próbkach z raportu nie potwierdza gwarancji progów
  `max_error` dla innej precyzji, karty ani składu paczki.
- Przy migracji starszej kolejki zadań uwzględnij [zmiany w planerze](BATCHES.md#zmiana-wersji-planera),
  m.in. rozpoznawanie języka polskiego w zapisie NFD i obsługę dosłownych
  tokenów specjalnych w polach użytkownika.

## Cortex i pamięć

### Sterowanie VarLoop

Domyślnie dziewięć modeli Cortex 1.0 dopuszcza dwa przebiegi rdzenia z progiem
wczesnego wyjścia z `varloop.json`. Aby zachować dotychczasowe ustawienia, pomiń
wszystkie trzy opcje. Zmiana liczby przebiegów, progu lub siły kontrastu może
zmienić decyzję modelu.

Na Metal nie zweryfikowaliśmy jeszcze wyników inferencji Cortex ze zmienioną
liczbą przebiegów, innym progiem wyjścia ani z włączonym LoopCD.

```sh
basal serve --model cortex-1.0-max --varloop-passes 1
basal serve --model cortex-1.0-max --varloop-passes 3 --varloop-exit-tau off --varloop-contrast-omega 0.1
```

W drugim przykładzie Max wykonuje trzy przebiegi rdzenia. Ten sam wybór w YAML
dotyczy tylko wskazanego modelu. Flagi CLI nadpisują odpowiednie opcje wszystkich
modeli serwera. W konfiguracji mieszanej ustawiaj je wyłącznie przy modelach Cortex.

```yaml
models:
  - path: ./models/basal-cortex-1.0-max
    varloop_passes: 3
    varloop_exit_tau: "off"
    varloop_contrast_omega: 0.1
```

- `--varloop-passes` przyjmuje od 1 do 4, do wartości `max_passes` w checkpoincie.
  Przy jednym przebiegu (P1) silnik pomija sondę, WorkSet i kontrast. Nie ładuje
  na GPU wag sprzężenia zwrotnego ani adapterów LoRA. Od P2 każdy przebieg
  używa własnego osadzenia, wyników poprzedniego przebiegu i tych samych adapterów.
- `--varloop-exit-tau` przyjmuje próg od 0 do 1 włącznie albo `off`.
  Sonda ocenia wynik tylko po P1. Osiągnięcie progu wystarcza do wyjścia,
  również przy równości. Wartość `off` wyłącza sondę. W wariantach Compact nadal
  działa osobny próg pewności odpowiedzi P1 równy 0,95.
- `--varloop-contrast-omega` przyjmuje skończoną liczbę nieujemną. Domyślne
  zero wyłącza LoopCD. Po pogłębieniu dodatnia wartość wzmacnia różnicę między
  końcowym stanem rdzenia a P1 przed warstwami końcowymi. Przy aktywnej sondzie
  silnik mnoży tę wartość przez `1 − p_gate`. Przy `off` stosuje ją bez skalowania.

Max Compact i Ultra Compact przy co najmniej 384 tokenach używają WorkSet v2. Aktualizują
192 ostatnie pozycje i 128 wybranych z wcześniejszej części promptu. Przed P3
i P4 ponawiają wybór na podstawie ocen z P1 i poprzedniego przebiegu. Pozostałe
pozycje zachowują ostatni stan i KV. Expert Compact nie stosuje WorkSet.
Po pogłębieniu wszystkie modele Compact stosują osobny kontrast 0,10
po warstwach końcowych. Rust sprawdza długość każdego promptu osobno. Graf Pythona
używa maksimum w paczce, więc przy długościach 383 i 384 wynik krótszego
promptu może się różnić.

### Kontrolery V6 i V7

Żaden z dziewięciu przypiętych modeli Cortex 1.0 nie zawiera wag kontrolera.
Nie sprawdziliśmy działania V6 ani V7 podczas inferencji na Metal.
Przy ładowaniu lokalnego modelu Cortex Gemma 4 Rust szuka obok `varloop.json`
najpierw `v7_controller.safetensors`, a następnie `v6_controller.safetensors`.
Jeśli są oba pliki, używa V7. Nie trzeba zmieniać opcji serwera.

Przy jednym przebiegu silnik odnotowuje wersję kontrolera, ale pomija jego
wagi. Przy kolejnych przebiegach wymaga osadzeń `pass_embed` i kompletu
adapterów `pass2_lora`. Obsługuje wagi kontrolera w BF16 i FP32.
Aktywna sonda CoreGate wymaga również pliku `core_gate_head.json`.

Zależnie od zawartości pliku kontrolera silnik stosuje MoLE i CodaEntryLoRA
od P2 oraz DeepCoreLoRA od P3. Przed warstwami końcowymi może zastosować
WrapUpExitBridge w V7, a następnie AnchoredSkip. Ten ostatni zachowuje historię
stanów dla całego promptu i wymaga dodatkowej pamięci na obliczenia FP32.

- Przy wielu przebiegach pierwszeństwo ma jawny próg wyjścia, potem
  `default_exit_tau`. Gdy go brakuje, model z CoreGate używa 0,88.
  Przy liczbowym progu bez CoreGate silnik sprawdza największe
  prawdopodobieństwo odpowiedzi po P1 (Coda Lens).
- Domyślny próg zachowania odpowiedzi P1 wynosi 0,95, a siła kontrastu po
  warstwach końcowych 0,10. Wartość `--varloop-exit-tau off` pozostawia
  ten osobny próg aktywny. Compact może zmieniać ustawienia w metadanych.
- Przy ponad 512 tokenach WorkSet domyślnie aktualizuje ostatnie 256 pozycji
  i 256 wybranych spośród wcześniejszych. Modele MoE i tryb Coda Lens
  przetwarzają cały prompt.

### Kalibracja i porównanie

`/v1/models` zwraca `varloop_passes`, `varloop_exit_tau`, `varloop_contrast_omega`
i `varloop_options`. Ustawienia wchodzą do sygnatury reguł. Przy P1 pominięty
próg ma wartość `null`. Jawny próg i dodatnia siła kontrastu pozostają w metadanych
także przy P1. Po zmianie ustawień Rust odrzuca progi ze starszej kalibracji
bez informacji o VarLoop. Przy niezgodności zachowuje temperatury, a z opcją
`--strict-calibration` odmawia załadowania niedopasowanej kalibracji.
Model z kontrolerem wymaga do użycia progów zgodnego `fitted_on.model_content`
oraz oznaczenia `v6` lub `v7` w `fitted_on.varloop_options.basal_rs.controller`.

W kodzie korzystającym z `basal-core` użyj `manifest.varloop()` zamiast
bezpośredniego odczytu pola `manifest.varloop`. Aby zmienić ustawienia,
wczytaj manifest ponownie przez `ModelManifest::load_with_varloop`.
`load_decision_rules` sprawdza wszystkie cztery pola VarLoop względem manifestu,
również gdy plik reguł i przekazana sygnatura są ze sobą zgodne.

Do porównania użyj tych samych trzech opcji w
[`export_reference_v3.py`](../tools/reference/export_reference_v3.py) i `basal export --upstream`.
Flaga `--upstream` wybiera parser żądań Pythona. Domyślny eksport i
`basal check-prompts` używają dialektu TypeSafe.
Porównaj decyzje i wartości liczbowe przez [`basal compare`](BENCHMARKS.md).
Zgodność tokenów z `basal check-prompts` potwierdza przygotowanie wejść.
Nowe ustawienia przebiegów i kontrastu wymagają osobnego pomiaru na pełnych wagach.
Zgodność numeryczna V6 i V7 pozostaje niepotwierdzona. Do eksportu referencji
z kontrolerem wybierz tryb grafowy upstream odpowiedni dla modelu, np.
`--mode fast`. Wersje upstream 3.0.6 i 3.0.7 odrzucają te wagi w trybie `eager`, również
przy strumieniowym odczycie FP32.

Opcja `--varloop-auto off` i warianty LoopCD sterowane przez
`VARLOOP_CD_*` pozostają dostępne przez [`serve-upstream`](TOOLS.md#cortex-i-loopcd).

### Wagi i pamięć

Expert, Expert Edge i Expert Compact wybierają ekspertów dla poszczególnych tokenów.
Cortex Edge wymaga dostarczonego cache `u1_a16_cache_*.safetensors` oraz metadanych
`u1a16_gauge_meta.json`. Czytnik kontroluje układ i opublikowany identyfikator
cache. Nie regeneruje cache ani nie wylicza ponownie identyfikatora ze zmienionych
wag. Warianty Compact zawierają spakowane tensory bezpośrednio w plikach
`model-*.safetensors`. [Opis U1](U1.md) podaje różnice w odtwarzaniu wag.

`--gemma-host-layers N` (YAML `gemma_host_layers`) przenosi na CPU wagi MLP
pierwszych N warstw lub stosy ekspertów w Expert i Expert Edge. Jeśli model ma tabelę
osadzeń per warstwa (PLE), przy N większym od zera również ona pozostaje na CPU.
Wybrane dane są przesyłane do GPU w czasie obliczeń. Oszczędność VRAM zależy
od modelu i może kosztować dużo czasu oraz RAM. Hostowe projekcje U1 są gęste.
Wartość domyślna to zero. Cortex wymaga jednej karty i pełnego promptu.

Po pobraniu modelu sprawdź dolną granicę pamięci macierzy dekodera przez
`basal doctor --model cortex-1.0-max-compact` lub wstępną kontrolę benchmarku.
Należy zostawić zapas na dodatkowe wagi, aktywacje, media, transfery i bufory
tymczasowe. Nowe ścieżki Gemmy nie kwalifikują się do pracy w tle z gwarantowanym
limitem pamięci. [Raport dla upstream 3.0.5](../reports/upstream-305-2026-12-12/README.md)
obejmuje 13 wcześniejszych modeli na dwóch kartach Ada.

[Porównanie API i przepustowości](../reports/contract-305-2026-12-12/README.md)
opisuje wyniki dla 2.0 Mini, 1.5 Mini, Omni Nano i Cortex Edge, w tym
różnicę pozycji w rankingu BF16, koszt cache i ograniczenia próbki.
