# Opcjonalne narzędzia Basal 3.0.7

`basal serve` nadal uruchamia [silnik Rust](UPSTREAM_3.0.md). Nie wymaga Pythona.
`basal serve-upstream` uruchamia [basal-engine 3.0.7](https://github.com/rkinas/basal/tree/f871378959c4dbe8c72fdc4af035fcb4ed73fafc)
z jego własnymi ustawieniami modelu, HTTP, bezpieczeństwa i kolejkowania.
Żaden z serwerów nie przełącza się automatycznie na drugi. Konfiguracja YAML,
konta i magazyn zadań serwera Rust nie konfigurują procesu Python.
Do serwowania [Omni 2.0 Nano i Mini z GGUF lub tabelami na hoście](EDGE.md)
przez `basal serve` pomiń instalację z tej strony.

## Instalacja przed uruchomieniem

Użyj osobnego środowiska z Pythonem 3.10 lub nowszym. Pakiet `basal` 2.x
zajmował ten sam katalog co `basal-engine`. Wskaż bezwzględną ścieżkę do
zaufanego interpretera w tym środowisku. Przykład zakłada Linuksa, kartę
NVIDIA i sterownik zgodny z CUDA 12.8.

```sh
uv venv --python 3.12 "$HOME/basal-307"
export BASAL_PYTHON="$HOME/basal-307/bin/python"
uv pip install --python "$BASAL_PYTHON" torch==2.11.0 torchvision==0.26.0 \
  --index-url https://download.pytorch.org/whl/cu128
uv pip install --python "$BASAL_PYTHON" \
  'basal-engine[fp8,media,finetune,gguf-export,navigate,pdf,mcp]==3.0.7'
uv pip check --python "$BASAL_PYTHON"
basal navigate build --help
```

Wybierz potrzebne dodatki w nawiasie. Do narzędzi HTTP wystarczy
`basal-engine==3.0.7` z zależnościami, w tym `torch>=2.11,<2.15` (na CPU wybierz
indeks `https://download.pytorch.org/whl/cpu`). Pakiet przypina `basal-sdk==3.0.7`
i `transformers==5.17.0`. Zapisz zestaw wersji także dla zależności pośrednich
przez `uv pip freeze --python "$BASAL_PYTHON" > basal-307-requirements.txt`.
W nowym środowisku na takiej samej platformie zainstaluj najpierw te same
wersje Torch i torchvision z tego samego indeksu, a potem resztę przez
`uv pip install --python "$BASAL_PYTHON" -r basal-307-requirements.txt`.

| Dodatek lub pakiet | Zastosowanie i warunki |
|---|---|
| `fp8`, `nvfp4` | TorchAO 0.18.0. FP8 wymaga NVIDIA SM 8.9 lub nowszej, NVFP4 wymaga Blackwell. Kompilowane tryby CUDA, w tym `fast`, potrzebują kompilatora C i nagłówków systemowych. |
| `media` | Obrazy i audio w Omni z `--media on`. Dopasuj torchvision do wersji i kompilacji Torch. Dla Qwen3.5 w trybie `fast` doinstaluj `flash-linear-attention==0.5.2`. |
| `finetune` | Trening LoRA z PEFT. Zaplanuj miejsce na model wynikowy i adapter. |
| `gguf-export`, `gguf` | Pierwszy służy do eksportu. Drugi instaluje llama-cpp-python do inferencji w trybie `gguf`. |
| `edge` | Instaluje `basal-edge==0.1.0` dla `serve-upstream --mode edge`. CUDA na Linuksie x86_64 wymaga też `basal-edge-cuda==0.1.0`. |
| `navigate`, `pdf` | Klasteryzacja stron przez scikit-learn oraz czytanie PDF przez pypdf 6.21.2. |
| `mcp` | Instaluje `mcp>=2.3,<3` dla `mcp-upstream` i `serve-upstream --mcp on`. |
| `mlx`, `vllm`, `tpu` | Odpowiednio Apple Silicon z natywnym Pythonem 3.11+, vLLM z własnym zestawem zależności Torch i eksperymentalny TPU na Linuksie z Pythonem 3.12+. Zobacz [instalację dla danej platformy](https://github.com/rkinas/basal/blob/v3.0.7/docs/INSTALL.md). |

Wagi i pozostałe pliki pobierz osobno przed uruchomieniem. Poniższe polecenie
pobiera Basal 3.0 Mini w [rewizji z katalogu Rust](../crates/basal-cli/src/models.rs).

```sh
hf download Remek/basal-3.0-mini --revision a05d0ba2b6da4ba370a0f95c9a51c2dcb8db3a5d \
  --local-dir ./models/basal-3.0-mini
```

W poleceniach Python podawaj katalog lokalny lub pełny identyfikator repozytorium
z dostępną lokalnie rewizją. Skróty modeli Rust nie są rozwijane. CLI nie instaluje
pakietów i wymusza `HF_HUB_OFFLINE=1` oraz `TRANSFORMERS_OFFLINE=1`. Brakujący
model trzeba uzupełnić przed startem. To ograniczenie dotyczy pobierania z Hubu.
Klienci HTTP, router i zewnętrzne usługi nadal mogą łączyć się z siecią.

## Wywołanie

`basal help navigate` wyświetla lokalny opis. Po ustawieniu `BASAL_PYTHON`
`basal navigate --help` i `basal navigate search --help` pokazują już pełną pomoc
z pakietu. Ta sama zasada dotyczy innych poleceń z tej strony. CLI udostępnia
[wszystkie 20 programów pakietu](https://github.com/rkinas/basal/blob/v3.0.7/pyproject.toml).
W pomocy upstreamu `basal-NAME` odpowiada `basal NAME` z czterema wyjątkami.

| Program Python | Wywołanie w CLI | Odrębne polecenie Rust |
|---|---|---|
| `basal-serve` | `basal serve-upstream` | `basal serve` uruchamia natywny serwer |
| `basal-prepare` | `basal prepare-upstream` | `basal prepare` pokazuje prompty, tokeny i wiersze żądania bez GPU, również z `--upstream` |
| `basal-bench` | `basal bench-upstream` | `basal bench` mierzy silnik Rust z `--reference` i `--out` |
| `basal-mcp` | `basal mcp-upstream` | `basal mcp` łączy stdio z `/v1/basal` bez Pythona |

Opcje Rust podaj przed nazwą polecenia. Po nazwie zachowaj składnię upstreamu,
łącznie z separatorem `--` routera. CLI wywołuje interpreter z `-I` bez powłoki,
sprawdza wersje dystrybucji i importowanych modułów `basal` i `basal_sdk`,
po czym uruchamia punkt wejścia zainstalowanego pakietu. Proces dziedziczy
katalog roboczy, stdin, stdout i stderr. Na Linuksie i macOS zastępuje proces
CLI, więc Ctrl-C, pozostałe sygnały i kod zakończenia obsługuje program upstreamu.
Używaj zaufanego środowiska, kodu konwertera i plików modeli. Izolacja importów
Pythona nie ogranicza dostępu do plików.

## Serwowanie

Przykłady to osobne uruchomienia z lokalnymi wagami. Bez `--mode` upstream
dobiera tryb na podstawie sprzętu i modelu. Listę trybów, w tym `int8`,
`nvfp4`, `gguf`, `edge`, `ollama`, `llamacpp`, `vllm`, `sglang`, `strix` i `tpu`,
podaje `basal serve-upstream --help`. Sprawdź wymagania dla swoich wag
w [instrukcji instalacji](https://github.com/rkinas/basal/blob/v3.0.7/docs/INSTALL.md#engines).

```sh
basal serve-upstream --model ./models/basal-3.0-mini --mode fast \
  --llama-graph on --template-prefix off --port 8000
basal serve-upstream --model ./models/basal-3.0-mini-MLX-8bit --mode mlx --mlx-forward metal
basal serve-upstream --model ./models/basal-omni-1.0-mini --mode eager --media on
basal serve-upstream --model ./models/basal-2.0-mini --mode eager --adapter ./lora
basal serve-upstream --model ./models/basal-2.0-mini --mode fast --reread 0.7
basal prepare-upstream --model ./models/basal-2.0-mini --mode fast --out ./prepared
basal serve-upstream --model ./models/basal-2.0-mini --mode fast --prepared ./prepared
```

- Dla Basal 3.0 na CUDA włącz `--llama-graph on`, dla Mini wyłącz też prefiks
  szablonu. Dotyczy to również wersji `-FP8` z `--mode fp8`. W trybie `mlx`
  modele dwukierunkowe wymagają `--mlx-forward metal`.
- `--media on` wymaga modelu z odpowiednim enkoderem. Do `/v1/basal` lub
  `/v1/systemone` wyślij obrazy i audio w `media` jako base64 albo użyj
  `multipart/form-data` z częścią JSON `request` i plikami `media`.
- `--adapter` przyjmuje LoRA PEFT lub mlx-lm. Dla GGUF najpierw użyj
  `fuse-adapter`, a potem `export-gguf`. Nie nakładaj adaptera na checkpoint FP8.
- `--reread 0.7` ponawia odczyt niepewnych odpowiedzi na pytania wyboru
  i tak/nie w krótkich żądaniach (domyślnie do 2048 tokenów w najdłuższym
  prompcie). Drugi odczyt powtarza stan na zgodnym modelu formatu 2.
  `--reread-combine mean` uśrednia logarytmy prawdopodobieństw, `second` bierze
  tylko drugi odczyt. Z `--media on` można też podać `--reread-image 560`
  jako budżet tokenów obrazu w drugim odczycie.
- `prepare-upstream` zapisuje skompilowane kernele dla danej konfiguracji CUDA.
  Użyj tych samych ustawień przy serwowaniu. Grafy CUDA są rejestrowane przy
  każdym starcie. Katalog zawiera kod wykonywalny, więc korzystaj wyłącznie
  z zaufanych artefaktów. `--prepared off` wyłącza ich ładowanie.

### Omni 2.0 Nano i Mini

W serwerze Python `--mode edge` wybiera bibliotekę ggml z pakietu
`basal-edge`. Opcja `--mode gguf` wybiera odczyt przyczynowy llama.cpp.
Oba tryby wymagają lokalnych wag `--gguf` oraz metadanych `--model`.
Przy użyciu safetensors `--table-offload` działa w silniku PyTorch.
Wymagania i pomiary [opisane przez upstream](https://github.com/rkinas/basal/blob/v3.0.7/docs/EDGE.md)
dotyczą jego implementacji. [Wariant Rust](EDGE.md) ma osobne ograniczenia.

### Obciążenie i powtarzalność

W trybie `fast` opcje `--max-batch` i `--batch-window-ms` sterują wielkością
grup i czasem oczekiwania na następne żądania. `--long-lane auto` pozwala
oddzielić długie dokumenty od krótkich żądań na obsługiwanych modelach.
`--deterministic` przetwarza po jednym żądaniu i wyklucza `--state-cache-gb`
oraz `--prefix-cache on`. Skutki dla wydajności i wyników sprawdź przez
`loadtest` oraz `loadtest --determinism N` na tym samym serwerze.

Pamięć stanu jest wspólna dla klientów. Na zgodnych modelach jednokierunkowych
z grafami CUDA `--state-cache-dir` wraz z `--state-cache-gb` przechowuje także
na dysku tokeny, z których można odtworzyć tekst. Chroń katalog jak dane wejściowe.
Osobna opcja `--response-cache-mb` przechowuje gotowe odpowiedzi, z podziałem
według klucza przy `--api-keys`. Wyłącz ją przy pomiarach silnika i zbieraniu
próby audytowej (`--review-sample`).

### Odczyt dwukierunkowy, prefiks i izolacja opcji

Sposób odczytu określają [metadane w `basal.json`](https://github.com/rkinas/basal/blob/v3.0.7/basal/prompt.py).
Katalogi `dual`, `prefix` i `isolated` poniżej oznaczają odpowiednio wytrenowane
modele Gemma 4. Samo dopisanie pola do pliku nie wystarczy.

```sh
basal serve-upstream --model ./models/dual --mode fast --dual-reading auto
basal serve-upstream --model ./models/prefix --mode fast --state-cache-gb 2
basal serve-upstream --model ./models/isolated --mode eager --eager-forward basal
```

- Przy **`two_way`** warstwy globalne czytają cały prompt w obu kierunkach.
  Po przekroczeniu `max_prompt` dla promptu lub `max_record` dla żądania
  odczyt jest jednokierunkowy (domyślnie 4096 i 8192 tokeny).
  Model z samym `two_way` nie współdzieli stanu między pytaniami. Wyklucza
  `--soam on`, pamięć podręczną stanu i `--reread`.
- Przy **`prefix_bidir`** model czyta w obu kierunkach prefiks do końca stanu
  (powyżej `max_prefix`, domyślnie 4096 tokenów, w jednym kierunku).
  Pytania korzystają z niego w układzie `canonical` lub grupami w `header`.
  W trybie `fast` opcja `--state-cache-gb` pozwala zachować cały prefiks na GPU.
  `--prefix-cache on` dotyczy samego szablonu i jest tu niedozwolone, podobnie
  jak `--template-prefix on`, `--batches compact` i `--reread`. Model z samym
  `prefix_bidir` obsługuje tylko tekst.
- **Dual** łączy `two_way` i `prefix_bidir` (także w polu
  `dual.modes.prefix_header.prefix_bidir`). `--dual-reading auto` wybiera `two-way` dla jednego
  pytania, a `prefix` dla kilku. Można wskazać `--dual-reading two-way` lub
  `--dual-reading prefix`. Media lub brak prefiksu stanu wymuszają `two-way`
  nawet przy wyborze `prefix`. Pamięć stanu działa tylko przy odczycie prefiksu.
- Przy **`option_isolation`** każda opcja czyta stan, pytanie i własny blok na tej
  samej pozycji początkowej. Dopiero odpowiedź widzi wszystkie bloki.
  Wymagany jest odczyt jednokierunkowy w formacie 2, tylko tekst, `--mode eager`
  i `--eager-forward basal`, bez SOAM, pamięci stanu, `--prefix-cache on` i `--reread`.
  Osobną funkcją jest uśrednianie kolejności opcji (`--orders 2` lub
  `--order-average K`), które wymaga odpowiedniej kalibracji.

### Cortex i LoopCD

Natywny [`basal serve`](UPSTREAM_3.0.md#sterowanie-varloop) obsługuje liczbę
przebiegów, próg wyjścia i podstawowy LoopCD. Rozpoznaje też opcjonalne
[kontrolery V6 i V7](UPSTREAM_3.0.md#kontrolery-v6-i-v7). Poniższe przykłady dotyczą
serwera Python uruchamianego przez `serve-upstream`.

[Basal Cortex 1.0](https://github.com/rkinas/basal/blob/v3.0.7/docs/INSTALL.md)
wymaga GPU NVIDIA i przyjmuje tekst. Dla Max, Expert, Ultra i wszystkich
wariantów Compact użyj `--mode fast`, dla Cortex Edge użyj `--mode fp8`.
Domyślnie silnik czyta `default_passes` i `default_exit_tau` z `varloop.json`.
Przy dwóch przebiegach osiągnięcie progu pewności po pierwszym pozwala pominąć drugi.

[Max Compact i Expert Compact](https://github.com/rkinas/basal/blob/v3.0.6/docs/RELEASE_NOTES_3_0_6.md)
wymagają BF16. Użyj oryginalnego `CALIBRATION.json` z wybranego checkpointu.
Poniższe polecenia pobierają tę samą rewizję Expert Compact co
[alias Rust](UPSTREAM_3.0.md#max-compact-i-expert-compact) i uruchamiają serwer Python.

```sh
hf download Remek/basal-cortex-1.0-expert-compact --revision 57ee4ce3a55f415017b7ed508f2f0b21018d29de \
  --local-dir ./models/basal-cortex-1.0-expert-compact
BASAL_TOKEN_BUDGET=4096 basal serve-upstream --model ./models/basal-cortex-1.0-expert-compact \
  --mode fast --strict-calibration
```

W Pythonie `BASAL_DEVICE=cuda:1` wybiera drugą widoczną kartę, a
`BASAL_TOKEN_BUDGET` steruje budżetem tokenów. W serwerze Rust kartę
wybiera `--device 1`.

Przykłady dla Cortex Edge i Max

```sh
basal serve-upstream --model ./models/basal-cortex-1.0-edge --mode fp8
basal serve-upstream --model ./models/basal-cortex-1.0-max --mode fast --varloop-passes 1
basal serve-upstream --model ./models/basal-cortex-1.0-max --mode fast \
  --varloop-passes 2 --varloop-exit-tau off
VARLOOP_CD_OUTLIER_THRESH=8.0 VARLOOP_CD_RMS_MATCH=1 \
  basal serve-upstream --model ./models/basal-cortex-1.0-max --mode fast \
    --varloop-contrast-omega 0.10
```

`--varloop-passes 1` ogranicza odczyt do jednego przebiegu. `--varloop-exit-tau`
przyjmuje próg od 0 do 1 lub `off` do wyłączenia sondy. Osobny próg pewności
P1 we wszystkich trzech wariantach Compact może wciąż zakończyć obliczenia wcześniej.
Dodatnia wartość `--varloop-contrast-omega` włącza LoopCD. Silnik wzmacnia
różnicę między stanem końcowym a pierwszym bez kolejnego przebiegu.
W przykładzie zmienne środowiskowe wyłączają z tej korekty wartości
odstające i wyrównują RMS. `--varloop-auto off` wyłącza automatyczne ustawienia
checkpointu. Wyuczone wagi `pass2_lora`, `pass_embed` i kontrolerów V6/V7 nadal
działają. Z adapterem silnik pomija automatyczny próg wczesnego wyjścia.
Po zmianie trybu, precyzji lub adaptera sprawdź ponownie kalibrację.

### MCP i czat

```sh
basal mcp-upstream --url http://127.0.0.1:8000 --timeout 60
basal mcp-upstream --url http://127.0.0.1:8000 --tree tree.jsonl
basal serve-upstream --model ./models/basal-2.0-mini --mode fast --mcp on --mcp-tree tree.jsonl
basal serve-upstream --model ./models/basal-2.0-mini --mode eager \
  --chat sidecar --chat-url http://127.0.0.1:8100 --chat-name chat
```

`mcp-upstream` łączy klienta MCP przez stdio z działającym serwerem HTTP
(`/v1/systemone`, opcjonalnie `--model` i klucz z `BASAL_API_KEY`).
Dla serwera Rust wybierz `--systemone-dialect upstream`.
`serve-upstream --mcp on` udostępnia MCP przez HTTP pod `/mcp`. Oba warianty oferują `decide`
i `decide_many`. Drzewo z `navigate build` dodaje `navigate` i `read_page`.
Parametry wyszukiwania w JSON podaj przez `--navigate` z `--tree` w stdio lub
`--mcp-navigate` z `--mcp-tree` w HTTP.

Eksperymentalny `--chat sidecar` udostępnia `/v1/chat/completions`. W przykładzie
działający serwer czatu obsługuje model o nazwie `chat`. Aby uruchomić własny
proces vLLM, zastąp `--chat-url` i `--chat-name` opcjami `--chat-model ./chat`
i `--chat-python` ze ścieżką do Pythona z vLLM. Tryby z grafami CUDA wymagają
także `--graph-memory-gb`. Nie łącz tego trybu z `--mode fast-exit`,
`--chat-classify on` ani `--think auto`. Opcja `--chat-classify on` obsługuje na
tej samej ścieżce [specjalny format klasyfikacji](https://github.com/rkinas/basal/blob/v3.0.7/docs/API.md).
[`--think auto`](https://github.com/rkinas/basal/blob/v3.0.7/docs/THINKING.md)
dotyczy tylko Basal 2.0 4.5B z wagami `think/`.

## Router i kaskady

Do kaskady modeli załadowanych w jednym procesie Rust użyj
[`basal serve` z sekcją `routing`](ROUTING.md). Klient wybiera alias w `model`
przez `POST /v1/basal` lub `POST /v1/systemone` w dialekcie upstream.
Polityka `review` wymaga progu także na ostatnim poziomie. Poniżej tego
progu zwraca propozycję do oceny przez człowieka. Przy awarii wymaganego
poziomu całe żądanie kończy się błędem.

Poniższe polecenia i reguły dotyczą **routera Python 3.0.7**.
`basal router` kieruje ruch do działających replik HTTP albo uruchamia procesy
Python na wskazanych GPU. Po `--` przekaż opcje `serve-upstream`.
Poniżej każde polecenie uruchamia osobną konfigurację routera.

```sh
basal router --replicas http://127.0.0.1:8001 http://127.0.0.1:8002 --port 8000
basal router --gpus 0,1 --port 8000 -- --model ./models/basal-2.0-mini --mode fast
basal router --replicas http://127.0.0.1:8001 \
  --escalate http://127.0.0.1:8002 --escalate-below 0.8 \
  --escalate http://127.0.0.1:8003 --escalate-below 0.9
basal router --replicas http://127.0.0.1:8003 \
  --blend http://127.0.0.1:8002 --blend http://127.0.0.1:8001 --blend-weights 0.6 0.2 0.2
basal router --replicas http://127.0.0.1:8001 \
  --fallback http://127.0.0.1:8100/v1 --fallback-model chat --fallback-below 0.7
```

- **Kaskada** wysyła dalej tylko pytania, których najwyższe prawdopodobieństwo
  jest poniżej progu danego poziomu. Każde `--escalate` dodaje poziom. Podaj
  jeden próg z przedziału (0, 1] na poziom lub pomiń wszystkie (domyślnie 0,8).
  W przykładzie pytanie przechodzi z portu 8001 na 8002 poniżej 0,8 i dalej
  na 8003, jeśli druga odpowiedź jest poniżej 0,9. Router zachowuje ostatnią
  odpowiedź także przy niskiej pewności. Niedostępny kolejny poziom pozostawia
  poprzednią odpowiedź. Pytania `multi` i `rank` nie przechodzą dalej.
- **`--blend`** uśrednia prawdopodobieństwa zwykłych pytań `choice`, `noul`
  i `score`. Pierwsza waga dotyczy `--replicas`, każda następna kolejnego
  `--blend`. Wynik ma `calibrated: false`. Wyklucza `--escalate` i `--fallback`.
- **`--fallback`** po ostatniej uzyskanej odpowiedzi może przekazać niepewne
  pytanie `choice` do czatu zgodnego z OpenAI. Pomija żądania z mediami oraz
  pytania z `coverage`, `max_error` lub `evidence`. Przy błędzie zachowuje
  odpowiedź Basal. Klucz czatu pobiera z `BASAL_FALLBACK_API_KEY`.
- **`--route cyrillic=http://127.0.0.1:8201`** wybiera pulę według pisma
  dominującego w stanie. `--state-holders on` i `--prefix-affinity on` pomagają
  ponownie trafić do repliki znającej stan lub jego początek.

Kaskada, blend i fallback dotyczą `/v1/basal` i `/v1/systemone`. W tych trybach
router ocenia `ask_if` na końcowych odpowiedziach i odrzuca żądania
z `decision_rule`. Z tymi opcjami lub `--route` wysyłaj JSON, bo router
odrzuca multipart. Używaj zaufanych adresów. Repliki otrzymują treść żądania
i klucz klienta, a czat fallback może otrzymać dokument, pytanie i opcje.
Zobacz [opis routera i serwera](https://github.com/rkinas/basal/blob/v3.0.7/docs/SERVING.md).

## Decyzje, kalibracja i etykiety

[API 3.0.7](https://github.com/rkinas/basal/blob/v3.0.7/docs/QUESTION_TYPES.md)
przyjmuje `choice`, `noul`, `score`, `multi` oraz eksperymentalne `act`, `tool`
i `rank`. Serwer odrzuca typy `classify`, `verify`, `compress`, `extract`
oraz pole `facts` w żądaniu, także z wartością `"off"`. Wartości pochodne
oblicz przed wysłaniem `state`.

Do współpracy z [serwerem Rust](SYSTEM_ONE.md) wybierz `--systemone-dialect upstream`.
Na czas zbierania danych wskaż jedną instancję z jednym modelem. Narzędzia
odczytują pierwszy wpis `GET /v1/models` i wysyłają pytania na `/v1/systemone`.
Nie mieszaj odpowiedzi różnych replik, kalibracji, trybów odczytu ani adapterów.
Klienci przyjmują klucz przez `BASAL_API_KEY`. Używaj go tylko z zaufanym URL.

1. Przygotuj oznaczone żądania JSONL. Każde pytanie ma `gold`, np. klucz opcji,
   `yes` lub `no` albo indeks poziomu. Wspólne `group` chroni przed rozdzieleniem
   powiązanych przykładów między dopasowanie i certyfikację. Dla reguł nadaj
   każdemu schematowi pytania `noul` lub `score` stałe `answer_space`.
   Do dopasowania reguł użyj danych bez mediów, `ask_if` i `depends_on`.

   ```json
   {"id":"t17","group":"g3","state":"Paczka dotarła po terminie.","questions":{"late":{"type":"noul","instructions":"Czy była opóźniona?","answer_space":"late-delivery","gold":"yes"}}}
   ```

2. Zamiast ręcznego tworzenia wejścia do kalibracji można zebrać próbę audytową.
   Uruchom serwer z `--log-decisions decisions.jsonl --log-requests --review-sample 0.1`.
   Log zawiera jawne dane z żądań. Ogranicz do niego dostęp i ustal czas przechowywania.
   W `labels.jsonl` wpisuj np. `{"id":"t17","gold":{"late":"yes"}}`.
   `feedback` łączy po ID żądania lub ID z ciała, odrzuca m.in. powtórzenia,
   multimedia i wpisy poza próbą. Domyślnie wybiera konfigurację ostatniego
   wpisu. Sam skrót żądania w starym logu nie wystarczy do odtworzenia danych.

   ```sh
   basal feedback decisions.jsonl labels.jsonl -o labelled.jsonl --report feedback.json
   ```

3. Do kalibracji uruchom ten sam model z `--no-calibration`, stałym porządkiem
   opcji i bez ponownego odczytu. W przykładzie `--model` podaje też lokalne
   pliki modelu do porównania. Dopasowanie zapisuje temperatury, progi i dane
   o pochodzeniu w JSON. Oceń raport przed użyciem progów. Dla różnych układów
   modelu dual wykonaj osobne dopasowania.

   ```sh
   url=http://127.0.0.1:8000
   basal calibrate labelled.jsonl --url "$url" --model ./models/basal-2.0-mini \
     --targets 0.01,0.05 --conformal 0.9 --out CALIBRATION.custom.json
   ```

4. Uruchom docelowy serwer ponownie z `--calibration CALIBRATION.custom.json`.
   Reguły dopasuj na jego końcowych prawdopodobieństwach, z wyłączonym `think`.
   Plik `basal.decision_rules/1` wiąże reguły z sygnaturą inferencji serwera,
   schematem pytania i warunkami odczytu. Podaj go przez `--decision-rules RULES.json`
   i wybierz regułę w pytaniu, np. `"decision_rule":"late-delivery"`.
   W 3.0.7 sygnatura uwzględnia również `edge_threads`. Po zmianie backendu
   sprawdź kalibrację i dopasuj reguły ponownie.

   ```sh
   basal fit-decisions fit rules-input.jsonl --url "$url" --out RULES.json --report fit.json
   basal fit-decisions evaluate RULES.json new.jsonl --url "$url" --report evaluation.json
   ```

Zobacz [opis kalibracji](https://github.com/rkinas/basal/blob/v3.0.7/docs/CALIBRATION.md)
i [reguł](https://github.com/rkinas/basal/blob/v3.0.7/docs/DECISION_RULES.md).
Dla obu narzędzi `--save-rows` zachowuje odczyty do późniejszego dopasowania
przez `--from-rows`. Każde używa własnego formatu.

## Przetwarzanie JSONL i diagnostyka

```sh
url=http://127.0.0.1:8000
basal run --input requests.jsonl --output answers.jsonl --url "$url/v1/systemone"
basal loadtest --url "$url/v1/systemone" --synthetic 1500 --concurrency 16
basal selfcheck --url "$url" --reference ref.json
basal bench-upstream --model ./models/basal-2.0-mini --modes eager-fp32 fast --lat-n 39
basal agree --model ./models/basal-2.0-mini --backends eager fast
basal viz --model ./models/basal-2.0-mini --port 8080
```

- `run` wysyła żądania z `state` i `questions` lub proste wpisy z `state`,
  `question`, `options` i opcjonalnym `gold`. Wyniki lub błędy są w kolejności
  wejścia. Przerwaną pracę wznawia z `.part`. Po ukończeniu zastępuje plik
  wynikowy. To klient HTTP niezależny od magazynu [Batches](BATCHES.md).
- `loadtest` mierzy opóźnienia i przepustowość. `--determinism N` porównuje
  prawdopodobieństwa bez obciążenia i pod obciążeniem. `selfcheck` wymaga
  zgodnego modelu bez kalibracji oraz pliku referencyjnego. Zwraca kod 1,
  gdy zgodność poza bliskimi remisami jest poniżej `--gate` (domyślnie 0,98).
- `bench-upstream` mierzy opóźnienie i przepustowość bez serwera Basal oraz
  zgodność wyborów z pierwszym trybem na liście `--modes`. Używa przykładów
  z pakietu albo plików `--questions` w formacie JSONL (`state`, `question`,
  `options`, opcjonalny indeks `gold`). Potrzeba co najmniej sześciu przykładów
  pasujących do modelu. `--out` zapisuje JSON. Osobne tryby
  `--identity` i `--order-check` sprawdzają odpowiednio zgodność obliczeń
  na CUDA oraz wpływ kolejności opcji. Każdy ma własne `--help`.
- `agree` porównuje backendy upstreamu z referencją, domyślnie `eager-fp32`.
  Dla modeli z `prefix_bidir` (w tym dual), układem `header` lub izolacją opcji
  użyj `selfcheck`. `agree` i zwykły pomiar `bench-upstream` odrzucają te modele.
  [Natywne porównania](BENCHMARKS.md) wykonują `export` i `compare`.
- `viz` ładuje własny model i pokazuje lokalnie prompty, odczyty warstw
  i decyzje. Pole `"trace":true` żądania HTTP zwraca opis decyzji dla każdego
  pytania. Dla `rank` wypełnione są `action` i `reason`, a pozostałe pola
  opisu mają wartość `null`.

## Wyszukiwanie w dokumentach

```sh
url=http://127.0.0.1:8000
basal navigate build ./documents ./manual.pdf -o tree.jsonl --group-dirs
basal navigate search tree.jsonl 'Jak zgłosić zwrot?' --url "$url" --json
basal navigate calibrate tree.jsonl queries.jsonl -o cutoff.json --url "$url"
basal navigate search tree.jsonl 'Jak zgłosić zwrot?' --levels @cutoff.json --url "$url"
```

`build` lokalnie tworzy drzewo węzłów JSONL (`id`, `parent`, `kind`, `text`)
z Markdown, HTML, tekstu, PDF lub JSONL (np. `{"title":"Zwroty","text":"…"}`).
`--clusters K` grupuje strony tematycznie. Czytnik PDF działa w osobnym
procesie `python -I` tego samego środowiska. Domyślne limity to 100 MB,
2000 stron i 300 s na plik (`--pdf-max-mb`, `--pdf-max-pages`, `--pdf-seconds`).
Skany wymagają wcześniejszego OCR. Zaszyfrowany plik musi otworzyć się bez hasła.

`search` korzysta z pytań `rank` serwera. Do serwera trafia treść zapytania
i kandydatów. `calibrate` dobiera progi przeszukiwania na podstawie JSONL
z polem `query` lub `turns` oraz listą poprawnych `pages` lub `passages`.
Zobacz [formaty i limity](https://github.com/rkinas/basal/blob/v3.0.7/docs/NAVIGATE.md).

## Przygotowanie i konwersja modeli

Poniższe operacje wykonuj na zaufanych wejściach. Wybierz nowe katalogi i pliki
wynikowe, zapewnij miejsce na kopie wag i ponownie zweryfikuj kalibrację.

```sh
basal attach ./chat --out ./attached
basal finetune labelled.jsonl --model ./attached --out ./tuned
basal fuse-adapter --model ./base --adapter ./lora --out ./merged
basal interpolate ./old ./new --alpha 0.25 0.5 --out ./mix
basal fold-temperature --model ./base --type choice --out ./folded
basal export-gguf ./base ./base.gguf --outtype f16 --llama-cpp ./llama.cpp
basal export-gguf ./base ./fixed.gguf --gguf ./stock.gguf
```

- `attach` łączy pliki modelu czatu przez dowiązania i dodaje metadane odczytu.
  Zachowaj źródło. `finetune` zapisuje scalony checkpoint, adapter w `lora/`
  oraz `heldout.jsonl` do kalibracji na przykładach poza treningiem.
- `fuse-adapter` scala LoRA PEFT lub mlx-lm z wagami safetensors na CPU.
  `interpolate` miesza zgodne, nieskwantyzowane checkpointy, tworząc np.
  `mix-a0.25` i `mix-a0.5`. `fold-temperature` przenosi jedną temperaturę do
  wag i przelicza pozostałe. Użyj kopii kalibracji z katalogu wynikowego.
  Przy wielu porządkach opcji wynik uśrednienia może się zmienić.
- `export-gguf` uruchamia zaufany lokalny konwerter llama.cpp i koryguje
  tokenizację. Z `--gguf` poprawia już istniejący plik. Do konwersji doinstaluj
  `'numpy~=2.2.6'`, `'sentencepiece>=0.1.98,<0.3.0'` i `'protobuf>=4.21,<5'`
  według [instrukcji GGUF](https://github.com/rkinas/basal/blob/v3.0.7/docs/GGUF.md).
  GGUF nie odwzorowuje pętli Cortex. Wymuszenie `--one-way` dla modelu
  dwukierunkowego zmienia sposób odczytu.
