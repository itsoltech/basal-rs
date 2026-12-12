# Opcjonalne narzędzia Basal 3.0.5

`basal serve` nadal uruchamia [silnik Rust](UPSTREAM_3.0.md). Nie wymaga Pythona.
`basal serve-upstream` uruchamia [basal-engine 3.0.5](https://github.com/rkinas/basal/tree/88d443447eb8bdf759ba9cd68100082a95e9db10)
z jego własnymi ustawieniami modelu, HTTP, bezpieczeństwa i kolejkowania.
Żaden z serwerów nie przełącza się automatycznie na drugi. Konfiguracja YAML,
konta i magazyn zadań serwera Rust nie konfigurują procesu Python.

## Instalacja przed uruchomieniem

Użyj osobnego środowiska. Pakiet `basal` 2.x zajmował ten sam katalog co
`basal-engine`. Wskaż bezwzględną ścieżkę do zaufanego interpretera w tym
środowisku. Przykład zakłada Linuksa, kartę NVIDIA i sterownik zgodny z CUDA 12.8.

```sh
uv venv --python 3.12 "$HOME/basal-305"
export BASAL_PYTHON="$HOME/basal-305/bin/python"
uv pip install --python "$BASAL_PYTHON" torch==2.11.0 torchvision==0.26.0 \
  --index-url https://download.pytorch.org/whl/cu128
uv pip install --python "$BASAL_PYTHON" 'basal-sdk==3.0.5' \
  'basal-engine[fp8,media,finetune,gguf-export,navigate,pdf]==3.0.5'
uv pip check --python "$BASAL_PYTHON"
basal navigate build --help
```

Wybierz potrzebne dodatki w nawiasie. Do narzędzi HTTP wystarczy
`basal-engine==3.0.5` z zależnościami, w tym Torch (na CPU wybierz indeks
`https://download.pytorch.org/whl/cpu`). Pakiet przypina `basal-sdk==3.0.5`
i `transformers==5.17.0`. Zapisz zestaw wersji także dla zależności pośrednich
przez `uv pip freeze --python "$BASAL_PYTHON" > basal-305-requirements.txt`.
W nowym środowisku na takiej samej platformie zainstaluj najpierw te same
wersje Torch i torchvision z tego samego indeksu, a potem resztę przez
`uv pip install --python "$BASAL_PYTHON" -r basal-305-requirements.txt`.

| Dodatek lub pakiet | Zastosowanie i warunki |
|---|---|
| `fp8`, `nvfp4` | TorchAO 0.18.0. FP8 wymaga NVIDIA SM 8.9 lub nowszej, NVFP4 wymaga Blackwell. Kompilowane tryby CUDA, w tym `fast`, potrzebują kompilatora C i nagłówków systemowych. |
| `media` | Obrazy i audio w Omni z `--media on`. Dopasuj torchvision do wersji i kompilacji Torch. Dla Qwen3.5 w trybie `fast` doinstaluj `flash-linear-attention==0.5.2`. |
| `finetune` | Trening LoRA z PEFT. Zaplanuj miejsce na model wynikowy i adapter. |
| `gguf-export`, `gguf` | Pierwszy służy do eksportu. Drugi instaluje llama-cpp-python do inferencji w trybie `gguf`. |
| `navigate`, `pdf` | Klasteryzacja stron przez scikit-learn oraz czytanie PDF przez pypdf 6.21.2. |
| `mlx`, `vllm`, `tpu`, `mcp` | Odpowiednio Apple Silicon z natywnym Pythonem 3.11+, vLLM z własnym zestawem zależności Torch, eksperymentalny TPU na Linuksie z Pythonem 3.12+ i MCP upstream. Zobacz [instalację dla danej platformy](https://github.com/rkinas/basal/blob/v3.0.5/docs/INSTALL.md). |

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
z pakietu. Ta sama zasada dotyczy innych poleceń z tej strony. W pomocy upstreamu
`basal-NAME` odpowiada `basal NAME` z dwoma wyjątkami.

| Program Python | Wywołanie w CLI | Odrębne polecenie Rust |
|---|---|---|
| `basal-serve` | `basal serve-upstream` | `basal serve` uruchamia natywny serwer |
| `basal-prepare` | `basal prepare-upstream` | `basal prepare` pokazuje prompty, tokeny i wiersze żądania bez GPU, również z `--upstream` |

Opcje Rust podaj przed nazwą polecenia. Po nazwie zachowaj składnię upstreamu,
łącznie z separatorem `--` routera. CLI wywołuje interpreter z `-I` bez powłoki,
sprawdza wersje dystrybucji i importowanych modułów `basal` i `basal_sdk`,
po czym uruchamia punkt wejścia zainstalowanego pakietu. Proces dziedziczy
katalog roboczy, stdin, stdout i stderr. Na Linuksie i macOS zastępuje proces
CLI, więc Ctrl-C, pozostałe sygnały i kod zakończenia obsługuje program upstreamu.
Używaj zaufanego środowiska, kodu konwertera i plików modeli. Izolacja importów
Pythona nie ogranicza dostępu do plików.

## Serwowanie i router

Poniższe przykłady to osobne uruchomienia. Jawne `--mode` pozwala kontrolować
wybór trybu. Bez tej opcji obowiązuje automatyczny dobór przez upstream.

```sh
basal serve-upstream --model ./models/basal-3.0-mini --mode fast \
  --llama-graph on --template-prefix off --port 8000
basal serve-upstream --model ./models/basal-cortex-1.0-edge --mode fp8
basal serve-upstream --model ./models/basal-cortex-1.0-max --mode fast \
  --varloop-passes 2 --varloop-contrast-omega 0.10
basal serve-upstream --model ./models/dual --mode fast --dual-reading prefix
basal serve-upstream --model ./models/basal-2.0-mini --mode eager --adapter ./lora
basal serve-upstream --model ./models/basal-2.0-mini --mode fast --reread 0.7
basal prepare-upstream --model ./models/basal-2.0-mini --mode fast --out ./prepared
basal serve-upstream --model ./models/basal-2.0-mini --mode fast --prepared ./prepared
```

- Dla Basal 3.0 na CUDA włącz `--llama-graph on`, dla Mini wyłącz też prefiks
  szablonu. `--mode fp8` obsługuje m.in. odpowiednie wagi ModelOpt i Cortex Edge.
  Wyniki i certyfikowane progi zależą od precyzji oraz ustawień modelu.
- W Cortex `--varloop-auto auto` korzysta z ustawień checkpointu, w tym V6/V7.
  `--varloop-auto off` wyłącza automatyczne ustawienia, wyuczone wagi nadal działają.
  `--varloop-exit-tau off` wymusza wszystkie przebiegi. Dodatnia wartość
  `--varloop-contrast-omega` włącza LoopCD.
- Model z `two_way` i `prefix_bidir` w `basal.json` obsługuje `--dual-reading auto`,
  `two-way` lub `prefix`. W trybie automatycznym kilka pytań może współdzielić
  dwukierunkowy prefiks. Media lub pusty stan wymuszają odczyt dwukierunkowy
  całego promptu. `--reread` ponawia odczyt niepewnych odpowiedzi na kompatybilnych
  modelach jednokierunkowych.
- `prepare-upstream` kompiluje grafy na GPU CUDA dla określonej konfiguracji.
  Użyj tych samych opcji przy serwowaniu. Katalog zawiera kod wykonywalny, więc
  korzystaj wyłącznie z zaufanych artefaktów. `--prepared off` wyłącza ich ładowanie.

`router` może kierować ruch do istniejących replik HTTP albo uruchomić własne
procesy Python na wskazanych GPU. Po `--` przekaż opcje `serve-upstream`.
Ustawienia `--blend`, `--escalate`, `--route` i `--fallback` mogą zmienić model
odpowiadający na żądanie lub ujawnić treść innemu serwerowi.

```sh
basal router --replicas http://127.0.0.1:8001 http://127.0.0.1:8002 --port 8000
basal router --gpus 0,1 --port 8000 -- --model ./models/basal-2.0-mini --mode fast
```

## Decyzje, kalibracja i etykiety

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
   Po zmianie backendu sprawdź kalibrację i dopasuj reguły ponownie.

   ```sh
   basal fit-decisions fit rules-input.jsonl --url "$url" --out RULES.json --report fit.json
   basal fit-decisions evaluate RULES.json new.jsonl --url "$url" --report evaluation.json
   ```

Zobacz [opis kalibracji](https://github.com/rkinas/basal/blob/v3.0.5/docs/CALIBRATION.md)
i [reguł](https://github.com/rkinas/basal/blob/v3.0.5/docs/DECISION_RULES.md).
Dla obu narzędzi `--save-rows` zachowuje odczyty do późniejszego dopasowania
przez `--from-rows`. Każde używa własnego formatu.

## Przetwarzanie JSONL i diagnostyka

```sh
url=http://127.0.0.1:8000
basal run --input requests.jsonl --output answers.jsonl --url "$url/v1/systemone"
basal loadtest --url "$url/v1/systemone" --synthetic 1500 --concurrency 16
basal selfcheck --url "$url" --reference ref.json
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
- `agree` porównuje backendy upstreamu z referencją, domyślnie `eager-fp32`.
  [Natywne porównania](BENCHMARKS.md) wykonują `export` i `compare`.
  `viz` ładuje własny model i pokazuje lokalnie prompty, odczyty warstw
  i decyzje. Pole `"trace":true` żądania HTTP daje uzasadnienie decyzji bez tego UI.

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
Zobacz [formaty i limity](https://github.com/rkinas/basal/blob/v3.0.5/docs/NAVIGATE.md).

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
  według [instrukcji GGUF](https://github.com/rkinas/basal/blob/v3.0.5/docs/GGUF.md).
  GGUF nie odwzorowuje pętli Cortex. Wymuszenie `--one-way` dla modelu
  dwukierunkowego zmienia sposób odczytu.
