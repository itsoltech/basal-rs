<p align="center">
  <img src="docs/assets/basal-rs-banner.svg" alt="basal-rs: silnik inferencji w Rust zespołu IT SOL. Modele Basal: Remek Kinas. Backend CUDA i Metal." width="100%">
</p>

<h1 align="center">basal-rs</h1>

<p align="center">
  <strong>Silnik inferencji w Rust dla modeli Basal autorstwa Remka Kinasa.</strong>
</p>

<p align="center">
  <a href="https://github.com/itsoltech/basal-rs/actions/workflows/lint.yml"><img src="https://github.com/itsoltech/basal-rs/actions/workflows/lint.yml/badge.svg" alt="Formatowanie i Clippy"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-818cf8?style=flat-square" alt="Licencja Apache-2.0"></a>
  <a href="#budowanie"><img src="https://img.shields.io/badge/backend-CUDA-76b900?style=flat-square" alt="Backend CUDA"></a>
  <a href="#budowanie"><img src="https://img.shields.io/badge/backend-Metal-a7b4c8?style=flat-square" alt="Backend Metal"></a>
  <a href="docs/INTEL.md"><img src="https://img.shields.io/badge/backend-Intel_Arc-0071c5?style=flat-square" alt="Backend Intel Arc"></a>
</p>

<p align="center">
  <a href="#instalacja">Instalacja</a> ·
  <a href="#wyniki">Wyniki</a> ·
  <a href="#serwer">API</a> ·
  <a href="#dokumentacja">Dokumentacja</a> ·
  <a href="https://github.com/rkinas/basal">Basal upstream</a>
</p>

[Basal](https://github.com/rkinas/basal) — modele, ich trening, wagi i protokół
decyzyjny — jest dziełem **Remka Kinasa**, rozwijanym na bazie modeli Bielik, Gemma i Qwen.
Zdolności decyzyjne i jakość odpowiedzi pochodzą z tych modeli.

**Nasz wkład to silnik inferencji i serwer w Rust**, rozwijane przez
[IT SOL](https://github.com/itsoltech): wykonanie obliczeń na GPU, optymalizacja
pakowania żądań, kernele i harmonogram serwera. Backend CUDA (NVIDIA,
sprawdzony na RTX 6000 Ada), Metal (Apple Silicon, sprawdzony na M1 Pro i M2 Max)
oraz [Intel Arc przez Vulkan](docs/INTEL.md) (Linux; pomiary wyłącznie na zintegrowanym
Arc Meteor Lake). Inne karty Arc nie mają jeszcze potwierdzonej poprawności;
[sprawdzony sprzęt i zakres weryfikacji](docs/INTEL.md#sprawdzony-sprzęt-i-zakres-weryfikacji)
opisujemy osobno.
Serwer obsługuje **TypeSafe System One**, [natywne API Basala 3.0.7](docs/SYSTEM_ONE.md#v1basal),
[OpenAI Decisions](docs/OPENAI_DECISIONS.md) oraz [Gemini Decisions](docs/GEMINI_DECISIONS.md).
Atrybucję portowanych elementów Basala i modeli bazowych zawiera [NOTICE](NOTICE).

Rozwijamy ten silnik, by ułatwiać korzystanie z polskich modeli na NVIDIA,
Apple Silicon i Intel Arc oraz wspierać rozwój polskiego AI.

Runtime odtwarza protokół decyzyjny upstream: ten sam prompt, te same
token IDs, skonfigurowane porządki opcji, uśrednienie i kalibracja dla wybranego modelu i trybu.
Różni się sposobem wykonania: pakowaniem promptów w drzewo wspólnych
prefiksów, własnymi kernelami i harmonogramem serwera. Zgodność decyzji
z referencją FP32 oraz różnice numeryczne opisują [pomiary poniżej](#wyniki).

> „Nie będę implementował swojej wersji – Wasza/Twoja jest bardzo dobra i wskażę
> na nią w swoim repo jeśli pozwolicie. Bardzo dobrze zrobione.”
>
> — **Remek Kinas**, autor Basala, po przeglądzie silnika basal-rs.
> [Wpis na X](https://x.com/KinasRemek/status/2107539877839384742)

## Instalacja

```sh
# macOS, Apple Silicon
brew install itsoltech/tap/basal-rs

# Linux x86_64 z kartą NVIDIA (pobiera też biblioteki CUDA; z hosta potrzebny tylko sterownik),
# także macOS bez Homebrew
curl -fsSL https://raw.githubusercontent.com/itsoltech/basal-rs/main/install.sh | sh

basal doctor                # co jest na maszynie, czego brakuje i jak to naprawić
basal serve                 # http://127.0.0.1:8000; przy pierwszym starcie pobiera basal-2.0-4.5B
basal serve --model mini    # inny model: mini, 4.5B, max, owner/nazwa@rewizja albo katalog
```

Plik konfiguracji jest opcjonalny: `basal serve` czyta `basal-serve.yml` z
bieżącego katalogu (`basal init` go zapisuje) albo plik z `--config`.
Aktualizacja: `basal update` (albo
`brew upgrade`), usunięcie wszystkiego: `basal uninstall --models`. Obraz
Docker: [niżej](#uruchomienie-w-dockerze). Wymagania, ścieżki i szczegóły:
[docs/INSTALL.md](docs/INSTALL.md).

## Co wnosi silnik basal-rs

- **Wspólny stan liczony raz** — drzewo prefiksów współdzieli obliczenia między pytaniami i żądaniami w partii.
- **Trzy backendy GPU** — własne kernele CUDA, Metal i Intel Vulkan, bez środowiska Pythona w runtime.
- **Kilka modeli w jednym procesie** — wybór modelu w żądaniu i odczyt jego możliwości przez `GET /v1/capabilities`.
- **Jawne pomiary** — porównania z upstream FP32, opóźnienia i przepustowość wraz z danymi w [reports/](reports/README.md).

## Decyzje i SDK dla Basala 3.0.7

Wyślij stan i nazwane pytania do `POST /v1/basal`. Możesz wybrać jedną
odpowiedź (`choice`), oszacować P(tak) (`noul`), ocenić na skali (`score`)
lub wskazać wiele etykiet (`multi`). Eksperymentalne typy pozwalają wybrać
akcję według kosztu (`act`), narzędzie (`tool`) albo uporządkować kandydatów
(`rank`). Dostępność opcji i limity sprawdzisz przez `GET /v1/capabilities`
dla domyślnego modelu lub z parametrem `?model=` dla nazwy z `GET /v1/models`.

Przykład dla lokalnego serwera po `basal serve`

```sh
curl --fail-with-body http://127.0.0.1:8000/v1/basal -H 'Content-Type: application/json' -d '{
  "state": "Chcę zwrócić telefon. Ekran jest pęknięty.",
  "questions": {
    "zwrot": {"type": "noul", "instructions": "Czy klient chce zwrócić produkt?"},
    "powod": {"type": "choice", "instructions": "Dlaczego klient chce zwrotu?",
              "criteria": {"wada": "Uszkodzenie", "inne": "Inny powód"},
              "ask_if": {"zwrot": ["yes"]}}
  },
  "trace": true
}'
```

- `ask_if` warunkuje odpowiedź, a `depends_on` deklaruje zależności. Przy
  `errors: "per_question"` sprawdź `usage.errors` także po HTTP 200.
  Pominięte pytania mają wynik `null` i trafiają do `usage.skipped`.
- `trace: true` dodaje uzasadnienia decyzji. Dla `choice`, `noul` i `score`
  parametr `coverage` zwraca zbiór odpowiedzi, a `max_error` pozwala wstrzymać
  automatyczną decyzję. Tekstowe `noul` i `score` obsługują też `decision_rule`.
- W [Omni](docs/OMNI.md) z włączoną obsługą mediów można przesłać obrazy
  lub audio zależnie od modelu. W żądaniu online dołącz pliki jako części
  `media` obok części `request` z JSON-em.

[Cztery SDK](docs/SDK.md#api-307) obsługują natywne decyzje, odczyt możliwości
modelu, przesyłanie plików oraz Batch/Files API. Wersje źródłowe dla
[OpenAPI 0.6.0](contracts/basal/openapi.json) to **0.8.0** dla
[Pythona](sdk/python/README.md), [TypeScriptu/JavaScriptu](sdk/typescript/README.md)
i [C#](sdk/csharp/README.md) oraz **0.9.0** dla [Rusta](sdk/rust/README.md).
Wydania w rejestrach mogą pojawić się później.

**Przy migracji z wcześniejszych wersji** usuń pole `facts` z żądań. Przenieś
wywołania wycofanych typów `classify`, `verify`, `compress` i `extract` na
[podstawowe pytania i logikę aplikacji](docs/TASKS.md). Zaktualizuj też
wejścia JSONL. [Batch API](docs/BATCHES.md#zmiana-wersji-planera) nadal używa `basal-planner.8`.

## Modele

| Model | Status |
|---|---|
| Basal 3.0 Mini i Max | Bielik z odczytem dwukierunkowym. [Wybór modelu i kalibracja](docs/UPSTREAM_3.0.md) |
| Basal Omni 2.0 Nano, Mini Preview, Mini i Max | Gemma 4 i Unified z odczytem dwukierunkowym. [Konfiguracja](docs/UPSTREAM_3.0.md) |
| Basal Cortex 1.0 Max, Edge, Expert, Expert Edge, Ultra, Ultra Edge i Ultra Compact | [VarLoop z 1–4 przebiegami i LoopCD](docs/UPSTREAM_3.0.md#sterowanie-varloop), eksperci MoE i wagi U1. [Wymagania i ograniczenia](docs/UPSTREAM_3.0.md) |
| Basal Cortex 1.0 Max Compact i Expert Compact | [Uruchomienie](docs/UPSTREAM_3.0.md#max-compact-i-expert-compact) na jednym GPU z BF16 (CUDA lub Metal). Tylko tekst. Porównania z upstream BF16 dla [Max](reports/upstream-306-2026-12-14/README.md) i [Expert](reports/compact-numerics-2026-12-14/README.md). |
| `Remek/basal-omni-pico` (0.8B), alias `pico` | tekstowy Qwen3.5; CUDA RTX 4060: decyzje zgodne z upstream FP32 w zbadanych zestawach; [Metal M1 Pro, 56/56 zgodnych decyzji w FP32](reports/metal-m1-pr44-2026-12-21/README.md); [użycie i ograniczenia](docs/PICO.md), [zgodność](reports/pico-rtx4060-2026-10-26/README.md), [wydajność v2 i różnice BF16](reports/pico-speed-rtx4060-2026-10-26/README.md), [C1 5k w v3](reports/pico-long-c1-rtx4060-2026-10-26/README.md) |
| `Remek/basal-1.5-max` (11B), rewizja `be1b5ee7` | CUDA, Metal ([M2 Max](reports/metal-m2-max-1.5/README.md), [M1 Pro](reports/metal-m1-pro-1.5/README.md)) |
| `Remek/basal-1.5-4.5B`, rewizja `784a683b` | CUDA ([zgodność](reports/compat-1.5-small/README.md), [wydajność](reports/perf-1.5-small/README.md)), Metal ([M2 Max](reports/metal-m2-max-1.5/README.md), [M1 Pro](reports/metal-m1-pro-1.5/README.md)) |
| `Remek/basal-1.5-mini` (1.5B), rewizja `1978d070` | CUDA ([zgodność](reports/compat-1.5-small/README.md), [wydajność](reports/perf-1.5-small/README.md)), Metal ([M2 Max](reports/metal-m2-max-1.5/README.md), [M1 Pro](reports/metal-m1-pro-1.5/README.md)) |
| `Remek/basal-1.0-4.5B`, rewizja `b9528804` | CUDA, Metal ([M1 Pro](reports/metal-m1-pro/README.md)) |
| basal-2.0 mini / 4.5B / max, podstawowe BF16 | format 2, CUDA H100 i Metal M2 Max; Intel mini/4.5B, max niepotwierdzony; [wyniki i ograniczenia](reports/upstream-2.0-final-2026-10-14/README.md); [kontrakt i aliasy](docs/UPSTREAM_2.0.md) |
| basal-omni mini / max, podstawowe BF16 | natywne Gemma 4 / Unified, CUDA i Metal; [realne media, kontekst i wydajność](reports/upstream-2.0-final-2026-10-14/README.md); [obraz i audio](docs/OMNI.md) |

[Pico v4 na RTX 4060](reports/pico-parallel-rtx4060-2026-10-26/README.md):
C1/5080 tokenów 536,42 ms wobec 553,58 ms eager upstream w ABBA.

Aliasy `omni-1.1-max` i `omni-ultra` pozostają dostępne. [Raport upstream 2.1](reports/upstream-2.1-2026-10-17/README.md)
opisuje pomiary tych modeli, porównania z FP32 i wywołania czterech SDK dla ówczesnego API.

Modele format 2 mają natywny odczyt 2–255 opcji oraz typ `tool`.
Domyślnie serwujemy `basal-2.0-4.5B`. Aliasy `mini`, `4.5B` i `max` nadal wskazują modele basal-1.5.
Instalacje i usługi bez pliku konfiguracji oraz bez `--model` przechodzą na nowy model.
Pierwszy start pobiera około 9.1 GB wag, jeśli nie ma ich w cache.
Aby zachować basal-1.5, użyj `basal serve --model 4.5B` lub `basal init --model 4.5B`.
Jawna konfiguracja zachowuje swój wybór modeli.

W formacie 1 natywne `choice` przyjmuje 2–10 opcji. TypeSafe System One
obsługuje też 11–255 opcji przybliżoną strategią grupową. W basal-1.5
można dodatkowo poprosić o fragmenty stanu uzasadniające odpowiedź (`evidence`).
Strategia dla ponad 10 opcji jest rozszerzeniem runtime'u, ocenianym osobno od
zgodności z upstream: na zbiorach intencji z 59–150 opcjami basal-1.5-max
odpowiada poprawnie na 156, 182 i 157 z 200 pytań, TypeSafe jev na 159, 185 i
159 ([pomiar](reports/choice-sets/README.md)).

### Omni 2.0 Nano i Mini z Basala 3.0.7

Remek Kinas dodał do Basala [bibliotekę Edge i obsługę tabel w pamięci hosta](https://github.com/rkinas/basal/blob/v3.0.7/docs/EDGE.md).
W serwerze Rust możesz wybrać jedną z dwóch ścieżek dla tekstu. Obie
działają bez Pythona. Przykłady dotyczą [bieżących źródeł](#budowanie).

- Dla GGUF [pobierz i sprawdź bibliotekę Edge oraz wagi](docs/EDGE.md),
  ustaw `BASAL_EDGE_LIB` na bezwzględną ścieżkę biblioteki i uruchom
  `basal serve --model omni-2.0-nano --mode edge --gguf basal-omni-2.0-nano-edge-Q8.gguf`.
  Alias pobiera tylko metadane. [Cortex Edge](docs/U1.md) to inna rodzina modeli.
- Dla safetensors na RTX 4060 lub RTX 6000 Ada wystarczy
  `basal serve --model omni-2.0-nano` albo `basal serve --model omni-2.0-mini`.
  Serwer sam dobiera [profil do krótkich tekstów i długich dokumentów](docs/EDGE.md#profil-dla-długich-dokumentów),
  precyzję i położenie tabel. Mini na RTX 4060 używa W8A16 z osobną
  kalibracją, a na RTX 6000 Ada zachowuje gęste wagi BF16. Przy zmianie
  wersji sprawdź reguły i progi na własnych danych.

## Wyniki

Porównujemy wykonanie tych samych modeli Basal przez dwa silniki inferencji.
Poniższe wyniki opisują wydajność runtime'u i zgodność z upstream;
zdolności modeli do podejmowania decyzji są zasługą ich autora.

[Porównanie Omni v5 z v4 i Basalem 3.0.7](reports/omni-five-2026-12-20/README.md)
obejmuje Nano i Mini na RTX 4060 i RTX 6000 Ada, dokumenty do 131 072 tokenów,
zgodność decyzji z FP32 i koszt powtórzeń przy progu 90%.
Te pomiary nie obejmują integracji Edge, tabel na hoście ani W8A16.

W [pomiarach 13 modeli dla upstream 3.0.5](reports/upstream-305-2026-12-12/README.md)
na CUDA uzyskaliśmy 78/78 zgodnych decyzji w podstawowej próbie po sześć
pytań na model. Raport opisuje też zmianę decyzji Nano w BF16 na RTX 4060
i wyższe p95 dla Cortex Max przy jednym kliencie. Wyniki dotyczą wersji
i konfiguracji wskazanych w raporcie.

### Zgodność z upstream FP32

900 pytań z dziewięciu publicznych zbiorów (polskie i angielskie; choice,
noul, score) wobec forwardu FP32 upstream v1.5.0: liczba tych samych decyzji
([pomiar](reports/decision-sets/README.md)).

| Model, karta | basal-rs f16 (domyślny) | basal-rs f32 | upstream BF16 (`fast`) |
|---|---:|---:|---:|
| basal-1.5-max, A100 | 900/900 | 900/900 | 896/900 |
| basal-1.5-4.5B, RTX 6000 Ada | 899/900 | 900/900 | 890/900 |
| basal-1.5-4.5B, A100 | 899/900 | 900/900 | ¹ |
| basal-1.5-mini, RTX 6000 Ada | 899/900 | 900/900 | 896/900 |
| basal-1.5-mini, A100 | 900/900 | 900/900 | ¹ |

Jedyne różnice basal-rs f16 to remisy w FP32 (np. 0,503 / 0,497); trafność
wobec etykiet jest taka sama jak w FP32. ¹ Upstream BF16 dla 4.5B i mini
mierzony tylko na RTX 6000 Ada.

### Wydajność na kartach NVIDIA — basal-2.0

Domyślny `basal-2.0-4.5B`, HTTP przy 32 klientach: żądania/s,
upstream v2.0.0 `fast` BF16 / basal-rs FP16, z tych samych checkpointów BF16.
Oba silniki na tej samej maszynie; mediana trzech powtórzeń po odrzuceniu pierwszego.

| Karta | upstream / basal-rs |
|---|---:|
| H100 PCIe | 135,5 / 228,6 |
| A100-SXM4-80GB | 83,4 / 146,6 |
| L40S | 66,8 / 122,8 |
| RTX 6000 Ada Generation | 34,5 / 87,9 |
| RTX A6000 | 36,6 / 69,2 |

[Pełne wyniki](docs/PERFORMANCE.md) obejmują
mini/4.5B/max, 1/8/32 klientów, zakres powtórzeń i opóźnienia. [Raport](reports/perf-basal2-fivegpu-2026-10-14/README.md)
podaje zgodność z FP32 na małym zestawie 49 argmax i 41 odpowiedzi API,
słabsze przypadki wydajności, nieudane starty upstream oraz błędy ruchu mieszanego.
Pomiary historyczne 1.5 pozostają poniżej; warunki obu kampanii różnią się.

### Wydajność na kartach NVIDIA — basal-1.5

Ta sama metodyka na pięciu wynajętych kartach z fabrycznym limitem mocy,
upstream v1.5.0 `fast` na tej samej karcie
([pomiar](reports/perf-gpus/README.md), wszystkie środowiska i
konfiguracje: [docs/PERFORMANCE.md](docs/PERFORMANCE.md)). basal-1.5-max:

| Karta | Pojedyncza decyzja, mediana: upstream / basal-rs | HTTP, 1 klient, p50 / p99 | HTTP, 32 klientów: żądania/s | HTTP, 32 klientów, p50 / p99 basal-rs | Energia na decyzję |
|---|---:|---:|---:|---:|---:|
| H100 80 GB | 14,5 / 17,5 ms | 18 / 21 – 19 / 26 ms | 56 / 85 | 366 / 404 ms | 12,4 / 8,0 J |
| A100 80 GB | 39,9 / 30,3 ms | 45 / 47 – 36 / 44 ms | 24 / 41 | 778 / 838 ms | 16,8 / 9,6 J |
| L40S | 43,7 / 42,3 ms | 52 / 62 – 46 / 52 ms | 18 / 36 | 886 / 935 ms | 19,7 / 9,6 J |
| RTX 6000 Ada | 66,2 / 43,5 ms | 88 / 103 – 53 / 69 ms | 10 / 27 | 1172 / 1244 ms | 29,4 / 11,2 J |
| RTX A6000 | 78,0 / 50,2 ms | 102 / 107 – 65 / 83 ms | 10 / 21 | 1492 / 1621 ms | 31,1 / 14,1 J |

(upstream / basal-rs, HTTP 1 klient: upstream p50 / p99 – basal-rs p50 /
p99.) Na wszystkich kartach i modelach basal-rs obsługuje przy 32 klientach
1,5–2,8 raza więcej żądań niż upstream i zużywa 1,3–2,8 raza mniej energii na
decyzję (wyjątek: basal-1.5-mini na H100, 0,95 przepustowości). Pojedyncza
decyzja jest krótsza na kartach do 300 W, porównywalna na L40S i A100, a na
H100 o 20–35% dłuższa niż w upstream z CUDA graphs. Pod obciążeniem basal-rs
zwraca na to samo żądanie bitowo tę samą odpowiedź; upstream różni się o do
0,068 prawdopodobieństwa. Ruch mieszany (dokumenty do 16k tokenów, 1–14
pytań), basal-1.5-max, 32 klientów: od 121 żądań/min (RTX A6000) do 454 (H100).

### Serwer pomiarów (RTX 6000 Ada)

basal-1.5-max na RTX 6000 Ada z limitem mocy 250 W; upstream v1.5.0
`basal-serve --mode fast` (BF16, torch.compile, CUDA graphs) na tej samej
karcie. Szczegóły i dane:
[reports/rust-cuda-1.5-max](reports/rust-cuda-1.5-max/README.md).

| Pomiar | Upstream | basal-rs |
|---|---:|---:|
| Pojedyncza decyzja (basal-bench, mediana) | 90,7 ms | 63,4–64,0 ms |
| Jedno pytanie przez HTTP, p50 | 118 ms | 72 ms |
| Jedno pytanie przez HTTP, 32 klientów | 6,8 żądania/s | 21,8 żądania/s |
| Dokument 16k tokenów, 5 pytań (300 W) | 112,2 s | 5,3 s |
| Ruch mieszany (stany 0,1–16k tokenów, 1–14 pytań) | 17 żądań/min | 119 żądań/min |

Przy domyślnym limicie 300 W (upstream nie był mierzony w tych warunkach)
basal-rs obsługuje ~20% więcej: 17,3 żądania/s przy jednym kliencie (p50
56 ms), 26,3 żądania/s przy 32 klientach, ruch mieszany 143 żądania/min
([pomiar](reports/rust-cuda-1.5-max/power/README.md)).

Mniejsze modele przy 300 W, ten sam klient, upstream v1.5.0 `fast`
([pomiar](reports/perf-1.5-small/README.md)):

| Pomiar | 1.5-4.5B upstream | 1.5-4.5B basal-rs | 1.5-mini upstream | 1.5-mini basal-rs |
|---|---:|---:|---:|---:|
| Pojedyncza decyzja (mediana) | 31,5 ms | 20,4 ms | 9,9 ms | 7,9 ms |
| Jedno pytanie przez HTTP, 32 klientów | 21,8 żądania/s | 54,5 żądania/s | 60,2 żądania/s | 141,7 żądania/s |
| Ruch mieszany, 32 klientów¹ | 59 żądań/min | 336 żądań/min | 818 żądań/min | 2501 żądań/min |

¹ Dla mini bez dokumentów ~8k i ~16k tokenów (limit 8192 pozycji modelu).

Zgodność basal-1.5-max na CUDA z upstream FP32 na 44 przykładach basal-bench: te same decyzje
44/44; maksymalna różnica logitu 1,3·10⁻⁴ dla ścieżki FP32 i 0,27 dla
domyślnej FP16 (mediana 0,013, maks. różnica prawdopodobieństwa po
kalibracji 0,0008). W tej kampanii `multi`, `act`, `facts` i `evidence` dały te
same pola odpowiedzi co upstream 1.5. Wycofane dziś `facts` było zgodne co do
bajtu na 432 stanach.
W opisanych pomiarach CUDA z tabelą GEMM niezależną od partii wynik pytania
nie zależy od tego, z czym trafi do partii (bitowo te same logity
pojedynczo, w partii i pod obciążeniem HTTP).

### Apple Silicon

[Uruchamianie nowych modeli na Metal](docs/UPSTREAM_3.0.md#apple-silicon)
obejmuje Bielika 3.0, Omni i Cortex. Obsługa Gemmy na Macu jest eksperymentalna.
Na M1 Pro sprawdziliśmy [krótkie wejścia tekstowe w Omni 2.0 Nano i Pico](reports/metal-m1-pr44-2026-12-21/README.md)
i czas odpowiedzi przy 64–512 tokenach. [Pierwszy pomiar](reports/metal-fast-2026-12-21/README.md)
obejmuje odczyt Nano i rekurencję Pico. [Drugi pomiar](reports/metal-second-2026-12-21/README.md)
obejmuje też współdzielenie prefiksu przez cztery pytania w Pico.
[Porównanie obu Mini](reports/metal-mini-2026-12-21/README.md)
obejmuje eksport Omni 2.0 Mini BF16 i czasy odpowiedzi Bielika 3.0 Mini FP16.
W [kolejnej serii bez kwantyzacji](reports/metal-mini-norm-2026-12-21/README.md)
Omni Mini skrócił medianę czasu odpowiedzi o 15–21% dla sprawdzonych
tekstów o długości 64–512 tokenów. W tej serii obliczenia Bielika
pozostały bez zmian.
Na [pełnych wagach obu modeli](reports/metal-mini-full-2026-12-21/README.md)
sprawdziliśmy też FP16 i BF16 w Omni po przekroczeniu 512 tokenów
oraz wpływ SDPA na czas odpowiedzi Bielika.
[Porównanie z Edge i MLX na M1 Pro](reports/metal-context-2026-12-21/README.md)
obejmuje 53 długości dla Omni i 14 dla Bielika. Czasy Bielika dotyczą
wersji SDPA v3. W obecnej wersji `bielik-sdpa.v4` zmieniły się obliczenia
wsadowe.
W [pomiarze krótkich wejść Omni Mini FP16](reports/metal-mini-short-2026-12-26/README.md)
wariant Clamp miał krótszą medianę czasu niż upstream Edge na 51 z 52
długości od 62 do 512 tokenów. Mediana przyspieszenia wyniosła 1,042×. Przy 62 tokenach
Edge był szybszy o 0,064 ms. Wersja z automatycznym powrotem do Steel
nie ma osobnego pomiaru.

Poniższe pomiary dotyczą starszych modeli.

Apple Silicon (Metal), pojedyncza decyzja (mediana, metodyka basal-bench)
wobec upstream v1.5.0 z MLX: ścieżka serwowana (bf16) i ten sam backend w
f16, w tej samej precyzji co basal-rs:

| Model | M2 Max: MLX bf16 | M2 Max: MLX f16 | M2 Max: basal-rs | M1 Pro: MLX bf16 | M1 Pro: MLX f16 | M1 Pro: basal-rs |
|---|---:|---:|---:|---:|---:|---:|
| basal-1.5-max | 992 ms | 886 ms | 526 ms | 2265 ms | 1969 ms | 1197–1323 ms |
| basal-1.5-4.5B | 427 ms | 372 ms | 235 ms | 955 ms | 823 ms | 495–502 ms |
| basal-1.5-mini | 151 ms | 130 ms | 80 ms | 318–323 ms | 274–276 ms | 170–174 ms |

Na M2 Max basal-rs obsługuje 1,9–2,0 raza więcej decyzji na sekundę niż MLX
f16 i 2,2–2,35 raza więcej niż MLX bf16
([M2 Max](reports/metal-m2-max-1.5/README.md),
[M1 Pro](reports/metal-m1-pro-1.5/README.md)). basal-rs f16 daje decyzje
FP32 na 44/44 przykładach dla trzech modeli; upstream MLX bf16 na
basal-1.5-max zmienia jedną. Na M1 Pro mierzona była wersja z SDPA z MLX w
attention; obecne attention po jednostkach drzewa daje wynik niezależny od
pakowania partii przy tym samym czasie pełnej decyzji
([pomiar](reports/metal-m2-max-tree/README.md)).

## Uruchomienie w Dockerze

Na NVIDIA bez instalacji na hoście. Na Apple Silicon: [instalacja](#instalacja) albo [budowanie z Metal](#budowanie).

Wymagane: sterownik NVIDIA i NVIDIA Container Toolkit. Modele wpisane w
[serve.yml](serve.yml) (repozytorium Hugging Face i rewizja); argumenty po
nazwie obrazu zastępują plik (`docker run ... ghcr.io/itsoltech/basal-rs --model mini`):

```sh
docker compose up -d          # obraz ghcr.io/itsoltech/basal-rs:latest i start
docker compose logs -f        # pobieranie modeli, tabele GEMM, start serwera
curl localhost:8000/health
```

Obraz publikuje tylko wydanie ([release.yml](.github/workflows/release.yml)
wywołuje [docker.yml](.github/workflows/docker.yml) po opublikowaniu paczek).
Tagi wydania `vX.Y.Z`: `vX.Y.Z`, `vX.Y` i `vX` (najnowsze wydanie danej serii)
oraz `latest` (najnowsze wydanie), np. `ghcr.io/itsoltech/basal-rs:v0.1`
przypina serię 0.1 z poprawkami. Push na `main` niczego nie publikuje. Jeden obraz zawiera kernele dla compute
capability 8.0, 8.9 i 9.0 (A100, RTX 30xx/40xx, RTX 6000 Ada, L40S, H100) i
przy starcie wybiera właściwe dla karty. Każdy tag ma też warianty `-sm80` i
`-sm90` (np. `v0-sm80`), nazwy dawnych obrazów per architektura, wskazujące
ten sam obraz. Na RTX
6000 Ada wynik jest bitowo ten sam co z obrazów per architektura
([pomiar](reports/cuda-multi-ptx/README.md),
[obrazy per architektura](reports/docker-images/README.md)).

Przy pierwszym starcie serwer pobiera modele z Hugging Face i generuje dla
nich tabele GEMM (jednorazowo; basal-1.5-mini: ~35 s pobierania i ~150 s
tabeli na RTX 6000 Ada). Oba trafiają do wolumenu `basal-data` (`/data`),
więc kolejne starty trwają kilka sekund, a przy braku dostępu do Hugging Face
serwer wczytuje modele z cache. Repozytoria prywatne: `HF_TOKEN` w
środowisku. `docker stop` zamyka serwer łagodnie (SIGTERM).

Własny build (wieloetapowy: toolkit CUDA i Rust, zależności w osobnej
warstwie przez cargo-chef, obraz wynikowy z samym runtime CUDA):

```sh
docker build -t basal-rs -f docker/Dockerfile .
docker run -d --gpus all -p 8000:8000 -v "$PWD/serve.yml:/config/serve.yml:ro" \
  -v basal-data:/data -e HF_TOKEN basal-rs
```

## Budowanie

Rust stable (sprawdzony na 1.95).

```sh
# Metal (macOS)
cargo build --release

# Intel Arc (Linux, loader Vulkan i sterownik Intel Mesa)
cargo build --locked --release --features basal-cli/intel

# CUDA (Linux, sm_89; obraz z toolkitem: tools/cuda/Dockerfile)
docker build -t basal-dev:cuda tools/cuda
docker run -d --name basal-dev --gpus all --ipc=host -v "$PWD":/work -w /work basal-dev:cuda sleep infinity
docker exec basal-dev cargo build --release --features basal-cli/cuda
```

Kernele CUDA są kompilowane do PTX przez `nvcc` w `crates/basal-gpu/build.rs`
dla architektur z `CUDA_COMPUTE_CAPS` (domyślnie 80, 89 i 90; bez niej
`CUDA_COMPUTE_CAP` wybiera jedną, a kernele candle kompilują się dla
`CUDA_COMPUTE_CAP`). Przy starcie runtime ładuje PTX najwyższej architektury nie
wyższej niż karta. Obraz `basal-dev:cuda` ustawia `CUDA_COMPUTE_CAP=89`.

Intel wymaga osobnego buildu z `basal-cli/intel`, obsługuje forward `f16`
i nie potrzebuje CUDA ani oneAPI. Instrukcje, ograniczenia i pomiary:
[Intel Arc](docs/INTEL.md). Gotowe paczki wydania i obraz Docker nadal dotyczą CUDA/Metal.

## Model

W pliku konfiguracji serwera wystarczy `repo` i `revision` (pobieranie przy
starcie). Ręcznie, np. dla poleceń innych niż `serve`:

```sh
huggingface-cli download Remek/basal-1.5-max \
  --revision be1b5ee7e7a9755a931262fa7fab4f59be0fd03c --local-dir .models/basal-1.5-max
```

Runtime sprawdza przy ładowaniu `config.json`, `basal.json`, szablon czatu i
tokenizer; niezgodność z obsługiwanym kontraktem promptu kończy się błędem.

## Serwer

Opcjonalne [wytrenowane early-exit](docs/EARLY_EXIT.md) obsługuje opublikowany
basal-1.0-4.5B na pojedynczym CUDA z jawnym `--kernels candle --early-exit off`.
Pominięcie `early_exit` i `exit_heads` pozostawia plain backend bez głowic.
Polityka requestu jest izolowana. [Skończony pomiar CUDA FP32](reports/upstream-api-241-trained-2026-10-28/README.md)
dał 32/32 przypadki zgodne z upstream w progu 1e-4 i potwierdził pomijanie
warstw. Pamięć, wydajność i pozostałe konfiguracje pozostają GAP.

Opcjonalne [natywne thinking](docs/THINKING.md) uruchamia generowanie i drugi
readout na osobnym pełnym checkpoincie opublikowanego modelu 2.0 4.5B.
`--think off` jest domyślne i nie ładuje drugiego modelu. Włączenie wymaga
obu przypiętych checkpointów i odpowiedniej pamięci. Skończone pomiary
[J1/J2](reports/upstream-api-241-thinking-rebuild-2026-10-28/README.md) i
[J4](reports/upstream-api-241-gemm-diagnostic-2026-10-29/README.md) na RTX 6000 Ada
objęły tę ścieżkę. Parytet z upstream vLLM ma status FAIL; użytkownik
[zaakceptował](reports/upstream-api-241-gemm-diagnostic-2026-10-29/ACCEPTANCE.md)
te różnice. Pamięć, wydajność, ogólna jakość i inne konfiguracje pozostają
niezakwalifikowane. `--think-numerics inherit` zachowuje
dotychczasową numerykę (domyślnie); opt-in `upstream-bf16-pointwise` wybiera
osobny profil BF16 tylko dla CUDA Llama think, bez gwarancji parytetu.
Odmowy konfiguracji i deklarację obliczeń opisuje [THINKING.md](docs/THINKING.md).

Jeden proces obsługuje jeden lub kilka modeli. Konfiguracja w YAML
([serve.example.yml](serve.example.yml)):

```sh
./target/release/basal serve --config serve.example.yml
```

```yaml
addr: 0.0.0.0:8000
default_model: basal-1.5-max
models:
  - repo: Remek/basal-1.5-max            # pobierany z Hugging Face przy starcie
    revision: be1b5ee7e7a9755a931262fa7fab4f59be0fd03c
  - path: .models/basal-1.5-4.5B         # albo lokalny katalog
  - repo: Remek/basal-1.5-mini
    long_tokens: 0
```

Żądanie trafia do modelu z pola `model` (nazwa z `basal.json` modelu);
`/v1/basal` bez tego pola trafia do `default_model`, a nieznana nazwa daje
błąd 422 z listą obsługiwanych modeli. Każdy model ma własną kolejkę.
[Edge](docs/EDGE.md) obsługuje żądania online w jednym torze.
Przy włączonym torze długich żądań pierwszeństwo na wspólnym GPU mają
krótkie partie dowolnego modelu. Pamięć GPU to suma wag modeli
tego GPU (bf16/f16: 1.5-max ~23 GB, 1.5-4.5B ~9,5 GB, 1.5-mini ~3,2 GB) plus
aktywacje.

Na CUDA klucz `device` przypisuje model do GPU (domyślnie 0), np. max na
jednej karcie, a 4.5B i mini na drugiej. Modele na różnych GPU liczą
jednocześnie, za tym samym API i z tymi samymi nazwami modeli. Bez
`replica_devices` i `layer_split` (opis niżej) model jest ładowany raz, na
jednym GPU. Numer to indeks CUDA widoczny dla procesu.
`replica_devices` obsługuje m.in. basal-1.5, Basal 2.0 i Omni.
`layer_split` obsługuje Llamę oraz modele Omni bez współdzielenia KV między
warstwami i bez per-layer input embeddings (w tym Omni Ultra).
Max Compact i Expert Compact wymagają pojedynczego `device`.
Dodatkowa kwantyzacja pozostaje dostępna dla Llamy
([macierz](docs/ARCHITECTURE.md#ograniczenia)).
Kolejność wszystkich kart ustala `CUDA_DEVICE_ORDER` (domyślna może różnić się
od `nvidia-smi`, `PCI_BUS_ID` daje kolejność PCI jak `nvidia-smi`), a
`CUDA_VISIBLE_DEVICES` wybiera z niej karty, zmienia ich kolejność i numeruje
od 0. `basal doctor` z tym
samym środowiskiem wypisuje numery CUDA kart i według nich sprawdza pamięć
modeli. Metal i Intel obsługują tylko `device: 0`.
Działanie 4.5B i mini na dwóch RTX 6000 Ada, bitową zgodność z wersją
sprzed zmiany oraz ruch równoległy sprawdzono na sprzęcie
([raport](reports/multigpu-placement-2026-10-11/README.md)); pomiar nie
wyznacza skalowania przepustowości ani zachowania kart różnych architektur.

Repliki (CUDA): `replica_devices: [0, 1]` przy modelu albo
`basal serve --model mini --replica-devices 0,1` ładuje niezależną kopię modelu
na każdą wymienioną kartę pod jedną nazwą w API (`/v1/models` wymienia model
raz). Każda replika ma własną kolejkę, harmonogram, cache i tor długich żądań;
żądanie trafia do dostępnej repliki z najmniejszą liczbą żądań w kolejce i w
trakcie, a remisy rozstrzyga rotacja. Żądanie nie jest ponawiane po
rozpoczęciu obliczeń. Lista musi być niepusta, bez powtórzeń, a karty jednego
typu (nazwa, compute capability, liczba SM); mieszaną grupę serwer odrzuca
przed pobraniem modelu. Repliki używają jednej tabeli GEMM niezależnej od
partii, sprawdzonej na każdej karcie, więc `gemm_table: none` jest wtedy
błędem. `device` i `replica_devices` razem są błędem, także przy `device: 0`;
jeden element listy działa jak `device`. Modele bez replik mogą nadal używać
innych typów kart. Limit `max_inflight` i model domyślny są wspólne. Grupa
jest gotowa, dopóki ma dostępną replikę; zatrzymany worker repliki widać w
`/health` i metrykach. To nie jest wykrywanie awarii sprzętu: CUDA zgłasza
`device_lost` tylko wtedy, gdy instancja nie potwierdziła końca własnej pracy
GPU (dwie nieudane synchronizacje albo wiązania kontekstu), a po niektórych
błędach CUDA proces wymaga restartu, także dla pozostałych kart. Bitowej
zgodności i skalowania replik nie deklarujemy bez pomiaru na sprzęcie.

Podział warstw (opcjonalny, CUDA): `layer_split` przy modelu albo
`--layer-split 0:30,1:30` (`serve --model`, `export`, `decide`, `bench`,
`bench-requests`, `benchmark`, `profile`, `eval-*`) ładuje jeden model na
kilka kart jednego procesu: kolejne zakresy warstw dekodera, po jednym na
kartę, w kolejności warstw. Flaga przyjmuje pary `URZĄDZENIE:LICZBA_WARSTW`,
a YAML listę `{device, layers}`. Dla 4.5B (60 warstw):

```yaml
models:
  - path: .models/basal-1.5-4.5B
    dtype: f16                    # domyślne; podział wymaga f16
    layer_split:                  # zamiast device i replica_devices
      - {device: 0, layers: 30}   # warstwy 0–29 i embedding
      - {device: 1, layers: 30}   # warstwy 30–59, końcowa norma, lm_head, głowica evidence
```

Ultra również ma 60 warstw dekodera. Tekst i obrazy można uruchomić z podziałem:

```sh
basal serve --model omni-ultra --dtype f16 --media --layer-split 0:30,1:30
```

Enkoder obrazu i embedding wejściowy leżą na pierwszej karcie. Ostatnia karta
ma końcową normę oraz drugą kopię powiązanego embeddingu do odczytu kodów.
Maski obrazu, rotary i cache KV są lokalne dla etapu. Podział zachowuje kolejność
obliczeń. [Pomiar Ultra](reports/ultra-multigpu-2026-10-18/README.md) potwierdza
tekst i obrazy na dwóch Ada 48 GB oraz zgodność umieszczenia na H100; opisuje
również skalowanie replik i zachowane różnice względem FP32.
Gemma ze współdzielonym KV między warstwami lub per-layer input embeddings
jest odrzucana przed ładowaniem. Gemma z podziałem wymaga `dtype: f16`,
`quantization: none` i CUDA. Enkodery mediów zachowują BF16.

Etapy liczą po kolei: po warstwach etapu aktywacje granicy są kopiowane na
kartę następnego etapu, a odczyt liter i głowica evidence działają na
ostatnim. To ten sam ciąg obliczeń co na jednym GPU, a nie równoległość
tensorowa ani operacje zbiorcze między kartami. Podział służy pojemności
(wagi i cache K/V każdej warstwy leżą na karcie jej etapu), a nie
przyspieszeniu, i dodaje kopię na każdej granicy. Numery to indeksy CUDA
procesu po `CUDA_VISIBLE_DEVICES`: z `CUDA_VISIBLE_DEVICES=1,0` etap
`0:30` trafia na fizyczną kartę 1.

Przed pobraniem modelu serwer i polecenia odrzucają: mniej niż dwa etapy,
etap bez warstw, powtórzoną kartę, nieznane pole YAML, build inny niż CUDA,
`dtype` inne niż `f16`, `--kernels candle`, indeks spoza kart procesu oraz
karty różnych typów (nazwa, compute capability, liczba SM). Błędem jest też
`layer_split` razem z `device` (także `device: 0`) albo `replica_devices`,
a `--layer-split` razem z `--device`, `--replica-devices` albo `--config` (w
pliku konfiguracji `layer_split` ustawia się przy modelu). Po odczytaniu
`config.json`, przed tabelą GEMM i wagami, suma liczb warstw musi równać się
liczbie warstw modelu (mini 32, 4.5B 60, max 50). Tabelę GEMM serwer
rozwiązuje na karcie etapu 0 i sprawdza na każdej karcie podziału;
`gemm_table: none` działa jak na jednym GPU. `quantization` dotyczy każdego
etapu, z tymi samymi zastrzeżeniami co wyżej (domyślne `none`, opcjonalne
`q8_0`, eksperymentalne `q4_k`). `basal doctor` sprawdza te reguły bez
ładowania modelu i podaje szacunek wag każdego etapu z arytmetyki formatu
(szacunek, nie pomiar). Bez `layer_split` nic się nie zmienia.

W serwerze model z podziałem jest jedną instancją, bez replik. Korzysta z
gate'u każdej swojej karty, ale trzyma najwyżej jeden naraz, więc na każdej
karcie dzieli ją z innymi modelami jak model jednego GPU.
[Pomiar L1](reports/multigpu-layer-l1-revalidation-2026-10-13/README.md)
bieżących źródeł (dwie RTX 6000 Ada 48 GB, mini i 4.5B, `none`, `q8_0`,
`q4_k`): eksporty z podziałem (m.in.
`0:30,1:30`, `0:1,1:59`, `0:59,1:1`, `1:30,0:30`, `CUDA_VISIBLE_DEVICES=1,0`,
900 pytań) są bajtowo równe eksportom jednego GPU w tym samym trybie,
odpowiedzi HTTP są równe referencji jednego GPU, a 38 niepoprawnych
konfiguracji kończy się błędem przed pobieraniem i ładowaniem (według
komunikatów; brak alokacji GPU w tych procesach nie został zmierzony). Pod
sztucznym
limitem (rezerwacja zostawiająca 7939 MiB wolnej pamięci na każdej karcie)
4.5B `none` na jednym GPU kończy się czystym OOM, a `0:30,1:30` działa i daje
bitowo równe wyniki. Bez takiego limitu 4.5B mieści się na jednej karcie
48 GB. Pomiar nie obejmuje modelu max, innych kart (np. RTX 4090), kart
mieszanych, fizycznego braku pamięci ani fizycznej trasy kopii (P2P albo
przez hosta).

Wydajność bieżących źródeł zmierzono dla 4.5B w osobnych sesjach, każda na
maszynie z dwiema RTX 6000 Ada 48 GB; nie ustalono, czy sesje miały te same
fizyczne karty ([zestawienie](reports/multigpu-layer-revalidation-2026-10-14/README.md),
[L2](reports/multigpu-layer-l2-revalidation-2026-10-14/README.md) `none`,
[L3](reports/multigpu-layer-l3-revalidation-2026-10-14/README.md) `q8_0` i
`q4_k`). Każdy stosunek niżej pochodzi z jednej sesji; wyniki różnych sesji
zestawiamy tylko opisowo. Pojedyncze żądanie jest z podziałem wolniejsze: w
`none` przepustowość HTTP jednego klienta to 0,963–0,973 przepustowości
jednego GPU, a w `basal bench` mediana stosunku latencji pytania w parach
wynosi 1,004–1,009 (`none`), 1,128–1,139 (`q8_0`) i 1,183–1,206 (`q4_k`).
Przy 16 klientach mieszanego ruchu `none` z podziałem miał w tej sesji
1,17–1,18× przepustowość jednego GPU, ale karta jednego GPU pracowała wtedy
goręcej i z niższym zegarem; to nie jest obietnica przyspieszenia.

Na torze jednego GPU kandydat ma wobec `d42a400` dwa utrzymane sygnały
reguły bez progu, bez wskazanej przyczyny w kodzie: `none`
`mixed-c1 queue_ms.p99` w `basal benchmark` (+1,2 do +11,3 ms; użytkownik
przyjął ten wynik, [decyzja](reports/multigpu-layer-l2-revalidation-2026-10-14/DECISION.md))
i `q4_k` `dec_s` w `basal bench` (−0,01 do −0,56%; koordynator przyjął go w
granicy 1–2% podanej wcześniej przez użytkownika,
[rozstrzygnięcie](reports/multigpu-layer-l3-revalidation-2026-10-14/DECISION.md)).
Sygnały pozostają w raportach, a rozstrzygnięcia nie tworzą progu. Pozostałe
sygnały się nie utrzymały, co nie dowodzi braku narzutu. Wydajności HTTP
jednego GPU w `q8_0` i `q4_k` dla tego kandydata nie zmierzono. Pomiary
poprzedniego kandydata ([zestawienie](reports/multigpu-layer-2026-10-13/README.md),
[poprawka zakresu](reports/multigpu-layer-2026-10-13/SCOPE.md)) pozostają
historią. Zestawienie oraz raport, rozstrzygnięcie i fakty L3 błędnie
podają, że `load_s` w `d42a400` obejmował wczytanie głowicy evidence, uchwyt
cuBLASLt i synchronizację publikacji. W obu wersjach zegar kończy się przed
głowicą i uchwytem, a synchronizację publikacji ma tylko kandydat, także poza
`load_s` ([erratum](reports/multigpu-layer-revalidation-2026-10-14/LOAD_S.md)).

Kwantyzacja W8A16 (opcjonalna, CUDA): `quantization: q8_0` przy modelu albo
`--quantization q8_0` (`serve --model`, `export`, `bench`, `benchmark`,
`decide`, `profile`, `eval-*`) trzyma na GPU cztery macierze projekcji każdej
warstwy (q|k|v, o, gate|up, down) jako bloki GGML Q8_0 (32 wartości wzdłuż K,
skala f16, int8), kwantyzowane raz przy ładowaniu z dokładnych wartości bf16
checkpointu. Przed każdym GEMM projekcji macierz jest dekwantyzowana do
przejściowego tensora f16 i liczona tym samym GEMM cuBLASLt f16 co gęste wagi;
aktywacje pozostają f16. Embedding, normy, biasy, lm_head, attention, cache
K/V, odczyt liter i głowica evidence są bez zmian, tak jak tabela GEMM
(`{model}-f16`) i kontrakt HTTP. Opcja zmniejsza pamięć wag projekcji kosztem
dodatkowej pracy na każdy forward; nie przyspiesza obliczeń. Wymaga `dtype:
f16` i domyślnych kerneli `fused`; inna kombinacja, Metal, Intel albo flaga
`--quantization` razem z plikiem konfiguracji to błąd przed pobraniem modelu.
`basal doctor` zgłasza te same błędy i szacuje pamięć wag `q8_0` z arytmetyki
formatu.

Domyślne i zalecane jest `none`. `q8_0` zmienia numerykę i wyniki modelu, więc
nie obiecujemy zgodności z FP32 upstream. Opcja jest dla tych, którzy za
mniejszy rozmiar wag projekcji akceptują opisane niżej różnice jakości.
[Pomiar](reports/multigpu-w8-quality-2026-10-11/README.md) (częściowy;
basal-1.5-mini i basal-1.5-4.5B, CUDA f16, RTX 6000 Ada) wykazał:

- granice fragmentów evidence zmienione w 3 pytaniach endpointu (mini: 2,
  4.5B: 1, z 55 na model); f16 bez kwantyzacji zachowało je w tej samej sesji;
- na 900 pytaniach diagnostycznych nowe decyzje różne od FP32: 3 w mini i 5 w
  4.5B. Liczby pomijają pytania, w których różni się też f16: w mini jedno ma
  tę samą różnicę w `q8_0`, a w 4.5B w jednym `q8_0` zachowuje decyzję FP32,
  którą f16 zmienia;
- poprawne odpowiedzi FP32 / f16 / `q8_0`: mini 664 / 663 / 664, 4.5B
  703 / 702 / 704. Nowe zmiany poprawiają i pogarszają odpowiedzi (mini: 2
  poprawy i 1 pogorszenie, 4.5B: 3 i 2); wynik tej próbki nie dowodzi
  zachowania jakości w ogólności.

W `basal compare` decyzje 44 przykładów bench `q8_0` są takie jak FP32
(44/44), ale prawdopodobieństwa się różnią, a porównanie odpowiedzi endpointu
z FP32 nie spełnia kryterium zgodności (granice evidence wyżej). Odpowiedzi
HTTP serwera mini `q8_0` na 34 żądania System One (status i treść) są zgodne
z natywną referencją `q8_0` tych samych wejść (eksport, a dla dwóch przypadków
nieobsługiwanych przez eksport `basal decide`), a dwie repliki na dwóch kartach
dają odpowiedzi równe pojedynczemu `q8_0`; to zgodność wewnętrzna `q8_0`, nie
z FP32.

Kompromis pamięci i czasu zmierzono na RTX 6000 Ada 48 GB, CUDA f16, na jednej
karcie, z żądanym zegarem SM 1200 MHz i limitem mocy 300 W
([raport W8A16](reports/w8a16-2026-10-11/README.md)). Zajętość puli
alokatora CUDA po załadowaniu (`memory_pool.resident_after_load`: wagi,
prefiksy i workspace; bez kontekstu CUDA, modułów i alokacji synchronicznych,
nie cały VRAM ani jego szczyt) spadła w 4.5B z 9 644 216 320 do
5 309 140 480 B, w mini z 3 271 867 392 do 1 868 155 904 B. Czas 4.5B wzrósł:
mediana `latency2` w `basal bench` z około 25,5 do 42,4–42,6 ms (1,66–1,67×
w każdej z czterech par), p50 sekwencyjnych żądań `basal benchmark` z około
26,8–27,0 do 43,0–43,3 ms, a p50 mieszanego ruchu przy 16 klientach z około
586–598 do 673–675 ms. To wyniki tych obciążeń przy tym zegarze, nie stały
mnożnik; w tych pomiarach `q8_0` wydłużyło latencję i obniżyło przepustowość.
Model max, inne karty, zegary, obciążenia i ustawienia nie zostały zmierzone.

Z domyślnym `none` eksporty mini i 4.5B są bitowo równe wersji bez tej opcji,
a pomiar czasu 4.5B nie wykazał powtarzalnego spadku przy swojej rozdzielczości
([pomiar](reports/multigpu-w8-none-2026-10-11/README.md)); nie jest to dowód
zerowego narzutu.

Kwantyzacja W4A16 (opcjonalna, eksperymentalna, CUDA):
`quantization: q4_k` albo `--quantization q4_k` działa jak `q8_0` (te same
cztery projekcje, polecenia, wymagania `dtype: f16` i kerneli `fused`, ta sama
walidacja przed pobraniem modelu i odmowa dla Metal i Intel), ale z blokami
GGML Q4_K: 256 wartości wzdłuż K w 8 grupach po 32, 6-bitowe skale i minima
grup względem skal f16 bloku, kody 4-bitowe (144 B na 256 wartości). Każde K
projekcji musi być wielokrotnością 256 (spełniają to kształty mini, 4.5B i
max); przy znanym `config.json` `basal doctor` zgłasza inny przypadek jako
błąd. Ładowanie dodatkowo rekonstruuje każdą macierz na CPU, odrzuca wartości
nieskończone wag i rekonstrukcji oraz stałe niezerowe grupy 32 wartości
(przypięty kwantyzator Candle zamienia je na zera) i porównuje bitowo
dekwantyzację jednej macierzy na GPU z rekonstrukcją na CPU; to kontrola
jednej macierzy, nie dowód dla pozostałych. Opis backendu (obiekt
`quantization`) podaje błąd rekonstrukcji wag i liczniki grup. Format wybrano
regułą ustaloną przed pomiarem, na podstawie błędu w przestrzeni wag
([raport P0](reports/w4a16-p0-2026-10-12/README.md)); to nie jest ocena
jakości odpowiedzi. Arytmetyka formatu daje dla bloków projekcji 4.5B
2 601 192 960 B wobec 4 913 364 480 B przy `q8_0` (z paddingiem Candle); to
nie jest pomiar puli pamięci ani VRAM.

Domyślne i zalecane jest `none`; `q4_k` to tryb eksperymentalny, włączany
tylko jawnie. Zmienia numerykę i wyniki modelu; w tym pomiarze różnice wobec
FP32 były wyraźnie większe niż dla `q8_0`, a kryterium zgodności z FP32
upstream nie jest spełnione na żadnym z dwóch zmierzonych modeli. Ocena
i wybór `q8_0` opisane wyżej nie obejmują `q4_k`.
[Pomiar](reports/w4a16-s1-2026-10-12/README.md) (basal-1.5-mini
i basal-1.5-4.5B, CUDA f16, RTX 6000 Ada, jedna sesja) wykazał:

- na 44 przykładach bench, 34 żądaniach System One i 55 pytaniach endpointu
  26 naruszeń kryterium FP32 w 15 pozycjach (mini) i 20 w 12 (4.5B): zmienione
  decyzje bench i endpointu oraz granice fragmentów evidence; f16 bez
  kwantyzacji ma w tej samej sesji 0 naruszeń, a jedna pozycja może dać kilka;
- na 900 pytaniach diagnostycznych nowe decyzje różne od FP32 (bez pytań,
  które zmienia już f16): 76 w mini i 81 w 4.5B (`q8_0`: 3 i 5);
- poprawne odpowiedzi FP32 / f16 / `q4_k`: mini 664 / 663 / 668, 4.5B
  703 / 702 / 685. Nowe zmiany poprawiają i pogarszają odpowiedzi (mini: 38
  popraw i 33 pogorszenia, 4.5B: 25 i 43). Wynik +5 wobec f16 w mini dotyczy
  tej próbki i nie oznacza poprawy ani równoważności jakości; w 4.5B `q4_k` ma
  o 17 poprawnych odpowiedzi mniej niż f16.

Eksporty `q4_k` są bitowo równe między kartami, trybami pakowania,
`--no-prefix-cache` i `CUDA_VISIBLE_DEVICES`. Odpowiedzi HTTP serwera mini
`q4_k` są równe natywnej referencji `q4_k` tych samych wejść, a dwie repliki na
dwóch kartach dają odpowiedzi równe pojedynczemu serwerowi; to zgodność
wewnętrzna `q4_k`, nie z FP32. Zajętość puli alokatora CUDA po załadowaniu mini
(jeden przebieg; bez kontekstu CUDA, modułów i alokacji synchronicznych, nie
cały VRAM) wyniosła 1 119 439 872 B wobec 1 868 155 904 B przy `q8_0`
i 3 271 867 392 B bez kwantyzacji.

Kompromis pamięci i czasu 4.5B `q4_k` zmierzono na GPU 0 karty RTX 6000 Ada
48 GB, CUDA f16, z żądanym zegarem SM 1200 MHz i limitem mocy 300 W, w dwóch
osobnych sesjach, w parach ustalonych przed pomiarem. Wyniki są opisowe: bez
kryterium szybkości i bez ustalonej przyczyny różnic.

- Wobec f16 bez kwantyzacji ([S2](reports/w4a16-s2-2026-10-12/README.md)):
  p50 sekwencyjnych żądań `basal benchmark` wzrosło o 56,5% i 56,8% (z około
  27 do około 42 ms), żądania/s spadły o 33,2% sekwencyjnie oraz o 7,4% i 7,2%
  w ruchu mieszanym przy 16 klientach, a mediana ilorazu `latency2` per
  pytanie w `basal bench` wynosi 1,60. Zajętość puli alokatora po załadowaniu
  spadła z 9 644 216 320 do 2 996 968 960 B. `load_s` benchmarku wzrósł
  z 11,5–12,8 do 25,4–25,5 s; obejmuje kwantyzację na hoście, której czasu
  nie mierzymy osobno.
- Wobec `q8_0` ([S3](reports/w4a16-s3-2026-10-12/README.md)): żądania/s
  wzrosły o 1,37% i 1,70% sekwencyjnie oraz o 0,43% i 0,66% przy 16 klientach,
  mediana ilorazu `latency2` per pytanie (`q4_k` / `q8_0`) wynosi 0,977, a pula
  po załadowaniu to 2 996 968 960 wobec 5 309 140 480 B.

Mniejsza pamięć wag `q4_k` kosztuje więc wobec f16 wyraźnie więcej czasu;
`q4_k` nie jest ogólnie szybsze ani lepsze jakościowo. S2 i S3 to osobne
sesje, więc ich wyników nie łączymy w porównanie f16 z `q8_0`. Pula (jak
wyżej) nie jest całym VRAM ani jego szczytem. Szybkość żądań mini, model max,
inne karty, zegary i obciążenia nie zostały zmierzone.

Z `none` i `q8_0` zmierzone w S1 eksporty mini i 4.5B są bitowo równe wersji
sprzed dodania `q4_k`. Pomiar czasu 4.5B z `none` nie wykazał powtarzalnego
spadku przy swojej rozdzielczości (S2); nie jest to dowód zerowego narzutu.
Z `q8_0` przepustowość ruchu mieszanego przy 16 klientach była niższa niż
w wersji sprzed zmiany we wszystkich czterech parach, o 0,11–0,37% (S3).
Przyczyny nie ustalono i nie twierdzimy, że to szum ani że regresji nie ma;
użytkownik zaakceptował ten zaobserwowany spadek jako kompromis, bez nowego
progu. Synchronizowany profil sekcji `q8_0` (batch 1, jeden proces na wersję)
był w nowej wersji wolniejszy o 17,6%, w tym dekwantyzacja o 40,3%; nie jest
to latencja żądań ani wykazana przyczyna tej różnicy.

Jeden model bez pliku konfiguracji:

```sh
./target/release/basal serve --model .models/basal-1.5-max \
  --gemm-table reports/rust-cuda-1.5-max/gemm-equiv/gemm-algos-f16-invariant-groups.json \
  --addr 0.0.0.0:8000
```

| Endpoint | Opis |
|---|---|
| `POST /v1/systemone` | TypeSafe System One: ścisła walidacja, odpowiedzi i confidence TypeSafe, rozszerzenia basal-1.5 |
| `POST /v1/basal` | [Natywne decyzje Basala 3.0.7](docs/SYSTEM_ONE.md#v1basal) w JSON lub multipart. Błędy żądania zwracają 422, błędy silnika 500, rozpoznany brak pamięci 503, przeciążenie 503 `OVERLOADED` z `Retry-After`. |
| `POST /v1/decisions` | [OpenAI Decisions API](docs/OPENAI_DECISIONS.md) dla oficjalnych SDK OpenAI (`client.decisions.create`): `predicate`/`choice`/`score` tłumaczone na ścieżkę TypeSafe, błędy w kopercie OpenAI |
| `POST /v1beta/decisions` | [Gemini Decisions API](docs/GEMINI_DECISIONS.md) dla Google GenAI SDK w Pythonie i JavaScript. Metoda `decisions.create` obsługuje `noul`, `choice` i `score` na modelach Basal. |
| `POST /v1/chat/completions` | [Opcjonalny czat](docs/CHAT.md). `--chat-classify on` zwraca numer kategorii wybranej przez Basal. `--chat sidecar` przekazuje rozmowę do osobnego serwera. |
| `GET /v1/models` | lista modeli TypeSafe z polami upstream `mode` i `early_exit` |
| `GET /v1/capabilities` | Obsługiwane trasy, typy pytań, opcje i limity dla wybranego modelu |
| `GET /health` | gotowość: 200 `{"status":"ok"}`; 503 `{"status":"device_lost"}` z `lost_models`, gdy backend modelu z jedną instancją (także z podziałem warstw) zgłosił trwałą utratę: Intel Vulkan po utracie urządzenia, CUDA gdy nie potwierdził końca własnej pracy GPU (dwie nieudane synchronizacje albo wiązania kontekstu); to nie test sprzętu. Grupy replik: 200 z `degraded_models`, gdy część replik jest niedostępna; 503 `{"status":"engine_stopped"}` z `unavailable_models`, gdy żadna. Wpis: `{"model", "replicas", "available", "unavailable": [{"replica", "device", "reason": "worker_closed" \| "device_lost"}]}` |
| `GET /metrics` | opcjonalne metryki Prometheus: żądania, opóźnienia, tokeny, kolejka i partie, z podziałem na modele i ich repliki |

`basal serve --mcp on` (YAML `mcp: "on"`, domyślnie `"off"`) dodaje
stateless streamable HTTP `/mcp` z narzędziami `decide` i `decide_many`.
Z `--mcp-tree tree.jsonl` agent może też wyszukiwać fragmenty (`navigate`)
i pobierać strony dokumentów (`read_page`).
`basal mcp --url http://127.0.0.1:8000 --timeout 60` jest mostem stdio do
już działającego serwera, bez ładowania wag. Oba korzystają z natywnego
domyślnego modelu. Kontrakt, limity i Host/Origin: [MCP](docs/MCP.md).

W odpowiedziach `/v1/systemone`, `/v1/basal`, `/v1/decisions` i `/v1beta/decisions` serwer podaje
dostępne pomiary w nagłówkach `x-basal-queue-ms`, `x-basal-compute-ms` i
`x-basal-batch-requests`. Trafienie w pamięci odpowiedzi zwraca `x-basal-cache: hit`
bez nowych pomiarów inferencji.

Metryki są domyślnie wyłączone. Włącza je `basal serve --metrics` albo
`metrics: true` w `basal-serve.yml`; endpoint działa na tym samym porcie co API.
Konfiguracja Prometheusa,
definicje liczników oraz zapytania p50/p99: [Observability](docs/OBSERVABILITY.md).

Opcjonalne `/v1/batches` i `/v1/files` obsługują trwałe zlecenia JSONL w formacie
`/v1/basal`, z oknem 24h i pierwszeństwem ruchu online. Pytania `rank`
i modele z włączonym ponownym odczytem (`--reread`) wymagają wywołania online.
Batch API jest domyślnie wyłączone. Wykonywanie GPU wymaga osobnej kwalifikacji profilu. Lokalny start,
magazyny SQLite/PostgreSQL/SQL Server/MongoDB, przestrzenie danych oraz bieżące ograniczenia:
[Batch API](docs/BATCHES.md). Baza (backend, poświadczenia, TLS, pula, migracje)
ma osobną, opcjonalną sekcję `database:` i polecenie `basal database migrate`:
[Baza danych](docs/DATABASE.md). Opcjonalni użytkownicy i ich klucze API w tej bazie (`auth:`, `basal users`, `basal keys`)
z zakresami, wygasaniem i wspólnymi danymi Batch API użytkownika: [Klucze API](docs/AUTH.md).
Opcjonalny interfejs w przeglądarce (`basal serve --ui`, `/ui/`): Playground, panel użytkownika
(klucze, batche i pliki) i panel administratora ze statystykami serwera na żywo: [Interfejs w przeglądarce](docs/UI.md). Zgodność numeryczna i obciążenie mieszane batch/online
pozostają do potwierdzenia na GPU; sama dostępność endpointu ich nie potwierdza.

```sh
curl --fail-with-body localhost:8000/v1/systemone -H 'content-type: application/json' -d '{
  "model": "basal-1.5-max",
  "state": "Zgłoszenie: klient prosi o zwrot pieniędzy za uszkodzony telefon.",
  "questions": {
    "dept": {"type": "choice", "instructions": "Do którego działu skierować zgłoszenie?",
             "criteria": {"returns": "Zwroty", "tech": "Wsparcie techniczne", "sales": "Sprzedaż"}},
    "urgent": {"type": "noul", "instructions": "Czy sprawa jest pilna?"}
  }
}'
```

Opcje modelu (klucze YAML w `models`; dla jednego modelu te same opcje
wiersza poleceń, np. `--max-batch-tokens`):

Layout, kalibrację, progi `orders: auto` i politykę długiego kontekstu można ustawić także w `decide`,
`prepare`, `check-prompts`, `export`, poleceniach pomiarowych z opcjami GPU
oraz `client --local`. Przykład:

```sh
basal serve --model 2.0-mini --layout qfirst --no-calibration --orders auto --auto-tau 0.6 --auto-band 0.2 0.8
```

Jawne `--think`, `--think-numerics`, `--think-tokens`, `--think-max-len`, `--think-calibration`,
`--layout`, `--calibration` / `--no-calibration`, `--strict-calibration`,
`--auto-tau`, `--auto-band`, `--context-overflow` i `--truncate-head` nadpisują odpowiednie ustawienia **każdego** modelu
z YAML, również przy `--config`. CLI wybiera jedno źródło kalibracji zamiast
źródła z YAML; `--calibration` i `--no-calibration` wykluczają się. Brak tych
flag zachowuje YAML. `--strict-calibration` włącza strict; brak flagi nie wyłącza
strict z YAML. Dotychczasowe `orders` ma inne pierwszeństwo: wartość modelu
w YAML, następnie wspólne `--orders`, następnie domyślna wartość formatu.
Ścieżki kalibracji, jak lokalne ścieżki modeli, są względem katalogu procesu.

`--context-overflow refuse|truncate` domyślnie odmawia przekroczenia kontekstu
(upstream 3.0.7 domyślnie skraca). `truncate` usuwa środek stanu, zachowując
pytania i opcje; `--truncate-head` to skończony udział początku w [0,1], domyślnie
1/3. Faktyczne skrócenie opisuje `usage.truncated`. Media nadal odmawiają
przekroczenia kontekstu, a evidence ze skracanym stanem otrzymuje 422 przed GPU.
Planer `truncate` dodatkowo sonduje grupę najdłuższych opcji; to heurystyka BPE.
Rzeczywiste późniejsze rundy są sprawdzane przed GPU w obu politykach.
Przekroczenie limitu odmawia całego danego planu (422), zachowując wyniki innych żądań mikroserii.
Szczegóły i granice: [SYSTEM_ONE.md](docs/SYSTEM_ONE.md#długi-kontekst).

`--log-decisions FILE` lub YAML `log_decisions` włącza [rejestr decyzji](docs/REVIEW.md)
online w formacie JSONL. Błąd otwarcia pliku blokuje start, a błąd zapisu
powoduje HTTP 500. `--review-sample` losuje żądania do ręcznego przeglądu.
Opcja `--log-requests` zapisuje stan i pytania także poza próbką.

Przy powtarzanych żądaniach można włączyć [pamięć odpowiedzi HTTP](docs/REVIEW.md)
przez `--response-cache-mb` i ustawić czas ważności przez `--response-cache-ttl`.
Nie łącz jej z losowaniem. Bez uwierzytelniania wszyscy klienci współdzielą wpisy.

| Klucz | Domyślnie | Znaczenie |
|---|---|---|
| `repo`, `revision` | | repozytorium Hugging Face `owner/name` i gałąź, tag albo commit (domyślnie `main`); pobierane do cache Hugging Face (`HF_HOME`, w obrazie `/data/hf`), przy braku dostępu do Hub z cache |
| `path` | | lokalny katalog modelu (zamiast `repo`) |
| `mode`, `gguf`, `edge_device`, `edge_threads`, `edge_gpu_mb`, `edge_batch_tokens` | | [Tryb Edge i ustawienia biblioteki](docs/EDGE.md#uruchomienie-edge) dla lokalnego GGUF Omni 2.0 Nano lub Mini |
| `table_offload` | zależnie od modelu i GPU | `"off"`, `"on"` lub `auto` dla [tabel Omni na hoście](docs/EDGE.md#tabele-na-hoście-w-trybie-cuda). Dla Mini można też ustawić `mode: int8`. |
| `layout` | deklaracja `basal.json`, inaczej `canonical` | `canonical`, `qfirst` lub `state_twice`; dwa ostatnie wymagają prompt format 2 |
| `context_overflow` | `refuse` | `refuse` lub `truncate`; skracanie dotyczy tekstu |
| `truncate_head` | 1/3 | skończony udział początku zachowanego stanu w [0,1] |
| `orders` | format 1: `2`, format 2: `1` | `1`, `2`, `auto` lub `2le<N>` |
| `calibration`, `no_calibration` | automatycznie | jawny plik albo wyłączenie (`true`); wzajemnie wykluczające się |
| `strict_calibration` | `false` | Przy niedopasowanej kalibracji wartość `true` blokuje start. Domyślnie silnik ostrzega i zachowuje tylko temperatury. |
| `auto_tau`, `auto_band` | `0.6`, `[0.2, 0.8]` | progi drugiego porządku przy `orders: auto`; wszystkie liczby muszą być skończone i w `[0,1]`, LO ≤ HI, dokładnie dwie granice |
| `gemm_table` | `auto` | tabela algorytmów cuBLASLt (opis niżej); `pinned` albo `sha256:<digest>`: tryb odtwarzalny, tylko tabela przypięta przez profil modelu albo wskazana digestem, jej brak to błąd; `none`: Llama dobiera algorytmy przy pierwszym użyciu, Gemma wykonuje osobne GEMM dla promptów; albo ścieżka tabeli |
| `dtype` | `auto` | Llama i Omni 2.0 Nano wybierają `f16`, podobnie Omni mini/max/1.1 max na RTX 6000 Ada oraz Omni Ultra na H100 PCIe. Tekstowy Omni 2.0 Mini na [M1 Pro z tabelami na hoście](docs/UPSTREAM_3.0.md#apple-silicon) wybiera `f16` przy jawnym `--table-offload on` i pozostałych ustawieniach domyślnych. Pozostałe Gemmy wybierają `bf16`. Jawne `f16`, `bf16` lub `f32` mają pierwszeństwo, o ile model je obsługuje. Max Compact i Expert Compact przyjmują tylko `auto` lub `bf16`. |
| `inference_mode` | `auto` | dobór attention; `accurate`: pierwotne attention Llamy lub iloczyny FP32 Gemmy; `balanced`: CUDA Llama f16, softmax i akumulacja f32, prawdopodobieństwa hi/lo |
| `quantization` | `none` | Dodatkowa kwantyzacja projekcji Llamy na CUDA z `dtype` f16. `q8_0` używa wag 8-bitowych, eksperymentalne `q4_k` wag 4-bitowych przy K podzielnym przez 256. Omni i Cortex wymagają `none`, również dla checkpointów [U1](docs/U1.md). |
| `device` | 0 | GPU modelu: indeks urządzenia CUDA widoczny dla procesu; modele z tym samym `device` dzielą GPU, z różnymi liczą jednocześnie; Metal i Intel: tylko 0 |
| `replica_devices` | | CUDA: repliki modelu pod jedną nazwą, po jednej na każdy podany indeks (różne karty jednego typu); zamiast `device`; kilka wymaga `gemm_table` `auto` albo ścieżki: Llama wspólnej tabeli niezależnej od partii, Omni bez pasującej tabeli używa stałych GEMM per prompt |
| `layer_split` | | CUDA, Llama oraz Gemma bez współdzielonego KV/PLE: jeden model na kilku kartach jednego typu, lista `{device, layers}` w kolejności warstw (co najmniej dwa etapy na różnych kartach, suma równa liczbie warstw modelu); wymaga `dtype` f16 (`auto` dla Llamy to f16); zamiast `device` i `replica_devices`; Gemma wymaga jawnego f16 i dense `none`; tekst i obrazy z enkoderem na pierwszej karcie; opis wyżej |
| `max_batch_tokens` | 8192 | tokeny jednej partii, liczone po współdzieleniu prefiksów |
| `schedule` | `hrrn` | kolejność przyjmowania żądań: `hrrn` (krótkie przed długimi, bez zagłodzenia) albo `fifo` |
| `long_tokens` | 4096 | żądania powyżej tej liczby tokenów idą do toru długich żądań, który oddaje GPU krótkim partiom między warstwami; `0` wyłącza |
| `state_cache_mb` | 0 | cache K/V stanu między żądaniami |

Ustawienia są walidowane i stosowane po rozwiązaniu (i ewentualnym pobraniu)
plików modelu, przed wyborem tabel GEMM i ładowaniem wag na GPU, także
w preflight oraz we wszystkich replikach i forkach. [Edge i W8A16](docs/EDGE.md#kalibracja)
mają osobne pliki kalibracji. Dla zwykłego modelu automatyczna kalibracja
wybiera `CALIBRATION.<layout>.json`, jeśli istnieje dla niekanonicznego layoutu,
inaczej `CALIBRATION.json`, potem pasujący wariant `.o<orders>.json`.
Jawnego pliku nie zastępuje wariant automatyczny. Wyłączenie nie czyta kalibracji;
brak pliku automatycznego oznacza nieskalibrowane prawdopodobieństwa
i ostrzeżenie w logu przy ładowaniu (wyłączenie nie ostrzega).
Niezgodny layout/porządek usuwa certyfikowane progi i dopasowane fallbacki,
zachowując temperatury. Tożsamość pochodzi z faktycznego źródła modelu;
dla ścieżki snapshotu HF porównuje repozytorium i rozwiązany commit.
Raport `benchmark` zapisuje w `settings` efektywne `orders`, `layout`, `auto_orders`
oraz SHA-256 treści kalibracji, `off` i `strict`, bez ścieżek, jak odcisk batchy.
Domyślne wartości i szablon canonical pozostają dotychczasowe; bitowa zgodność
i jakość nowych ustawień wymagają osobnej kwalifikacji runtime.

Globalne `--systemone-dialect typesafe|upstream` lub procesowe YAML
`systemone_dialect` wybiera kontrakt online `/v1/systemone` (domyślnie `typesafe`;
jawna flaga ma pierwszeństwo). `upstream` kieruje go do tego samego handlera
co `/v1/basal`, również bez pola `model`, dla oficjalnego klienta i mostu upstream.
HTTP `basal client` i SDK TypeSafe wymagają serwera w trybie `typesafe`.
Szczegóły ograniczeń mediów, evidence i cache: [SYSTEM_ONE.md](docs/SYSTEM_ONE.md).

`inference_mode: auto` wybiera `balanced` dla Basal 2.0 mini/4.5B/max na
RTX 6000 Ada Generation, przy CUDA f16, fused kernels i odczycie f32.
Poza tym zakresem Llama zachowuje dotychczasową politykę. Omni mini/max z dekoderem
FP16 na tej karcie wybierają iloczyny attention FP16 z softmaxem i akumulacją FP32;
`accurate` wybiera iloczyny FP32. Jawne BF16/FP32 oraz pozostałe urządzenia Gemma
również używają iloczynów FP32. Cały forward FP32 wymaga `dtype: f32`.
Tryb można ustawić także przez `--inference-mode` w CLI i lokalnym kliencie.
[Pomiary latency, QPS i jakości FP32](reports/precision-performance-ada-2026-10-16/README.md)
obejmują również regresje p95 oraz brak bezpośredniej długiej referencji FP32 Max.
Osobna [kampania Omni](reports/omni-performance-ada-2026-10-16/README.md) porównuje
oba modele z upstream eager BF16 i opisuje jakość względem FP32. Szczegóły precyzji
encoderów i tabel GEMM są w [OMNI.md](docs/OMNI.md).

Opcje procesu: `addr` (nadpisywany przez zmienną `BASAL_ADDR`; w obrazie
`0.0.0.0:8000`), `default_model`, `max_inflight` (1024, limit żądań w
kolejce i w trakcie wszystkich modeli; nadmiar dostaje 503 lub w TypeSafe 529 z `Retry-After`),
`max_large_inflight` (4, wspólna pula dużych body i rozwiniętych promptów;
CLI: `--max-large-inflight`), `long_slice_ms`
(100, minimalny czas pracy toru długich żądań między oddaniami GPU),
`gemm_cache` (`.cache/gemm`), `metrics` (`false`; zbieranie metryk i endpoint
Prometheus, włączane także flagą `--metrics`).

Tabela GEMM ustala algorytmy cuBLASLt tak, by wynik pytania nie zależał od
partii: dla każdej klasy liczby wierszy najszybszy algorytm z grupy
algorytmów dających bitowo te same wyniki
([pomiar](reports/rust-cuda-1.5-max/gemm-equiv/README.md)). Zależy od
modelu (kształtów wag), GPU, wersji cuBLASLt i precyzji. Przy `gemm_table:
auto` serwer szuka tabeli w `gemm_cache` i generuje ją przy starcie, gdy jej
nie ma albo powstała na innym GPU lub cuBLASLt. Najpierw sięga po tabele
wkompilowane w binarkę ([crates/basal-cli/gemm-tables](crates/basal-cli/gemm-tables):
H100 PCIe, RTX 6000 Ada, L40S, RTX A6000, A100-SXM4-80GB, L40 i RTX PRO 6000
Blackwell Server Edition dla mini, 4.5B i max; L4, A10 i RTX A5000 dla mini i 4.5B;
cuBLASLt 12.9.1, f16; [pierwsza część weryfikacji](reports/gemm-tables-2026-10-10/README.md)
i [rozszerzenie](reports/gemm-tables-extra-2026-10-10/README.md)), a gdy
żadna nie pasuje, generuje własną (jednorazowo, kilka do kilkudziesięciu
minut). Tabelę wygenerowaną dla karty lub modelu spoza tej listy
`basal gemm-share` wysyła do projektu jako issue (po potwierdzeniu), żeby
kolejne wydania ją zawierały ([CONTRIBUTING](CONTRIBUTING.pl.md#tabele-gemm)).
`basal doctor` wypisuje karty z tabelami w binarce. Ręcznie:
`basal gemm-search --model DIR --invariant --out gemm.json`. Serwer odmawia
startu z tabelą, która nie obejmuje kształtów wag modelu. Poprawna tabela już
zapisana w cache pozostaje w użyciu po aktualizacji binarki (dawny plik
`<model>-<dtype>.json` jest importowany do magazynu `gemm_cache/artifacts/`
bez zmiany źródła). Przy `gemm_cache` tylko do odczytu jawna, wbudowana lub
dawna tabela jest używana z pamięci bez zapisu, z ostrzeżeniem; przeszukanie
wymaga zapisu. Aby jawnie wybrać nową tabelę, podaj `--gemm-table PLIK`
lub ścieżkę w YAML. Tabele wbudowane, których może użyć model, wskazuje jego
profil (digest znormalizowanej treści); `basal gemm-digest PLIK` wypisuje digest
tabeli, a `gemm_table: sha256:<digest>` przypina ją jawnie. Szczegóły:
[artefakty GEMM](docs/ARCHITECTURE.md#artefakty-gemm).
Tabela RTX 6000 Ada wspólna dla mini 1.5/2.0 ma nowy wybór trzech algorytmów
dla klasy M4096; [pomiar i zakres zgodności](reports/optimization-basal2-ada-2026-10-15/README.md).

## Polecenia

`basal --help` opisuje wszystkie polecenia. Poza `serve` najczęściej:
`client` (decyzje w pipe i skryptach, HTTP lub lokalny model),
`decide` (jedno żądanie z pliku), `export` i `compare` (porównanie z
referencją upstream), `bench` i `bench-requests` (pomiary), `gemm-search`.

```sh
cat zgloszenie.txt | basal client --ask 'Czy zgłoszenie opisuje awarię blokującą pracę?' --value
# W Bash użyj set -o pipefail, aby zachować błędy klienta także przy końcowym jq.
basal client --template examples/client/routing.json --state examples/client/tickets.jsonl \
  --input jsonl --state-pointer /text --jobs 8 | jq -c 'select(.ok) | {id:.input.id,answers:.response.answers}'
```

Pytania bez pliku, formaty wejścia, JSONL, `act`, warunki Bash oraz gotowe skrypty:
[Klient do automatyzacji](docs/CLIENT.md).

`benchmark` pokazuje, jak sprzęt radzi sobie z ruchem sekwencyjnym i
mieszanym przez rzeczywisty serwer HTTP. Wystarcza sama binarka:

```sh
basal benchmark --model mini --json --out benchmark-mini.json
```

Komenda mierzy minimum, p50 i p99 odpowiedzi, czas kolejki, requesty/s,
błędy oraz RAM/VRAM i CPU dla każdego poziomu współbieżności (domyślnie
1, 4, 8, 16 i 32 klientów). 900 publicznych pytań i profil mieszany są
osadzone w binarce; profil mieszany obejmuje krótkie payloady, wiele pytań
i dokumenty około 1–16 tys. tokenów. `--requests FILE` pozwala odtwarzać
payloady własnej aplikacji. Scenariusze, dane i pola JSON:
[Pomiary](docs/BENCHMARKS.md#dobór-modelu-na-własnej-maszynie).

## Strojenie i nadzór nad inferencją

Poniższe rozszerzenia basal-rs wymagają kompilacji z tej gałęzi.
Wydane binarki v0.1.19 ich nie zawierają. Narzędzia działają w Rust.

| Zadanie | Jak zacząć |
|---|---|
| Zmierz konfiguracje na własnym ruchu | [`basal optimize`](docs/OPTIMIZE.md) zapisuje YAML, gdy wybrany wariant poprawia wynik względem bazy w obu parach pomiarów HTTP. Zacznij od [2526 różnych polskich poleceń MASSIVE](examples/optimize-massive-pl/README.md). |
| Ogranicz pracę w tle podczas wzrostu opóźnień | [`batches.online_p99_ms`](docs/ADAPTIVE_BATCH.md) wstrzymuje przyjmowanie kolejnych zadań GPU przez wykonawcę Batch. Wymaga skonfigurowanego profilu tła. |
| Sprawdź zmianę wersji lub modelu | [`basal migration`](docs/MIGRATION.md) porównuje odpowiedzi oraz przejścia między automatyzacją a ręczną oceną. Raport otworzysz w panelu **Server → Migration**. |
| Dobierz progi kaskady do kosztu pracy i ryzyka | [`basal optimize-policy`](docs/OPTIMIZE_POLICY.md) dobiera progi na oznaczonych pytaniach i sprawdza rekomendację na odłożonych grupach. Kaskady obsługuje też [router Basala](https://github.com/rkinas/basal/blob/v3.0.7/basal/router.py). |
| Policz zużycie energii | [**Server → Energy**](docs/ENERGY.md) pokazuje zużycie całych kart i pozwala oszacować koszt energii dla własnej stawki. Wymaga liczników energii NVML. |

Żadne z tych poleceń nie wdraża ustawień automatycznie. Sprawdź cele opóźnień,
zużycie pamięci i wpływ na decyzje w warunkach swojego wdrożenia.

## Struktura

| Katalog | Zawartość |
|---|---|
| `crates/basal-core` | kontrakt System One, prompt, tokenizer, pakowanie, decyzje, ranking, `evidence`, silnik i trait `Backend` |
| `crates/basal-gpu` | forward Llama na candle z własnymi kernelami CUDA i Metal, cuBLASLt, attention po węzłach drzewa |
| `crates/basal-cli` | polecenie `basal` i serwer HTTP; `benchmark-data/` z danymi `basal benchmark` osadzanymi w binarce |
| `docker/`, `docker-compose.yml`, `serve.yml` | obraz do uruchamiania serwera i domyślna konfiguracja modeli |
| `tools/cuda` | obraz deweloperski CUDA (budowanie, pomiary, upstream) |
| `tools/reference` | eksport referencji z upstream, zestawy żądań |
| `tools/bench` | pomiary A/B i obciążeniowe, generatory ruchu |
| `contracts/typesafe` | migawka OpenAPI TypeSafe |
| `contracts/basal`, `sdk/` | natywny kontrakt `/v1/basal` i SDK Python, TS/JS, C#, Rust |
| `reports` | pomiary zgodności i wydajności z danymi |

## Dokumentacja

- [Instalacja](docs/INSTALL.md): Homebrew, skrypt, `basal doctor` / `setup` / `init` / `update`, ścieżki plików.
- [Architektura](docs/ARCHITECTURE.md): potok żądania, pakowanie, kernele, harmonogram serwera.
- [Modele Basal 3.0, Omni 2.0 i Cortex](docs/UPSTREAM_3.0.md) oraz [wejścia multimedialne](docs/OMNI.md).
- [Routing natywny i kaskady modeli](docs/ROUTING.md) z przekazaniem niepewnych decyzji do oceny człowieka.
- [Zgodność API](docs/SYSTEM_ONE.md) i [migracja starszych integracji](docs/TASKS.md).
- [Thinking](docs/THINKING.md) i [early-exit](docs/EARLY_EXIT.md).
- [Gemini Decisions API](docs/GEMINI_DECISIONS.md) z przykładami Google GenAI SDK i REST.
- [OpenAI Decisions API](docs/OPENAI_DECISIONS.md): `POST /v1/decisions` dla SDK OpenAI, mapowanie pytań, obrazy, błędy.
- [Klasyfikacja i czat](docs/CHAT.md) oraz [narzędzia MCP i wyszukiwanie w dokumentach](docs/MCP.md).
- [Przegląd decyzji i pamięć odpowiedzi](docs/REVIEW.md), [logi i metryki](docs/OBSERVABILITY.md).
- [Batch i Files API](docs/BATCHES.md), [klucze API](docs/AUTH.md) i [interfejs w przeglądarce](docs/UI.md).
- [Opcjonalne narzędzia upstream](docs/TOOLS.md) do kalibracji, przetwarzania JSONL, pracy z dokumentami i modelami. Wymagają osobnego środowiska Python z `basal-engine==3.0.7` i `basal-sdk==3.0.7`.
- [Klient do automatyzacji](docs/CLIENT.md): stdin, JSONL, pytania w CLI, lokalny model i przykłady Bash.
- [SDK natywnego Basala](docs/SDK.md): paczki Python, npm, NuGet i crates.io dla `/v1/basal`, przykłady i publikacja.
- [Wydajność](docs/PERFORMANCE.md): karty NVIDIA, Apple Silicon, limit mocy, długie dokumenty, konfiguracja.
- [Pomiary](docs/BENCHMARKS.md): metodyka, narzędzia, odtwarzanie wyników.
- [Raporty](reports/README.md).
- [Udział w rozwoju](CONTRIBUTING.pl.md) ([English](CONTRIBUTING.md)): budowanie, sprawdzanie zmian, pull requesty; [bezpieczeństwo](SECURITY.md).

## Licencja

Apache-2.0. Kod portuje zachowanie [rkinas/basal](https://github.com/rkinas/basal)
(Apache-2.0); atrybucja w [NOTICE](NOTICE). Wagi modeli mają własne licencje
na Hugging Face. Teksty pytań osadzone dla `basal benchmark`
(`crates/basal-cli/benchmark-data`) pochodzą z publicznych zbiorów o własnych
licencjach, w tym niekomercyjnych lub badawczych
([źródła](tools/decision-sets/build.py)).
