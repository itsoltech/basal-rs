# Basal 3.0, Omni 2.0 i Cortex 1.0

Silnik obsługuje natywne checkpointy decyzji z [Basal 3.0.5](https://github.com/rkinas/basal/tree/88d443447eb8bdf759ba9cd68100082a95e9db10).
Dla każdego skrótu [katalog](../crates/basal-cli/src/models.rs) przypina rewizję repozytorium
`Remek/basal-<skrót>`. Starsze skróty i model domyślny zachowują poprzednie znaczenie.

| Rodzina | Wartości `--model` | Wejście |
|---|---|---|
| Bielik | `3.0-mini`, `3.0-max` | tekst |
| Omni | `omni-2.0-nano`, `omni-2.0-mini-preview`, `omni-2.0-mini`, `omni-2.0-max` | tekst, z `--media` także obraz i audio |
| Cortex | `cortex-1.0-max`, `cortex-1.0-edge`, `cortex-1.0-expert`, `cortex-1.0-expert-edge`, `cortex-1.0-ultra`, `cortex-1.0-ultra-edge`, `cortex-1.0-ultra-compact` | tekst |

Przykłady uruchomienia pojedynczego modelu w kompilacji CUDA

```sh
basal serve --model 3.0-mini
basal serve --model omni-2.0-nano --gemma-host-layers 1 --media
basal serve --model cortex-1.0-max
basal serve --model cortex-1.0-expert-edge --gemma-host-layers 10
```

Każde polecenie uruchamia osobny serwer. Można też wskazać katalog checkpointu
z kompletem oryginalnych plików.

## Zakres zgodności z 3.0.5

Natywny serwer Rust działa samodzielnie. Narzędzia korzystające z Pythona
uruchamia się oddzielnie. Wymagają ustawienia `BASAL_PYTHON` i zainstalowania
`basal-engine` oraz `basal-sdk` w wersji 3.0.5. [Instrukcja instalacji i lista
20 poleceń](TOOLS.md) opisuje również wymagania sprzętowe i dodatkowe pakiety.

| Funkcja | Wykonanie |
|---|---|
| Pytania i odpowiedzi | Rust obsługuje `choice`, `noul`, `score`, `multi`, `act`, `tool`, `rank`, zależności, pomijanie, błędy pojedynczych pytań i `trace`. Zobacz [API](SYSTEM_ONE.md#v1basal), [migrację](TASKS.md) i [cztery SDK](SDK.md). |
| Kalibracja i reguły | Rust stosuje `coverage`, `max_error`, zbiory odpowiedzi, abstencję i reguły decyzji. [Log i dobór próby](REVIEW.md) obsługuje serwer. `calibrate`, `fit-decisions` i `feedback` wykonuje Python. |
| HTTP i media | Rust udostępnia `/v1/capabilities`, multipart, cache odpowiedzi z TTL i [klasyfikację czatu](CHAT.md). Może też przekazywać czat do osobnego serwera. Zarządzanie procesem vLLM zapewnia `serve-upstream`. |
| Ponowny odczyt i routing | Rust wykonuje warunkowy drugi odczyt tekstu i obrazów. `basal router` uruchamia w Pythonie kaskady, eskalację, łączenie odpowiedzi i model zapasowy. |
| Obliczenia i pamięć | Rust udostępnia [FP8 row](FP8.md), [U1 W4A16](U1.md) i [cache stanu Llama](STATE_CACHE.md). Wybór dodatkowych trybów VarLoop, LoopCD, V6/V7, `dual`, `prefix_bidir` i izolacji opcji wymaga zgodnego modelu oraz `serve-upstream`. |
| Nawigacja | [MCP w Rust](MCP.md) obsługuje `navigate` i `read_page` przez HTTP i stdio. Budowanie drzewa i czytanie PDF przez `basal navigate` wymaga Pythona. |
| Trening i narzędzia | Trening LoRA, adaptery, interpolację, eksport GGUF, `selfcheck`, `agree` i `viz` wykonują oryginalne narzędzia Pythona. Natywny czytnik wag Rust nie przyjmuje dystrybucji GGUF, MLX ani ModelOpt FP8. |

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
- Precyzję do porównań z referencją ustawia `--dtype f32`. Przy `auto` na CUDA
  Bielik i Omni Nano używają FP16, pozostałe modele z tabeli BF16. Wieże mediów
  zachowują BF16 w trybie FP16 dekodera. `--inference-mode accurate` dla Gemmy
  wyłącza nowe fuzje i grupowanie dwukierunkowych promptów, zachowując wybrany dtype.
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
  nadal obowiązywać. Dotyczy to m.in. Preview i profili Edge dopasowanych
  do arytmetyki FP8. `--no-calibration` wyłącza także temperatury.
  Zgodność decyzji na próbkach z raportu nie potwierdza gwarancji progów
  `max_error` dla innej precyzji, karty ani składu paczki.
- Zmieniło się rozpoznawanie języka polskiego w zapisie NFD i zabezpieczanie
  dosłownych tokenów specjalnych w polach użytkownika. Przy aktualizacji
  serwera z kolejką zadań uwzględnij [zmianę wersji planera](BATCHES.md).

## Cortex i pamięć

Cortex używa ustawień adaptacyjnych checkpointu. Bramka po pierwszym przejściu
rdzenia może zakończyć pętlę wcześniej. Drugi przebieg stosuje wyuczone sprzężenie
zwrotne i adaptery LoRA. Expert i Expert Edge dodatkowo wybierają ekspertów
dla poszczególnych tokenów. Ultra Compact obsługuje WorkSet v2 od 384 tokenów,
próg pewności 0,95 i kontrast po końcowych warstwach 0,10. W Rust próg długości
dotyczy jednego promptu. Graf upstreamu bierze maksimum paczki, więc w paczce
z wierszami po obu stronach progu wynik krótszego wiersza może się różnić.

Edge wymaga dostarczonego cache `u1_a16_cache_*.safetensors` oraz metadanych
`u1a16_gauge_meta.json`. Czytnik kontroluje układ i opublikowany identyfikator
cache. Nie regeneruje cache ani nie wylicza ponownie identyfikatora ze zmienionych
wag. Ultra Compact zawiera spakowane tensory w shardach. Projekcje U1 na CUDA
zajmują 4,5 bitu na wagę. Domyślnie kernel odtwarza pojedynczą macierz
w precyzji obliczeń. Tryb `BASAL_U1_GEMM=fused` na CUDA z BF16
rozpakowuje fragmenty w trakcie mnożenia. Osadzenia pozostają gęste. To może dać inne zaokrąglenia
niż obrót aktywacji i FP8 w upstreamie.

`--gemma-host-layers N` (YAML `gemma_host_layers`) przenosi na CPU wagi MLP
pierwszych N warstw lub stosy ekspertów w modelu MoE. Jeśli model ma tabelę
osadzeń per warstwa (PLE), przy N większym od zera również ona pozostaje na CPU.
Wybrane dane są przesyłane do GPU w czasie obliczeń. Oszczędność VRAM zależy
od modelu i może kosztować dużo czasu oraz RAM. Hostowe projekcje U1 są gęste.
Wartość domyślna to zero. Cortex wymaga jednej karty i pełnego promptu.

`doctor` i preflight benchmarku podają dolne granice pamięci macierzy dekodera.
Należy zostawić zapas na dodatkowe wagi, aktywacje, media, transfery i bufory
tymczasowe. Nowe ścieżki Gemmy nie kwalifikują się do pracy w tle z gwarantowanym
limitem pamięci. Wyniki na dwóch kartach Ada i ograniczenia prób opisuje
[raport porównawczy](../reports/upstream-305-2026-12-12/README.md).

[Porównanie API i przepustowości](../reports/contract-305-2026-12-12/README.md)
opisuje wyniki dla 2.0 Mini, 1.5 Mini, Omni Nano i Cortex Edge, w tym
różnicę pozycji w rankingu BF16, koszt cache i ograniczenia próbki.
