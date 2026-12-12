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
z kompletem oryginalnych plików. Warianty dystrybucyjne GGUF, MLX i ModelOpt FP8
wymagają osobnych czytników i nie należą do obsługiwanych formatów. Zakres portu obejmuje
decyzje modelu, bez dodatkowego serwera czatu upstreamu, opcjonalnych kontrolerów
V6/V7 i ręcznego wymuszania przebiegów VarLoop.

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
zajmują 4,5 bitu na wagę. Przed mnożeniem kernel odtwarza pojedynczą macierz
w precyzji obliczeń. Osadzenia pozostają gęste. To może dać inne zaokrąglenia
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
