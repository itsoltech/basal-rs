# MASSIVE PL · basal optimize

[English below](#english)

Sprawdź na własnej karcie, czy serwer szybciej obsłuży różne polecenia z tym samym pytaniem
„Czego dotyczy polecenie?”. Odpowiedzi to „Kalendarz” i „Inny temat”.
Strojenie dobiera ustawienia serwera. Wagi modelu pozostają bez zmian.

| Plik | Liczba tekstów | Zastosowanie |
| --- | ---: | --- |
| `fit.jsonl` | 1231 | Tylko ten plik podaj do `basal optimize`. |
| `warm.jsonl` | 32 | Rozgrzej serwer przed pomiarem kontrolnym. |
| `holdout.jsonl` | 1263 | Porównaj bazę i wybrany wariant na nowych poleceniach. |
| `labels.json` | 1263 | Sprawdź trafność po pomiarze. Etykiety pozostają po stronie klienta. |

## Strojenie

Potrzebujesz GPU obsługiwanego przez basal-rs i kompilacji z [obsługą optimize](https://github.com/itsoltech/basal-rs/commit/70d9239705faa42081a356fa3ff20e4de8b12406).
Instalator v0.1.19 jeszcze jej nie zawiera. Sprawdź `basal optimize --help`.
Pierwsze uruchomienie może pobrać wagi [Basal Mini 2.0](https://huggingface.co/Remek/basal-2.0-mini).
Zwolnij GPU, wejdź do katalogu z tym plikiem i wybierz nowe nazwy wyników przy każdym uruchomieniu.

```sh
basal optimize --model 2.0-mini --dtype f16 --orders 1 \
  --workload fit.jsonl --concurrency 4 --target-p99 250 \
  --objective throughput --out report.json --config-out serve.yml
```

Celem jest jak najwięcej żądań na sekundę przy czterech klientach i p99 do 250 ms.
Serwer przetwarza tę samą próbkę dla każdej konfiguracji. Każdy wiersz ma inny tekst.
Sprawdź `status` w `report.json`. Tylko `confirmed` daje `serve.yml` i kod wyjścia 0.
Przy `inconclusive` zachowaj bazę. Inne statusy opisuje [instrukcja](https://github.com/itsoltech/basal-rs/blob/70d9239705faa42081a356fa3ff20e4de8b12406/docs/OPTIMIZE.md).
Polecenie nie zmienia działającego serwera.

## Sprawdzenie na nowych danych

Opcjonalnie użyj dwóch terminali, Bash i jq 1.6 lub nowszego.
Pracuj w tym samym katalogu, bez innych ustawień `BASAL_*` ani pliku `basal-serve.yml`.
Zarezerwuj lokalny port 29416. Uruchom bazę w pierwszym terminalu.
Gdy serwer będzie gotowy, uruchom sprawdzenie w drugim. Po zakończeniu zatrzymaj bazę
przez Ctrl+C. Powtórz z rekomendacją tylko przy `confirmed`. Katalogi wyników muszą być nowe.

```sh
# 1
basal serve --model 2.0-mini --dtype f16 --orders 1 --addr 127.0.0.1:29416
# 2
bash check.sh base

# 1
basal serve --config serve.yml --addr 127.0.0.1:29416
# 2
bash check.sh tuned
cmp base/answers.jsonl tuned/answers.jsonl
```

`check.sh` używa `basal client` z czterema równoczesnymi żądaniami. Zwraca czas,
żądania na sekundę i liczbę poprawnych odpowiedzi. `cmp` kończy się bez komunikatu
przy identycznych odpowiedziach, w tym prawdopodobieństwach. Powtórz w odwrotnej
kolejności, z nowymi katalogami. Przy wdrożeniu powtórz strojenie na danych podobnych do własnego ruchu.

## English

Tune serving settings on 1,231 distinct Polish utterances from MASSIVE 1.1.
Each request asks whether an utterance is about a calendar or another topic.
Use a GPU build of basal-rs with `basal optimize --help` available (main from
[PR #40](https://github.com/itsoltech/basal-rs/pull/40), after v0.1.19).
The first run may download Mini 2.0. Run the command under **Strojenie** from
this folder on an idle GPU. Use fresh output filenames. Only `fit.jsonl` goes
into tuning. The objective is throughput at four clients with p99 at most 250 ms.
Only `confirmed` returns exit code 0 and writes `serve.yml`. If the result is
`inconclusive`, keep the baseline. No live server is changed.

For an optional check with Bash and jq 1.6+, follow **Sprawdzenie na nowych danych**
above in two terminals in this directory. Clear custom `BASAL_*` options and use
a directory without `basal-serve.yml`. Start the baseline in terminal 1, wait for
readiness, then run the first check in terminal 2. Stop the baseline with Ctrl+C
before running the recommended configuration, if confirmed. Each check needs a
new output directory. It warms up on 32 separate requests and measures the 1,263
unseen requests in `holdout.jsonl`. It reports elapsed time, requests per second
and the number correct against local `labels.json`. A silent `cmp` with exit code 0
means the answers and probabilities match. Repeat in reverse order. For deployment,
tune again with a sample representative of your own traffic.

## Pomiar / Measurement · 2026-12-20

| RTX 4060 · Mini 2.0 FP16 · 4 clients | Żąd./s / Requests per second | p99 (ms) | Poprawne / Correct |
| --- | ---: | ---: | ---: |
| Baseline 1 | 96.25 | 47.83 | 1193/1263 |
| Tuned 1 | 116.56 | 39.89 | 1193/1263 |
| Tuned 2 | 116.69 | 39.80 | 1193/1263 |
| Baseline 2 | 96.47 | 61.28 | 1193/1263 |

Na tych wejściach okno 1 ms zwiększyło łączną przepustowość o 21,0% względem bazowego
basal-rs. W obu seriach wszystkie odpowiedzi były identyczne. Wynik dotyczy tego
obciążenia i sprzętu. Oryginalny pomiar korzystał z czterech stałych połączeń HTTP
i gotowych treści żądań. Dołączony skrypt wlicza też start klienta i zapis odpowiedzi.

The selected 1 ms batch window improved aggregate throughput from 96.36 to 116.62
requests/s (+21.0%) versus baseline basal-rs, with identical answers on all 1,263
inputs in both runs. Results depend on hardware and traffic. The original measurement
used four persistent HTTP connections with pre-encoded requests. The included check
also times CLI startup and response output. It does not measure p99.

## Dane i licencja / Data and license

[MASSIVE 1.1](https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz)
© Amazon.com Inc. or its affiliates, [FitzGerald et al. (2022)](https://arxiv.org/abs/2204.08582).
Based on translations and localizations of [SLURP, Bastianelli et al. (2020)](https://aclanthology.org/2020.emnlp-main.588/).
Data and adapted workload under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
See [LICENSE](LICENSE), [NOTICE](NOTICE.md) and [citations](CITATION.md).
The [basal-rs license](https://github.com/itsoltech/basal-rs/blob/70d9239705faa42081a356fa3ff20e4de8b12406/LICENSE) applies to the example script.

Wykorzystaliśmy polskie wypowiedzi z dziesięciu intencji, zachowując oryginalną treść.
Połączyliśmy źródłowe części train/dev/test i rozdzieliliśmy grupy parafraz.
Identyfikatory wskazują źródłową część. Dodaliśmy pytanie, dwie opcje i etykiety kontrolne.
W katalogu zestawu sprawdzisz sumy wejść przez `sha256sum -c SHA256SUMS`.

Adaptation by basal-rs contributors. We used the [Polish ten-intent subset and paraphrase groups](https://github.com/itsoltech/basal-rs/blob/70d9239705faa42081a356fa3ff20e4de8b12406/reports/cascade-policies-2026-12-12/README.md)
across the original train/dev/test partitions. IDs retain the source partition.
Texts are unchanged. We shuffled the disjoint tuning and evaluation sets separately
(seed 20261220) and reserved the first 32 tuning examples for warmup. We added a
fixed question and mapped calendar_query, calendar_remove and calendar_set to
`calendar`, the remaining seven intents to `other`. The split separates paraphrase
groups for this exercise. It makes no claim about model training data.
