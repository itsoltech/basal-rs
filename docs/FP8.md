# Projekcje FP8 w Cortex

`BASAL_GEMMA_FP8=row` włącza przy ładowaniu modelu kwantyzację gęstych
projekcji dekodera Cortex. Przykład dla jednej karty NVIDIA w kompilacji CUDA

```sh
BASAL_GEMMA_FP8=row basal serve --model cortex-1.0-max --dtype bf16
```

Zmienna obowiązuje w procesie. Brak wartości lub pusty ciąg pozostawia
dotychczasowe obliczenia. Inne niepuste wartości powodują błąd.
W opisie backendu pole `gemma_fp8` ma wartość `row` tylko przy aktywnej ścieżce.

## Zakres

- Wymagane są CUDA na karcie o compute capability co najmniej 8.9 (Ada),
  precyzja BF16 i dwukierunkowa tekstowa Gemma 4 z VarLoop bez MoE i bez `physical_compact`.
  Użyj jednego urządzenia, bez replik, podziału warstw i `--gemma-host-layers`.
- W warstwach o indeksach od 2 do `liczba_warstw - 3` włącznie przejściu
  na FP8 podlegają gęste projekcje Q, K, V, O oraz gate, up i down.
  Warstwy U1 zachowują swój format niezależnie od indeksu.
  Model bez żadnej kwalifikującej się projekcji zostaje odrzucony.
- Pozostałe gęste projekcje, osadzenia, normalizacja, odczyt, kontroler
  pętli i adaptery LoRA zachowują dotychczasową arytmetykę.
  W drugim przebiegu LoRA korzysta z oryginalnego wejścia BF16.
- Obie szerokości projekcji muszą być wielokrotnościami 16.
  Szerokość wejścia nie może przekraczać 65 536.
  Pliki ModelOpt, zapisane już w checkpointach macierze RowFP8,
  kwantyzacja blokowa, Omni bez VarLoop oraz warianty Expert wymagają
  innych ścieżek obliczeń.

## Obliczenia i pamięć

Punktem odniesienia jest [Basal 3.0.5](https://github.com/rkinas/basal/tree/88d443447eb8bdf759ba9cd68100082a95e9db10)
z jawnym `--mode fp8 --fp8-scaling row --fp8-bf16-layers 2 --fp8-accum fast`.
Dobór warstw odpowiada `VarLoopGemma4Graph._quant_rowfp8` w
`basal/varloop_graph.py`, a reguła skalowania pochodzi z `RowFP8Linear`
i `_quant_rowfp8_k` w `basal/varloop_kernels.py`.
W upstreamie `auto` dla Gemmy może wybrać skalowanie blokowe.

Każdy wiersz wagi BF16 i każdy wiersz aktywacji BF16 ma osobną skalę
FP32 równą `max(max(abs(x)), 1e-12) / 448`. Po podzieleniu wiersza
przez skalę wartości zaokrąglane są do E4M3 z nasyceniem do ±448.
NaN propaguje się na cały wiersz. Kernel CUDA mnoży kody na Tensor Cores
instrukcją `mma.sync.aligned.m16n8k32` z akumulatorami FP32. Wynik skaluje
w FP32 skalą tokenu i kanału wyjściowego, po czym zapisuje go w BF16.
Niepełne kafle są uzupełniane zerami w pamięci współdzielonej.

Waga o kształcie `[N, K]` zajmuje po załadowaniu `N × K + 4 × N` bajtów
na kody i skale. W czasie ładowania dochodzi tymczasowo źródłowa macierz
BF16. Dla `M` tokenów projekcja potrzebuje `M × K + 4 × M` bajtów na kody
i skale wejścia oraz `2 × M × N` bajtów na wynik. Wejście o nieciągłym
układzie wymaga dodatkowo kopii ciągłej. Tabele GEMM dla BF16 dotyczą
tylko projekcji nadal wykonywanych przez ten mechanizm.

## Zgodność wyników

Kolejność sumowania w natywnym kernelu może dać inne zaokrąglenia niż
`torch._scaled_mm`. Samo ustawienie `row` nie potwierdza zgodności
z progami z `CALIBRATION.fp8.json`. Ten wariant wymaga osobnego
[porównania z FP32 upstreamu i pomiarów na GPU](BENCHMARKS.md).
Kompilacja PTX nie potwierdza jakości decyzji ani przepustowości.
