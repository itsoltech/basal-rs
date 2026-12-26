# Pierwszy MLP Omni 2.0 Mini na Apple M2 Max

**Przy 1024 i 1536 wierszach równoległa praca Metal i Core ML skróciła
czas bloku o około 3,5–3,6 ms. Przy 512 wierszach kosztowała dodatkowe
3,93 ms.** W każdym z czterech przypadków zwiększyła błąd względem FP32.
Pozostawiamy dotychczasowe ustawienia silnika.

**GAP dla pełnej inferencji, przyspieszenia względem upstreamu Edge
i jakości odpowiedzi.** Dostępna pamięć i miejsce na dysku pozwoliły
na pomiar pojedynczego bloku. Nie uruchomiliśmy pełnego modelu ani
upstreamu na M2 Max. Wyników z [pomiaru na M1 Pro](../metal-ane-mlp-2026-12-26/README.md)
nie używamy jako odniesienia czasowego dla innej maszyny.

## Czas bloku

Mediany i zakresy min–max w milisekundach. Różnica to czas hybrydy
minus czas Metal. Każda para obejmuje jeden przebieg obu wariantów.

| Wiersze | Metal | Metal min–max | Hybryda | Hybryda min–max | Różnica | Pary z krótszym czasem hybrydy |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 8,823 | 8,789–8,856 | 12,754 | 12,341–12,968 | +3,930 | 0/8 |
| 768 | 13,111 | 12,926–13,254 | 12,524 | 11,981–12,902 | −0,586 | 8/8 |
| 1024 | 17,188 | 17,145–17,646 | 13,662 | 13,580–13,696 | −3,526 | 8/8 |
| 1536 | 25,327 | 25,282–25,560 | 21,721 | 21,678–21,815 | −3,606 | 8/8 |

Różnice obliczono przed zaokrągleniem. Dla 768 wierszy między zakresami
pozostało tylko 0,023 ms. Traktujemy ten wynik jako SIGNAL. To jedna sesja,
bez niezależnego powtórzenia. Pierwsze wywołanie hybrydy na 512 wierszach
zajęło 1043,78 ms łącznie z inicjalizacją Core ML. Nie mierzyliśmy osobno
samego ładowania.

## Błąd obliczeń

Względny błąd L2 w procentach to 100 razy norma różnicy podzielona
przez normę referencji. Referencję obliczyliśmy w NumPy w FP32 z oryginalnych
wag BF16 i tych samych wejść FP16, z GELU w wariancie tanh.
Porównanie dotyczy wyjścia MLP przed dodaniem połączenia rezydualnego.

| Wiersze | Całość Metal | Całość hybryda | Środek Metal | Środek Core ML |
|---:|---:|---:|---:|---:|
| 512 | 0,04056% | 0,09867% | 0,04051% | 0,13360% |
| 768 | 0,04052% | 0,08415% | 0,04049% | 0,13372% |
| 1024 | 0,04038% | 0,07505% | 0,04041% | 0,13304% |
| 1536 | 0,04041% | 0,06582% | 0,04033% | 0,13200% |

Wiersze poza środkiem były bitowo identyczne w obu wariantach.
W środkowych 256 wierszach względny błąd L2 Core ML był 3,27–3,30 razy
większy niż Metal. Przy większych wejściach te wiersze stanowią mniejszy
ułamek całości. Nie sprawdzaliśmy wpływu na logity, kalibrację ani decyzje.

## Warunki i metoda

- Apple M2 Max, 30 rdzeni GPU, 32 GiB pamięci, Neural Engine z 16 rdzeniami.
  macOS 27.0.1, Xcode 27.0, Swift 6.4, Clang 21.0.0, Python 3.12.13,
  NumPy 2.3.5 i jeden wątek BLAS.
- Pierwszy MLP warstwy 0 modelu `Remek/basal-omni-2.0-mini`. Trzy macierze
  mają po 2560 × 10240 elementów. Ten sam zestaw wag FP16 trafia do obu
  ścieżek. Wejścia syntetyczne mają 2560 kolumn i rozkład normalny N(0,1).
  Generator NumPy używa ziarna 20261226. Dla każdego rozmiaru powstaje
  osobne wejście. Wiersze nie pochodzą z promptów użytkowników.
- Metal liczy projekcje gate i up, GELU z mnożeniem oraz projekcję down.
  Używa Steel z `candle-metal-kernels` 0.11.0, kafla 64 × 32 × 32, grupy
  2 × 2 i `swizzle_log=1`. Wymuszamy `MTLMathModeSafe`. Domyślne
  ustawienia matematyki Candle mogą dać inne wyniki.
- W hybrydzie kernel Metal wyodrębnia i transponuje wiersze o indeksach
  128–383. Core ML liczy je z ustawieniem `.cpuAndNeuralEngine`, gdy GPU
  liczy pozostałe wiersze. Drugi kernel przywraca kolejność. MLComputePlan
  preferuje ANE dla trzech konwolucji, GELU i mnożenia. Nie zebraliśmy
  sprzętowego śladu wykonania. CPU mógł wykonać część obliczeń.
- Samodzielny program Objective-C używa mostu Core ML z wersji Middle,
  współdzielonych buforów i kolejki GCD. Eksperymentalna ścieżka Rust
  korzysta z innych kopii, transpozycji i tworzenia wątku. Pilot pomija
  koszt przydzielania buforów Metal w kolejnych rundach. Mierzy czas
  od wywołania MLP do zakończenia operacji, w tym podział, synchronizację
  i łączenie. Nie obejmuje tokenizacji, uwagi i pozostałych warstw.
- Jeden proces, rosnące rozmiary, kolejność wariantów odwracana co rundę.
  Dla każdego rozmiaru odrzuciliśmy cztery pary rozgrzewkowe i zachowaliśmy
  osiem par do analizy. Łącznie 96 wywołań, w tym 64 po rozgrzewce.
  Poza pomiarem każde kolejne wyjście danego wariantu sprawdzano bajtowo
  względem pierwszego. Nie wykryto rozbieżności.
- Minimum RAM liczone jako free + file wyniosło 10,33 GiB, wolne miejsce
  APFS co najmniej 16,80 GB. Swap pozostał na 2540 MiB, bez nowych
  swapoutów. Archiwum zawiera podsumowanie telemetrii. Surowe logi
  i tensory pozostały prywatne.

## Dane i odtworzenie

Archiwum ma 15 163 B. Pobranie z autoryzacją i anonimowe potwierdziły SHA-256,
wszystkie 14 wpisów `SHA256SUMS` i identyczny wynik ponownej analizy.

- URI `hf://buckets/itsoltech/basal-rs/measurements/metal-ane-m2-max-2026-12-26/669d09a5e2df13ddb146e7debefcfc2ef9f55c87a0f4999c89eef49dc4e9c1df/measurement-data.tar.gz`
- SHA-256 `669d09a5e2df13ddb146e7debefcfc2ef9f55c87a0f4999c89eef49dc4e9c1df`

Po weryfikacji i rozpakowaniu przejdź do katalogu
`reports/metal-ane-m2-max-2026-12-26/` z archiwum. Plik
`measurements/m2block.json` zawiera czasy w ns od rundy 0 dla Metal
i hybrydy oraz błąd maksymalny, RMSE i względne L2. Pola z końcówką
`_prefix` dotyczą środka. W `measurements/provenance.json` są skróty
plików, podsumowanie planu i telemetrii. Tabele można przeliczyć bez GPU.

```sh
python3 -I analyse.py --measurement-artifacts measurements > recalculated.json
cmp recalculated.json summary.json
```

Do powtórzenia na M2 Max pobierz z `model.safetensors` rewizji
`b536a8ad60f8dde12560378b4f36042197387012` tylko bajty 7601047530–7758333929
włącznie do `block.bf16`. To kolejno down, gate i up. Sprawdź odpowiedź
HTTP 206, długość 157 286 400 B i SHA-256 z pliku pochodzenia. Pobierz
z crates.io `candle-metal-kernels` 0.11.0 o SHA-256
`242e83c6acf639bb273c929d73c67a882bb4dd08a140f121096e19ba2f213d3e`.
Wyodrębnij `src/metal_src/mlx_gemm.metal` jako `mlx_gemm.metal`.
Uruchom w świeżym katalogu z plikami archiwum i środowiskiem opisanym wyżej.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3 prepare.py --measurement-artifacts . block.bf16 runtime
xcrun swiftc -parse-as-library -swift-version 5 -O MLPPlan.swift -o MLPPlan
./MLPPlan compile-plan "$PWD/runtime/256"
shasum -a 256 runtime/256/MLP.mlmodelc/weights/weight.bin runtime/metal.f16
```

Sprawdź pochodzenie wag i plan w `runtime/256/MLP.plan.json`.
SHA-256 skompilowanych wag musi być zgodny z polem `weight_sha256`
w `256/graph.json`. Następnie wykonaj pomiar.

```sh
set -eu
cat split.metal gelu.metal > runtime/point.metal
cp mlx_gemm.metal runtime/
xcrun clang -O2 -Wall -Wextra -fobjc-arc -fobjc-arc-exceptions -fblocks \
  -mmacosx-version-min=15.0 -framework CoreML -framework Foundation \
  -framework Metal pilot.m ane.m -o pilot
(cd runtime && BASAL_ANE_DIR="$PWD" nice -n 15 ../pilot > timing.log)
python3 compare_block.py --measurement-artifacts runtime block.bf16 --middle > runtime/fp.log
python3 - <<'PYTHON'
import json
from pathlib import Path
from reduce import reduce

root = Path("runtime")
out = root / "measurements"
out.mkdir()
with (out / "m2block.json").open("x") as f:
    json.dump(reduce(root), f, allow_nan=False, indent=2)
    f.write("\n")
PYTHON
python3 -I analyse.py --measurement-artifacts runtime/measurements > runtime/summary.json
```
