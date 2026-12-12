# Kontrola bitowa po uproszczeniu pakowania promptów i obsługi Gemmy

12 grudnia 2026 na RTX 4060 8 GiB porównano wersję eksportera sprzed
uproszczeń z `9662c6e7` (Rust 1.95.0, CUDA 12.9.1, release). Binarium odniesienia
pochodzi z etapu `9eab20ab`. Między tym etapem a `e4e8435e` zmiany w Rust
dotyczyły wyłącznie okna grupowania w serwerze i komentarza. Kontrola dotyczy
`basal export`, bez uruchamiania serwera HTTP.

Obie wersje używają tych samych wejść i wag z [pomiaru Basal 3.0.5](../upstream-305-2026-12-12/README.md).
W każdej parze porównano `bench.jsonl` i `systemone.jsonl` bajt po bajcie,
i odczytano różnice przez `basal compare`. Manifesty zawierają
czasy wykonania i nie są objęte wymogiem identyczności.

| Katalog | Model | Ustawienia | Wejście w archiwum 3.0.5 | Zgodne decyzje |
|---|---|---|---|---:|
| `mini` | 2.0 Mini | FP16, przypięta tabela cuBLASLt | `input/` | 6/6 |
| `nano` | Omni 2.0 Nano | FP32 | `refs/nano-wide/` | 49/49 |
| `fp16` | Omni 2.0 Nano | FP16, `BASAL_GEMM=cublas` | `refs/nano-wide/` | 49/49 |
| `media` | Omni 2.0 Nano | FP16, `BASAL_GEMM=cublas`, `--media` | `refs/nano-media-3/` | 2/2 |

**Wynik** obejmuje osiem identycznych par plików, w tym pusty plik bench w próbie
multimedialnej. Maksymalna różnica logitów i prawdopodobieństw wynosi zero.
Dodatkowo `check-prompts` z wyłączoną kalibracją odtworzył bez zmian 25 plików
`prompts/` z poprzedniego archiwum. Obejmują 391 porządków opcji wszystkich
13 nowych modeli. Nie powtarzano pomiarów latencji i przepustowości ani
inferencji pozostałych modeli na większej karcie. Te porównania nie określają
wpływu zmian na wydajność.

## Odtworzenie

Wejścia należy rozpakować zgodnie z instrukcją w raporcie 3.0.5. Dla każdej
wersji uruchom `basal export --model MODEL --inputs WEJŚCIE --out NOWY_KATALOG --batching tree --upstream`.
Dla Nano dodaj `--gemma-host-layers 1 --dtype f32` albo `--gemma-host-layers 1 --dtype f16`
i ustawienia z tabeli. Dla Mini użyj rewizji `cb81b32ce89b0b87e62fcdad28f0435e25c953f3`
oraz `--gemm-table crates/basal-cli/gemm-tables/nvidia-geforce-rtx-4060--basal-2.0-mini--f16--cublaslt120901.json`.

Oczyszczone wyniki znajdują się w `reports/upstream-305-pr-2026-12-12/` pod
`before/`, `after/`, `compare/` i `prompts/`. Wagi i surowe logi pominięto.
Archiwum `hf://buckets/itsoltech/basal-rs/measurements/upstream-305-pr-2026-12-12/0f213768356a9ffd49fe1ecd6cfe026d926033438ada2878012267c97260f5ff/measurement-data.tar.gz`
ma SHA-256 `0f213768356a9ffd49fe1ecd6cfe026d926033438ada2878012267c97260f5ff`. Po pobraniu z autoryzacją i anonimowo sprawdzono
sumę archiwum i wszystkie 53 plików w obu kopiach.

```bash
set -eu
hash=0f213768356a9ffd49fe1ecd6cfe026d926033438ada2878012267c97260f5ff
mkdir -p .cache
d=$(mktemp -d .cache/verify-pr.XXXXXXXX)
hf buckets cp "hf://buckets/itsoltech/basal-rs/measurements/upstream-305-pr-2026-12-12/$hash/measurement-data.tar.gz" "$d/measurement-data.tar.gz"
echo "$hash  $d/measurement-data.tar.gz" | sha256sum -c -
tar -xzf "$d/measurement-data.tar.gz" -C "$d"
(cd "$d" && sha256sum -c SHA256SUMS)
root=$d/reports/upstream-305-pr-2026-12-12
for t in mini nano fp16 media; do
  for f in bench systemone; do
    cmp "$root/before/$t/$f.jsonl" "$root/after/$t/$f.jsonl"
  done
  basal compare --a "$root/before/$t" --b "$root/after/$t" --out "$d/$t.json"
done
```
