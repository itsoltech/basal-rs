# Metal na M1 Pro. Krótkie teksty w Omni 2.0 Nano i Pico

21 grudnia 2026 r. sprawdziliśmy wykonanie na GPU Apple M1 Pro z 32 GiB
pamięci współdzielonej. **Nano zachował 48/48 decyzji w BF16 i 48/48
w FP16. Pico zachował 56/56 w FP32.** W każdym z tych porównań z upstream FP32
zgadzały się tokeny, permutacje, identyfikatory liter oraz wybory przed
kalibracją i po niej. W Nano zgadzały się też maski dwukierunkowe.
Dwie precyzje Nano sprawdziliśmy na tych samych wejściach.

W Nano mniejszą maksymalną różnicę prawdopodobieństwa po kalibracji uzyskaliśmy
w FP16 (0,69 pkt proc.) niż w domyślnym BF16 (3,07 pkt proc.). To podstawa
do sprawdzenia `--dtype f16` na własnych danych. Ustawień domyślnych nie zmieniamy.

## Wyniki

Δ oznacza największą bezwzględną różnicę względem referencji dla dowolnej
opcji. W kolumnach prawdopodobieństw podajemy różnice na skali 0–1.
Kolumna zgodności dotyczy zarówno surowego, jak i kalibrowanego argmax.

| Model i precyzja | Zestaw | Zgodność | Δ logitu | Δ p | Δ p po kalibracji |
|---|---|---:|---:|---:|---:|
| Nano BF16 | bench | 44/44 | 0,265896 | 0,03224593 | 0,03074121 |
| Nano BF16 | System One | 4/4 | 0,164347 | 0,00991386 | 0,00834733 |
| Nano FP16 | bench | 44/44 | 0,054147 | 0,00723210 | 0,00692499 |
| Nano FP16 | System One | 4/4 | 0,037252 | 0,00189012 | 0,00159222 |
| Pico FP32 | bench | 44/44 | 0,00001981 | 0,00000495 | 0,00000450 |
| Pico FP32 | System One | 12/12 | 0,00001181 | 0,00000113 | 0,00000069 |

Sprawdziliśmy też, czy największe prawdopodobieństwo w wierszu wynosiło
co najmniej 0,90. W żadnej z trzech konfiguracji odpowiedź na to pytanie
nie zmieniła się względem FP32, zarówno przed kalibracją, jak i po niej.
To kontrola jednego progu na małej próbie.

W Pico wystąpiła różnica w metadanych. Silnik nie mógł zweryfikować
powiązania pliku kalibracji z checkpointem i zwracał `unvalidated`.
W pierwszych trzech żądaniach System One stara referencja pomijała to pole
w ośmiu odpowiedziach oraz podawała `validated` dla `action`.
Zgodność argmax nie potwierdza gwarancji kalibracji ani identyczności JSON.

## Zakres i obciążenie

- Nano działał z `--table-offload on`. Metal czytał potrzebne wiersze z pliku.
  Z referencji wzięliśmy 44 pytania oraz żądania `multi`, `nfd` i `tokens`.
  Najdłuższe wejście miało 192 tokeny. Pominęliśmy `fallback` z 4226 tokenami.
- Dla Pico najpierw sprawdziliśmy 6 pytań. Wszystkie decyzje były zgodne.
  Limit 240 s przerwał kolejny eksport po zapisaniu 44 pytań i 10 odczytów
  z trzech żądań. Dołączyliśmy dwa odczyty z osobnego uruchomienia
  `pico-unicode` i porównaliśmy cały komplet. Pierwszej szóstki nie liczymy
  drugi raz. Maksymalna długość wyniosła 357 tokenów.
- Szczytowy RSS procesu eksportu wyniósł 4,23 GiB w Nano BF16, 2,20 GiB
  w Nano FP16 i 3,32 GiB w obu częściach pełnego porównania Pico.
  RSS procesu nie mierzy wszystkich alokacji GPU. Presja pamięci pozostała
  na normalnym poziomie. Nie przybyło stron wysłanych do swapu.
- Próba nie obejmuje oceny opóźnień serwera, obciążenia równoległego,
  długich dokumentów, mediów, Cortex, pozostałych modeli Omni ani Bielika.
  Nie wyznacza minimalnej wymaganej pojemności pamięci.

## Jak powtórzyć porównanie

Wersja silnika to [`edd82926`](https://github.com/itsoltech/basal-rs/commit/edd8292641596ea7fd1dad44c70faaf28dc949c4),
Rust 1.95.0 i Candle 0.11.0. Użyliśmy kompilacji arm64 na macOS 27.0.1,
profilu release bez LTO i informacji debugowania. Jeden proces wykonywał
eksport jednego modelu. Nie uruchamialiśmy serwera. Opcja `--upstream`
wybiera format żądań w eksporcie.

| Model | Rewizja Hugging Face | SHA-256 model.safetensors |
|---|---|---|
| Remek/basal-omni-pico | `a959cef1ea65fb4824e86df3d9d6b38a0db0f4a9` | `ac52f85bf4af603b2d2408d314e9c1bb59e351884f7cacd72464c49dca9149e9` |
| Remek/basal-omni-2.0-nano | `bac6fe4106361459088a42e6038106f6993b9802` | `3c0871d1e99f47d280f3ef127595b2017754157b584f81232ca21177d9ed0bd3` |

Wykorzystaliśmy zapisane wcześniej wyniki upstreamu przy jednej kolejności opcji.
[Pico](../pico-rtx4060-2026-10-26/README.md) ma referencję eager FP32 na CUDA
z wersji 2.4.0 (`615fe321`), a [Nano](../upstream-305-2026-12-12/README.md)
eager FP32 na CPU z wersji 3.0.5 (`88d44344`). Oba raporty zawierają adresy
archiwów wejściowych i ich sumy SHA-256. Po weryfikacji i rozpakowaniu
ustaw `PICO_REF` na `reports/pico-rtx4060-2026-10-26/reference-fp32-o1`,
`NANO_REF` na `reports/upstream-305-2026-12-12/refs/nano-wide`,
a `PICO` i `NANO` na katalogi odpowiednich wag.

```sh
set -eu
export CARGO_INCREMENTAL=0 CARGO_PROFILE_RELEASE_DEBUG=0
export RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
nice -n 15 cargo build --locked --release -p basal-cli --bin basal -j1
basal=target/release/basal
d=$(mktemp -d)
mkdir "$d/nano-ref"
cp "$NANO_REF/bench.jsonl" "$d/nano-ref/"
head -n 3 "$NANO_REF/systemone.jsonl" > "$d/nano-ref/systemone.jsonl"
run_export() {
  model=$1 ref=$2 name=$3
  shift 3
  nice -n 15 "$basal" export --model "$model" --inputs "$ref" --orders 1 \
    --batching single --upstream --out "$d/$name" "$@"
  "$basal" compare --a "$ref" --b "$d/$name" --out "$d/$name.json"
}
run_export "$NANO" "$d/nano-ref" nano --dtype auto --table-offload on
run_export "$NANO" "$d/nano-ref" nanof16 --dtype f16 --table-offload on
mkdir "$d/pico1" "$d/pico2" "$d/pico6"
head -n 6 "$PICO_REF/bench.jsonl" > "$d/pico6/bench.jsonl"
: > "$d/pico6/systemone.jsonl"
cp "$PICO_REF/bench.jsonl" "$d/pico1/"
head -n 3 "$PICO_REF/systemone.jsonl" > "$d/pico1/systemone.jsonl"
: > "$d/pico2/bench.jsonl"
tail -n 1 "$PICO_REF/systemone.jsonl" > "$d/pico2/systemone.jsonl"
run_export "$PICO" "$d/pico6" pico-smoke --dtype auto
run_export "$PICO" "$d/pico1" pico-main --dtype auto
run_export "$PICO" "$d/pico2" pico-last --dtype auto
mkdir "$d/pico"
cp "$d/pico-main/bench.jsonl" "$d/pico/"
cat "$d/pico-main/systemone.jsonl" "$d/pico-last/systemone.jsonl" > "$d/pico/systemone.jsonl"
"$basal" compare --a "$PICO_REF" --b "$d/pico" --out "$d/pico.json"
```

Polecenia rozdzielają Pico na dwa wywołania z góry, aby odtworzyć podział
bez wymuszania przerwania procesu. Do kontroli zasobów próbkowaliśmy
`vm_stat`, `sysctl`, `df` i komunikaty termiczne systemu. Suma stron
wolnych i plikowych jest wskaźnikiem orientacyjnym. Nie wszystkie strony
plikowe można natychmiast odzyskać.

## Dane liczbowe i weryfikacja

[Publiczne archiwum](https://huggingface.co/buckets/itsoltech/basal-rs/resolve/measurements/metal-m1-pr44-2026-12-21/5108e6240a1c82f6a283fc4dbf115751804f3e6e3c67892d73bd8de0b8dca5c1/measurement-data.tar.gz)
ma 31 587 bajtów. Przy pobraniu z autoryzacją i anonimowo potwierdziliśmy
SHA-256 archiwum, 7/7 sum plików i wynik ponownego przeliczenia.

- URI `hf://buckets/itsoltech/basal-rs/measurements/metal-m1-pr44-2026-12-21/5108e6240a1c82f6a283fc4dbf115751804f3e6e3c67892d73bd8de0b8dca5c1/measurement-data.tar.gz`
- SHA-256 `5108e6240a1c82f6a283fc4dbf115751804f3e6e3c67892d73bd8de0b8dca5c1`

Katalog `reports/metal-m1-pr44-2026-12-21/` w archiwum zawiera
`pairs/{nano,nanof16,pico,pico6}.json`. Kolejne wiersze odpowiadają
kolejności w pytaniach bench oraz kolejności elementów `items` w System One.
Każdy wiersz zawiera logity liter, surowe i kalibrowane prawdopodobieństwa
dla referencji i dla Metal. Pole `compare` zachowuje liczniki z `basal compare`
i maksymalne różnice. Plik `resources.json` zawiera statystyki procesów,
w tym przerwanego wywołania. `audit.py` przelicza zgodność, różnice
i przejścia przez próg z zapisanych wektorów. Porównanie samych tokenów
wymaga odtworzenia eksportu z pierwotnych wejść.

```sh
set -eu
key=metal-m1-pr44-2026-12-21
sha=5108e6240a1c82f6a283fc4dbf115751804f3e6e3c67892d73bd8de0b8dca5c1
cd "$(mktemp -d)"
hf buckets cp "hf://buckets/itsoltech/basal-rs/measurements/$key/$sha/measurement-data.tar.gz" data.tar.gz
echo "$sha  data.tar.gz" | shasum -a 256 -c -
tar -xzf data.tar.gz
shasum -a 256 -c SHA256SUMS
python3 -I "reports/$key/audit.py" "reports/$key" > result.json
cmp result.json "reports/$key/summary.json"
```
