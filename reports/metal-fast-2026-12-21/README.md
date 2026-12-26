# Metal na M1 Pro. Czas odpowiedzi Pico i Omni 2.0 Nano

21 grudnia 2026 r. na krótkich tekstach po rozgrzewce uzyskaliśmy
**14,00–14,68× dla Pico FP32, 1,92–2,51× dla Nano BF16 i 1,86–2,47×
dla Nano FP16**. We wszystkich 12 porównaniach najwolniejsza odpowiedź
nowej wersji była szybsza od najszybszej odpowiedzi bazowej tej samej
konfiguracji. Obie pary pomiarów dały ten sam kierunek zmiany.

W odrębnym porównaniu z upstream FP32 zgadzało się 56/56 decyzji w Pico
i 48/48 w każdej precyzji Nano. Zmieniły się prawdopodobieństwa. W Nano
FP16 wzrosła maksymalna różnica względem referencji, choć pozostała mniejsza
niż w BF16. Zachowujemy domyślne precyzje. Wybór FP16 dla Nano warto
sprawdzić na danych aplikacji.

## Jak czytać pomiar

Porównaliśmy `e6c4582c` (A) i `0541d8cc` (B) na MacBooku Pro z Apple M1 Pro,
32 GiB pamięci współdzielonej i macOS 27.0.1. Obie binarki powstały z tego
samego pliku zależności, kompilatorem Rust 1.95.0 na arm64. Użyliśmy profilu
release bez LTO i informacji debugowania oraz dwóch zadań kompilatora.
Każdy proces miał niski priorytet. Komputer był podłączony do zasilania.

Czasy dotyczą pojedynczego wywołania `Engine::decide` w `basal bench-requests`,
łącznie z przygotowaniem pytania i odczytem odpowiedzi. Każde żądanie zawierało
jedno pytanie, dwie opcje i jedną kolejność. Powtarzaliśmy słowo w stanie,
aby cały prompt miał dokładnie 64, 128, 256 lub 512 tokenów. Sprawdziliśmy
długości zwrócone przez silnik. To próba syntetyczna. Jakość mierzyliśmy osobno.

Dla każdej konfiguracji uruchomiliśmy cztery osobne procesy w kolejności
A1, B1, B2, A2. Każdy przetwarzał długości rosnąco. Pierwsze wywołanie każdej
długości służyło do rozgrzewki. Następnie dla Pico zapisaliśmy po trzy czasy,
a dla Nano po pięć. Kolumny A1–A2 podają mediany w procesach. A i B to mediany
wszystkich sześciu lub dziesięciu obserwacji danej wersji. A/B to iloraz tych
median. Zmiana czasu wynosi 100 × (B/A − 1) procent. W pomiarze nie włączaliśmy
profilowania. Czasy nie obejmują ładowania wag ani transportu HTTP.

| Model | Tokeny | A1, ms | B1, ms | B2, ms | A2, ms | A, ms | B, ms | A/B | Zmiana czasu |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pico FP32 | 64 | 1544,8 | 103,86 | 107,72 | 1526,7 | 1537,4 | 107,18 | 14,34× | -93,0% |
| Pico FP32 | 128 | 3004,7 | 205,93 | 207,05 | 2961,0 | 2997,7 | 206,49 | 14,52× | -93,1% |
| Pico FP32 | 256 | 5929,2 | 441,26 | 405,48 | 5936,7 | 5933,0 | 423,68 | 14,00× | -92,9% |
| Pico FP32 | 512 | 11926,5 | 810,29 | 813,52 | 11783,8 | 11899,4 | 810,40 | 14,68× | -93,2% |
| Nano BF16 | 64 | 193,03 | 97,26 | 104,71 | 187,33 | 188,56 | 98,20 | 1,92× | -47,9% |
| Nano BF16 | 128 | 351,40 | 156,92 | 161,16 | 368,27 | 353,76 | 158,09 | 2,24× | -55,3% |
| Nano BF16 | 256 | 715,30 | 288,44 | 324,07 | 721,67 | 721,21 | 291,65 | 2,47× | -59,6% |
| Nano BF16 | 512 | 1444,6 | 570,71 | 590,64 | 1450,2 | 1446,1 | 575,26 | 2,51× | -60,2% |
| Nano FP16 | 64 | 171,21 | 93,65 | 91,75 | 174,32 | 172,26 | 92,41 | 1,86× | -46,4% |
| Nano FP16 | 128 | 310,37 | 145,85 | 146,89 | 310,94 | 310,61 | 146,21 | 2,12× | -52,9% |
| Nano FP16 | 256 | 622,88 | 263,82 | 264,58 | 641,76 | 629,22 | 264,06 | 2,38× | -58,0% |
| Nano FP16 | 512 | 1291,7 | 523,89 | 523,15 | 1292,1 | 1291,9 | 523,52 | 2,47× | -59,5% |

## Pico i rekurencja DeltaNet

W wersji A każda z 18 warstw DeltaNet wykonuje pętlę po tokenach w Rust,
z osobnymi operacjami Candle na stanie FP32. W B kernel `pico_delta_f32`
przetwarza do 64 tokenów naraz. Grupa 32 wątków utrzymuje w rejestrach
128 współczynników jednej kolumny. Zapisuje kolejne wyniki i nowy stan
bez modyfikowania prefiksu, z którego mogą korzystać inne gałęzie.

Dla pierwszego pytania bench (131 tokenów) zebraliśmy w osobnych procesach
po 270 pomiarów z synchronizacją GPU. Na każdy z pięciu etapów przypadało
36 wywołań dla 64 tokenów i 18 dla końcowego fragmentu z trzema tokenami.

| Etap DeltaNet | Suma A, ms | Suma B, ms |
|---|---:|---:|
| Projekcje wejściowe | 5005,38 | 135,17 |
| Konwolucja | 98,43 | 75,03 |
| Przygotowanie | 76,55 | 61,51 |
| Rekurencja | 2861,34 | 35,26 |
| Normalizacja z bramką | 84,55 | 61,13 |

Mediana czasu rekurencji dla 64 tokenów spadła z 76,816 do 0,711 ms.
W A sama pierwsza projekcja trwała 4831,80 ms, w B 5,99 ms. Po wyłączeniu
pierwszej projekcji w obu przebiegach udział rekurencji w sumie pięciu
etapów spadł z 86,85% do 9,74%. Kod pozostałych czterech etapów nie
zmienił się, więc różnic ich czasów nie przypisujemy zmianie rekurencji.
Profil obejmuje tylko część modelu.
Wnioski o czasie odpowiedzi opieramy na osobnych pomiarach po rozgrzewce.

## Nano i pozycja odczytu

W Nano warstwy od 16. do 35. korzystają z kluczy i wartości obliczonych
wcześniej. Po attention w 15. warstwie wersja B zachowuje tylko wiersz
odpowiedzi, jego pozycję i odpowiadający mu wiersz dodatkowych osadzeń.
Warstwy końcowe nadal widzą wszystkie potrzebne klucze i wartości.
Osiem głów zapytań korzysta ze wspólnej macierzy kluczy i wspólnej
macierzy wartości. Odpada powielanie obu macierzy dla każdej głowy.

Ścieżka `nano-last-token.v1` obejmuje od 2 do 512 tokenów, pojedynczy
tekst dwukierunkowy, BF16 lub FP16. Limit odpowiada oknu przesuwnemu Nano.
Pomiar dotyczy `--table-offload on`. Oba modele korzystają z nowej ścieżki
przy `--inference-mode auto --kernels fused` z adaptacyjnym planem.
`--kernels candle` albo `--inference-mode accurate` zachowuje dotychczasowe
obliczenia. Wybór ścieżki trafia do sygnatury planu, bo zmieniają się
zaokrąglenia. Pico używa `pico-deltanet.v1` w FP32.

## Wyniki względem upstream FP32

Powtórzyliśmy [porównanie krótkich tekstów](../metal-m1-pr44-2026-12-21/README.md)
na wersji B. Użyliśmy tych samych wejść, opcji i referencji eager FP32
z upstream 2.4.0 na CUDA dla Pico i 3.0.5 na CPU dla Nano. Pico obejmuje
44 pytania i 12 odczytów System One do 357 tokenów. Obie precyzje Nano
mają te same 44 pytania i 4 odczyty do 192 tokenów. W każdym porównaniu
zgadzały się tokeny, permutacje i identyfikatory liter. Nie było braków.
Δ to maksymalna różnica bezwzględna po wszystkich opcjach. Dla
prawdopodobieństw podajemy wartości w skali 0–1.

| Model | Zbiór | Decyzje surowe i po kalibracji | Maks. Δ logitu | Maks. Δp | Maks. Δp po kalibracji |
|---|---|---:|---:|---:|---:|
| Pico FP32 | bench | 44/44 | 0,00001612 | 0,00000447 | 0,00000411 |
| Pico FP32 | System One | 12/12 | 0,00001331 | 0,00000107 | 0,00000101 |
| Nano BF16 | bench | 44/44 | 0,28599401 | 0,02619350 | 0,02500802 |
| Nano BF16 | System One | 4/4 | 0,16669289 | 0,00774550 | 0,00652212 |
| Nano FP16 | bench | 44/44 | 0,05095442 | 0,00846106 | 0,00809941 |
| Nano FP16 | System One | 4/4 | 0,03360911 | 0,00167120 | 0,00140780 |

Względem pierwszego raportu maksymalna Δp po kalibracji w Nano BF16
spadła z 3,07 do 2,50 pkt proc., choć maksymalna Δ logitu wzrosła
z 0,266 do 0,286. W Nano FP16 maksymalna Δp po kalibracji wzrosła z 0,69
do 0,81 pkt proc. W Pico dla pytań bench spadła z 0,00000450 do 0,00000411,
a dla System One wzrosła z 0,00000069 do 0,00000101 na skali 0–1.

Dla każdego wiersza sprawdziliśmy też, czy najwyższe prawdopodobieństwo
wynosi co najmniej 0,90. W żadnej konfiguracji wynik tego porównania
nie zmienił się względem referencji przed kalibracją ani po niej. Próba
nie potwierdza zgodności bitowej ani gwarancji progów dla innych danych.
W Pico pozostaje zastrzeżenie o niezweryfikowanym powiązaniu kalibracji
z checkpointem z pierwszej sesji.

Nie badaliśmy jakości na 512 tokenach, pracy serwera pod obciążeniem,
długich dokumentów, mediów ani pozostałych modeli. Wyniki dotyczą jednego
M1 Pro. Nie wyznaczyliśmy minimalnej pamięci.

## Pamięć

Szczytowy RSS procesu w GiB, w kolejności pomiarów czasu odpowiedzi.

| Model | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Pico FP32 | 3,318 | 3,318 | 3,318 | 3,318 |
| Nano BF16 | 4,257 | 4,243 | 4,276 | 4,314 |
| Nano FP16 | 3,366 | 2,820 | 3,361 | 3,712 |

RSS nie obejmuje wszystkich alokacji GPU. Między procesami zmienia się też
stan pamięci podręcznej plików. W Pico widok stanu utrzymuje przy życiu
również wyniki ostatniego fragmentu, do 0,5 MiB dodatkowo na warstwę
DeltaNet dla 64 tokenów. Presja pamięci pozostawała normalna. Nie przybyło
stron wysłanych do swapu i nie było ostrzeżeń termicznych.

## Jak powtórzyć pomiar

Użyliśmy identycznych rewizji i sum wag, referencji FP32, wersji Rusta
oraz kompilacji release jak w [pierwszym porównaniu Metal](../metal-m1-pr44-2026-12-21/README.md).
Zbuduj kolejno `e6c4582c` i `0541d8cc`. Zapisz ścieżki bezwzględne do
binarek odpowiednio w `A` i `B`, do modeli w `PICO` i `NANO`, a do katalogu
tego raportu w rozpakowanym archiwum w `data`. Poniższe polecenia uruchamiają
modele pojedynczo. Przed każdym uruchomieniem sprawdź dostępną pamięć i dysk.
Na używanym komputerze pracę nadzorował osobny proces, który mógł ją przerwać
przy presji pamięci, wzroście swapu, ostrzeżeniach termicznych albo spadku
wolnego miejsca na dysku poniżej 60 GiB.

```sh
set -eu
unset BASAL_HOST_TIMING
export RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
d=$(mktemp -d)
measure() {
  name=$1 model=$2 inputs=$3 reps=$4
  shift 4
  for run in A1 B1 B2 A2
  do
    case "$run" in
      A*) engine=$A ;;
      B*) engine=$B ;;
    esac
    nice -n 15 "$engine" bench-requests --model "$model" --orders 1 \
      --requests "$data/inputs/$inputs.jsonl" --batching single --reps "$reps" \
      --out "$d/$name-$run.json" "$@"
  done
  python3 -I "$data/latency.py" "$name" "$d/$name-A1.json" "$d/$name-B1.json" \
    "$d/$name-B2.json" "$d/$name-A2.json"
}
measure pico "$PICO" pico 3 --dtype auto
measure nano "$NANO" nano 5 --dtype auto --table-offload on
measure nanof16 "$NANO" nano 5 --dtype f16 --table-offload on
```

Porównanie z upstream wykonaj poleceniami `export` i `compare` z pierwszego
raportu, ustawiając `basal=$B`. Dla Pico można przekazać od razu pełny
katalog `PICO_REF`. Dla profilu skopiuj tylko pierwszy wiersz
`PICO_REF/bench.jsonl`, utwórz pusty `systemone.jsonl` i wykonaj eksport
osobno dla obu binarek z `BASAL_HOST_TIMING=1`. Zapisz ze standardowego
wyjścia diagnostycznego wiersze z polem `qwen35_stage`.

## Dane pomiarowe

Archiwum ma 40 495 bajtów. Przy pobraniu z logowaniem i anonimowo
potwierdziliśmy SHA-256 archiwum, wszystkie 15 sum plików i wynik
ponownego przeliczenia `summary.json`.

- URI `hf://buckets/itsoltech/basal-rs/measurements/metal-fast-2026-12-21/758616f20e08c4c0fe5c7eaa9f5705ed934a6d07bb66605014b92c3b7c3d84d4/measurement-data.tar.gz`
- SHA-256 `758616f20e08c4c0fe5c7eaa9f5705ed934a6d07bb66605014b92c3b7c3d84d4`

W katalogu `reports/metal-fast-2026-12-21/` znajdziesz syntetyczne żądania
w `inputs/`, czasy w milisekundach w `latency/` i pary wektorów z referencji
oraz wersji B w `pairs/`. Kolejność odpowiada pytaniom bench i elementom
`items` System One. W każdym wierszu są logity, surowe i kalibrowane
prawdopodobieństwa. Liczniki tokenizacji pochodzą z `basal compare`.
Ponowna kontrola tokenów wymaga eksportu. Pliki `pico-base.json`
i `pico-trial.json` zawierają próbki profilu. `resources.json` zawiera
statystyki pamięci. Skrypty `latency.py` i `numeric.py` wydzielają dane
liczbowe z pomiaru czasu oraz eksportu z porównaniem. Skrypt `audit.py`
przelicza mediany, wyniki profili, zgodność decyzji, maksymalne różnice
i zmiany względem progu 90%.

```sh
set -eu
key=metal-fast-2026-12-21
sha=758616f20e08c4c0fe5c7eaa9f5705ed934a6d07bb66605014b92c3b7c3d84d4
cd "$(mktemp -d)"
hf buckets cp "hf://buckets/itsoltech/basal-rs/measurements/$key/$sha/measurement-data.tar.gz" data.tar.gz
echo "$sha  data.tar.gz" | shasum -a 256 -c -
tar -xzf data.tar.gz
shasum -a 256 -c SHA256SUMS
data=$PWD/reports/$key
python3 -I "$data/audit.py" "$data" > result.json
cmp result.json "$data/summary.json"
```
