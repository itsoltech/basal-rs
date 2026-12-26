# Drugi pomiar Nano i Pico na M1 Pro

21 grudnia 2026 r. Porównaliśmy kolejne zmiany w Metal z wersją po
[pierwszej rundzie](../metal-fast-2026-12-21/README.md).
Zostawiliśmy `nano-last-token.v2` i `pico-deltanet.v3`. Przy jednym pytaniu
i 64–512 tokenach mediana czasu odpowiedzi spadła o **13,3–21,2% w Nano BF16**,
**14,8–18,5% w Nano FP16** oraz **15,0–19,5% w Pico FP32**.
Na każdej z czterech długości wszystkie czasy wybranych wariantów były
krótsze od wszystkich czasów odpowiadającej im bazy.

W Pico z czterema pytaniami o wspólny tekst czas całego żądania spadł
o **13,6% i 16,6%**. Pierwszą próbę (`pico-deltanet.v2`) odrzuciliśmy,
bo w tym samym układzie wydłużała czas o 88,9% i 7,0%.
Oznaczenia v2 i v3 w tym raporcie dotyczą ścieżek Metal.
Profil modelu Pico pozostaje w wersji 4.

Wszystkie wybory zgodziły się z upstream FP32. W Nano wyniki liczbowe
eksportu pokrywają się też z poprzednią wersją. W Pico v3 różnią się
we wszystkich 56 odczytach. Maksymalna różnica prawdopodobieństwa po
kalibracji względem FP32 wzrosła z 0,00000411 do 0,00000948.

## Metoda

Wersja A to `0541d8cc` z [pierwszego pomiaru czasu](../metal-fast-2026-12-21/README.md).
Literą B oznaczamy wariant badany w danej serii. Dla Nano v2 i pierwszej
próby Pico v2 był to `0bd0e029`. Dla Pico v3 był to `432cc536`.
W tym ostatnim commicie zmieniliśmy tylko Pico, więc pomiar Nano pochodzi
z wcześniejszej binarki. Dla Pico v3 powtórzyliśmy także pomiar bazy A.
Wszystkie binarki kompilowaliśmy dla arm64 na MacBooku Pro
z Apple M1 Pro, 32 GiB pamięci współdzielonej i macOS 27.0.1. Użyliśmy
Rusta 1.95.0, Candle 0.11.0 i profilu release bez LTO i informacji debugowania.
Komputer był podłączony do zasilania. Pracował jeden proces modelu naraz,
z obniżonym priorytetem.

`basal bench-requests` mierzy czas `Engine::decide` z przygotowaniem pytania
i odczytem odpowiedzi. Każde żądanie zawierało jedno pytanie z dwiema opcjami
w jednej kolejności. Liczbę powtórzeń słowa w tekście dobraliśmy tak, aby
po tokenizacji całe wejście miało 64, 128, 256 lub 512 tokenów. Użyliśmy
`--batching single`. Nano w obu precyzjach czytało tabele z hosta
(`--table-offload on`). Domyślną precyzją Nano jest BF16, a Pico FP32.

Dla każdej konfiguracji uruchomiliśmy kolejno cztery procesy A1, B1, B2, A2.
Każdy z nich przechodził przez długości w kolejności rosnącej.
Po jednej rozgrzewce dla danej długości następowało pięć pomiarów.
Kolumny A1–A2 to mediany w procesach. A i B to mediany dziesięciu czasów
dla danej wersji. A/B jest ilorazem median, a zmiana czasu wynosi
100 × (B/A − 1) procent. Nie wliczaliśmy ładowania wag ani transportu HTTP.
Profilowanie było wyłączone. Krótka próba na syntetycznych tekstach mierzy
opóźnienie przy jednym kliencie.

## Pojedyncze pytanie

Pico v2 i v3 mają osobne pomiary bazy. Dla 64 tokenów mediana A zmieniła się
z 107,70 do 116,21 ms między seriami. Zysk każdej wersji oceniamy względem
bazy w tym samym wierszu. Procenty obliczamy przed zaokrągleniem median.

| Model | Tokeny | A1, ms | B1, ms | B2, ms | A2, ms | A, ms | B, ms | A/B | Zmiana czasu |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pico FP32 v2 | 64 | 108,55 | 103,21 | 107,70 | 106,27 | 107,70 | 103,42 | 1,04× | -4,0% |
| Pico FP32 v2 | 128 | 217,40 | 172,46 | 189,74 | 205,99 | 211,99 | 179,97 | 1,18× | -15,1% |
| Pico FP32 v2 | 256 | 430,15 | 314,11 | 312,42 | 406,61 | 409,05 | 313,89 | 1,30× | -23,3% |
| Pico FP32 v2 | 512 | 840,41 | 628,85 | 628,67 | 856,97 | 854,15 | 628,71 | 1,36× | -26,4% |
| Pico FP32 v3 | 64 | 116,23 | 99,14 | 96,26 | 115,94 | 116,21 | 98,78 | 1,18× | -15,0% |
| Pico FP32 v3 | 128 | 225,48 | 192,24 | 173,28 | 227,62 | 227,61 | 190,54 | 1,19× | -16,3% |
| Pico FP32 v3 | 256 | 441,44 | 374,09 | 344,10 | 438,42 | 440,18 | 354,55 | 1,24× | -19,5% |
| Pico FP32 v3 | 512 | 887,42 | 755,87 | 698,14 | 883,88 | 887,41 | 733,62 | 1,21× | -17,3% |
| Nano BF16 | 64 | 102,61 | 89,11 | 88,66 | 102,33 | 102,39 | 88,72 | 1,15× | -13,3% |
| Nano BF16 | 128 | 167,01 | 136,37 | 135,59 | 164,82 | 164,84 | 136,36 | 1,21× | -17,3% |
| Nano BF16 | 256 | 304,15 | 247,99 | 235,90 | 304,00 | 304,07 | 242,95 | 1,25× | -20,1% |
| Nano BF16 | 512 | 608,50 | 483,28 | 460,98 | 599,87 | 600,85 | 473,27 | 1,27× | -21,2% |
| Nano FP16 | 64 | 108,91 | 80,72 | 86,38 | 91,86 | 100,21 | 85,37 | 1,17× | -14,8% |
| Nano FP16 | 128 | 158,05 | 120,39 | 128,75 | 148,39 | 150,10 | 124,87 | 1,20× | -16,8% |
| Nano FP16 | 256 | 275,69 | 210,84 | 229,68 | 265,11 | 268,26 | 220,39 | 1,22× | -17,8% |
| Nano FP16 | 512 | 532,76 | 418,98 | 451,29 | 530,94 | 532,69 | 434,34 | 1,23× | -18,5% |

## Nano

Nano BF16 i FP16 (`nano-last-token.v2`) zachowuje odczyt tylko ostatniej
pozycji po wytworzeniu ostatniej pary K/V. W warstwach z ośmioma głowami
zapytań i jedną głową K/V mnoży zapytania ze wszystkich pozycji i głów
przez wspólne macierze. Unika ośmiokrotnego powielania K/V. Warstwy
przesuwne korzystają z jednej maski przyczynowej dla całego wejścia,
warstwy globalne widzą cały tekst. Dotyczy to jednego dwukierunkowego
tekstu bez dopełnienia i mediów, od 2 do 512 tokenów.

Ścieżki Nano i Pico działają na Apple Silicon z `--kernels fused`, `--inference-mode auto`
i adaptacyjnym planem. Wersje ścieżek wchodzą do sygnatury planu.
Opcja `--kernels candle` wyłącza obie rundy zmian. Do powtórzenia tego porównania
potrzebna jest binarka wersji A.

## Skąd regresja przy kilku pytaniach

W pierwszej próbie Pico (`pico-deltanet.v2`, `0bd0e029`) wydłużyliśmy fragment
z 64 do 256 tokenów dla wejść do 512 tokenów. Dla jednego pytania większe
fragmenty zmniejszyły liczbę wywołań projekcji i konwersji wag. Zysk
był największy przy 512 tokenach. Przy 64 tokenach zakresy czasów się
pokrywały, a druga seria B była wolniejsza od drugiej serii A.

W trybie `--batching tree` kilka pytań o ten sam tekst korzysta ze wspólnego
stanu po pełnych fragmentach prefiksu. Cztery pytania po 224 tokeny
nie mają nawet jednego pełnego fragmentu po 256 tokenów do podziału.
Czas odpowiedzi całego żądania wzrósł z 649,26 do 1226,73 ms.
Dla czterech pytań po 384 tokeny wzrósł z 997,60 do 1066,92 ms.
Obie serie potwierdziły regresję. Dlatego wycofaliśmy zmianę długości.

W drugiej próbie Pico (`pico-deltanet.v3`) zachowaliśmy 64 tokeny na fragment.
Dla wejść do 512 tokenów jeden kernel Metal wykonuje czteropunktową
konwolucję i SiLU. Do normalizacji przed bramką używamy RMSNorm z Candle
w FP32. W obu próbach głowy uwagi krótkich wejść liczą się razem.
Dla dłuższego wejścia pozostaje dotychczasowy sposób obliczeń.
Jeśli w jednym drzewie część wejść przekracza 512 tokenów, a część
mieści się w tym limicie, wersja v3 liczy je od początku, aby nie
łączyć stanów z różnych ścieżek obliczeń. Taki układ może być wolniejszy.

W osobnym pomiarze drzewa użyliśmy trzech powtórzeń po rozgrzewce w każdym
procesie. A i B to mediany sześciu czasów. Cztery pytania miały razem 896
lub 1536 tokenów przy osobnym przetwarzaniu. Kolumna „Tokeny drzewa” podaje
długość po wspólnym spakowaniu, bez uwzględnienia wyrównania granic prefiksu.

| Pico | Tokeny na pytanie | Tokeny drzewa | A1, ms | B1, ms | B2, ms | A2, ms | A, ms | B, ms | Zmiana czasu |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v2 | 224 | 302 | 649,19 | 1224,84 | 1227,24 | 649,34 | 649,26 | 1226,73 | 88,94% |
| v2 | 384 | 462 | 998,55 | 1067,41 | 1066,42 | 996,66 | 997,60 | 1066,92 | 6,95% |
| v3 | 224 | 302 | 621,53 | 551,16 | 550,98 | 655,06 | 637,51 | 551,07 | -13,56% |
| v3 | 384 | 462 | 1007,79 | 826,80 | 829,30 | 979,51 | 993,65 | 828,65 | -16,61% |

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
| Pico FP32 v2 | bench | 44/44 | 0,00001612 | 0,00000447 | 0,00000411 |
| Pico FP32 v2 | System One | 12/12 | 0,00001331 | 0,00000107 | 0,00000101 |
| Pico FP32 v3 | bench | 44/44 | 0,00004265 | 0,00000972 | 0,00000948 |
| Pico FP32 v3 | System One | 12/12 | 0,00000860 | 0,00000125 | 0,00000101 |
| Nano BF16 | bench | 44/44 | 0,28599401 | 0,02619350 | 0,02500802 |
| Nano BF16 | System One | 4/4 | 0,16669289 | 0,00774550 | 0,00652212 |
| Nano FP16 | bench | 44/44 | 0,05095442 | 0,00846106 | 0,00809941 |
| Nano FP16 | System One | 4/4 | 0,03360911 | 0,00167120 | 0,00140780 |

W żadnym z tych porównań z upstream nie zmienił się wynik sprawdzenia,
czy największe prawdopodobieństwo osiąga 0,90, ani przed kalibracją,
ani po niej. W Nano maksymalne różnice po kalibracji to nadal 2,50 pkt proc.
w BF16 i 0,81 pkt proc. w FP16. W eksperymentalnym Pico v2 tylko jeden
zestaw liczb różnił się od eksportu A. W Pico v3 dla pytań bench maksymalna
Δ logitu względem FP32 wzrosła z 0,00001612 do 0,00004265. W System One
spadła z 0,00001331 do 0,00000860, a maksymalna surowa Δp wzrosła
z 0,00000107 do 0,00000125. W Pico nadal obowiązuje ostrzeżenie
o niezweryfikowanym powiązaniu kalibracji z checkpointem. Zgodność wyborów
w tej próbie nie potwierdza gwarancji progów dla innych danych.

## Granice długości

Dla 64, 128, 255, 256, 257, 511, 512 i 513 tokenów porównaliśmy też A i B
bezpośrednio na syntetycznych tekstach. Te wejścia nie mają osobnej
referencji upstream. W każdym wariancie zgodziły się tokeny, wybory
i przekroczenia progu 0,90. W Nano w obu precyzjach i w Pico v2 zgodziły
się wszystkie zapisane logity i prawdopodobieństwa. W Pico v3 przy
513 tokenach liczby były identyczne. Na siedmiu krótszych wejściach
różniły się logity. Maksymalne Δ logitu, Δp i Δp po kalibracji wyniosły
odpowiednio 0,00000320, 0,00000049 i 0,00000051.

Nie mierzyliśmy obciążenia serwera, mediów, długich dokumentów ani
mieszanych drzew po obu stronach granicy 512. Próby z czterema pytaniami
dotyczyły czasu odpowiedzi. Porównanie z upstream wykonaliśmy osobno
na zbiorach bench i System One. Wszystkie pomiary pochodzą z jednego M1 Pro.

## Pamięć i dysk

Szczytowy RSS procesu w MiB oraz najmniejsza suma pamięci wolnej
i plikowej w GiB podczas pomiarów czasu. To wskaźnik orientacyjny,
bo nie wszystkie strony plikowe można natychmiast odzyskać.

| Model i tryb | A1 | B1 | B2 | A2 | Min. rezerwa, GiB |
|---|---:|---:|---:|---:|---:|
| Pico v2 single | 3397,75 | 3398,05 | 3398,14 | 3397,75 | 10,092 |
| Pico v2 tree | 3398,05 | 3398,09 | 3398,27 | 3397,09 | 9,396 |
| Pico v3 single | 3397,84 | 3398,14 | 3397,98 | 3398,05 | 11,070 |
| Pico v3 tree | 3397,92 | 3397,94 | 3397,98 | 3397,70 | 10,358 |
| Nano BF16 single | 4385,31 | 4353,80 | 4317,31 | 4359,05 | 11,534 |
| Nano FP16 single | 3178,30 | 3236,06 | 3184,44 | 3227,31 | 11,138 |

Największy RSS w Nano FP16 wzrósł o 8,75 MiB, a w BF16 spadł o 31,51 MiB.
W Pico różnice maksimów nie przekroczyły 1 MiB. RSS nie uwzględnia całego
kosztu pamięci współdzielonej i nie określa minimalnego RAM dla modelu.
W trakcie tych serii na dysku pozostawało co najmniej 74,03 GiB.
Presja pamięci utrzymywała się na poziomie 1, użycie swapu wynosiło
490,44 MiB, licznik stron zapisanych do swapu nie wzrósł.
System nie sygnalizował ostrzeżeń termicznych.

## Dane pomiarowe

Archiwum ma 87 040 bajtów. Przy pobraniu z logowaniem i anonimowo
potwierdziliśmy SHA-256 archiwum, wszystkie 31 sum plików i wynik
ponownego przeliczenia `summary.json`.

- URI `hf://buckets/itsoltech/basal-rs/measurements/metal-second-2026-12-21/1a3655ac1ed848412e5f186df7a979232ae80c955834ba65babc34c58a39946c/measurement-data.tar.gz`
- SHA-256 `1a3655ac1ed848412e5f186df7a979232ae80c955834ba65babc34c58a39946c`

W katalogu `reports/metal-second-2026-12-21/` znajdziesz syntetyczne żądania
w `inputs/`, czasy w milisekundach w `latency/` i pary wektorów z referencji
oraz wersji B w `pairs/`. Kolejność odpowiada pytaniom bench i elementom
`items` System One. W każdym wierszu są logity, surowe i kalibrowane
prawdopodobieństwa. Liczniki tokenizacji pochodzą z `basal compare`.
Ponowna kontrola tokenów wymaga eksportu. W `base/` zapisaliśmy wyniki A
z [poprzedniego archiwum](../metal-fast-2026-12-21/README.md) do porównania
z B. Pliki w `edges/` zawierają pary eksportów A i B dla długości granicznych.
Plik `tree.json` zawiera liczbę tokenów i czasy dla czterech pytań Pico v2.
Katalog `v3/` zawiera odpowiednio `pico.json`, `latency.json`, `edges.json`
i `tree.json` dla Pico v3 oraz skrypty dla tej wersji.
Plik `resources.json` podaje szczyty RSS w kolejności serii i minimalne
rezerwy pamięci oraz dysku w pomiarach czasu.

```sh
set -eu
key=metal-second-2026-12-21
sha=1a3655ac1ed848412e5f186df7a979232ae80c955834ba65babc34c58a39946c
cd "$(mktemp -d)"
hf buckets cp "hf://buckets/itsoltech/basal-rs/measurements/$key/$sha/measurement-data.tar.gz" data.tar.gz
echo "$sha  data.tar.gz" | shasum -a 256 -c -
tar -xzf data.tar.gz
shasum -a 256 -c SHA256SUMS
data=$PWD/reports/$key
python3 -I "$data/audit.py" "$data" > result.json
cmp result.json "$data/summary.json"
```

## Jak powtórzyć pomiar

Użyliśmy identycznych rewizji i sum wag, referencji FP32, wersji Rusta
oraz kompilacji release jak w [pierwszym porównaniu Metal](../metal-m1-pr44-2026-12-21/README.md).
Zbuduj kolejno `0541d8cc`, `0bd0e029` i `432cc536` (u nas z `-j2`).
Po każdej kompilacji zachowaj osobną binarkę. Ustaw `A`, `B` i `C`
na ich ścieżki bezwzględne w podanej kolejności. Ustaw `PICO` i `NANO`
na katalogi wag, `PICO_REF` i `NANO_REF` na katalogi referencji z pierwszego
porównania, a `data` na katalog tego raportu w rozpakowanym archiwum.
Poniższe polecenia uruchamiają modele pojedynczo. Przed każdym uruchomieniem
sprawdź dostępną pamięć i dysk.
Na używanym komputerze pracę nadzorował osobny proces, który mógł ją przerwać
przy presji pamięci, wzroście swapu, ostrzeżeniach termicznych albo spadku
wolnego miejsca na dysku poniżej 60 GiB.

```sh
set -eu
: "${data:?}" "${A:?}" "${B:?}" "${C:?}" "${PICO:?}" "${PICO_REF:?}" "${NANO:?}" "${NANO_REF:?}"
unset BASAL_HOST_TIMING
export RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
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
  python3 -I "$scripts/latency.py" "$name" "$d/$name-A1.json" "$d/$name-B1.json" \
    "$d/$name-B2.json" "$d/$name-A2.json"
}
measure_tree() {
  for run in A1 B1 B2 A2
  do
    case "$run" in
      A*) engine=$A ;;
      B*) engine=$B ;;
    esac
    nice -n 15 "$engine" bench-requests --model "$PICO" --orders 1 \
      --requests "$data/inputs/tree.jsonl" --batching tree --reps 3 \
      --dtype auto --out "$d/tree-$run.json"
  done
  python3 -I "$scripts/tree.py" "$d/tree-A1.json" "$d/tree-B1.json" \
    "$d/tree-B2.json" "$d/tree-A2.json"
}

boundary() {
  name=$1 model=$2 inputs=$3
  shift 3
  cases=$d/inputs-$name
  mkdir "$cases"
  : > "$cases/bench.jsonl"
  python3 -I "$scripts/edges.py" "$name" "$data/inputs/$inputs.jsonl" > "$cases/systemone.jsonl"
  for run in A B
  do
    case "$run" in
      A) engine=$A ;;
      B) engine=$B ;;
    esac
    nice -n 15 "$engine" export --model "$model" --orders 1 --batching single \
      --inputs "$cases" --out "$d/edge-$name-$run" "$@"
  done
  python3 -I "$scripts/edges.py" "$name" "$d/edge-$name-A" "$d/edge-$name-B"
}
compare_export() {
  name=$1 model=$2 ref=$3
  shift 3
  nice -n 15 "$B" export --model "$model" --inputs "$ref" --orders 1 \
    --batching single --upstream --out "$d/$name" "$@"
  "$B" compare --a "$ref" --b "$d/$name" --out "$d/$name.json"
  python3 -I "$scripts/numeric.py" "$name" "$d/$name" "$d/$name.json"
}
pico_series() {
  compare_export pico "$PICO" "$PICO_REF" --dtype auto
  measure pico "$PICO" pico 5 --dtype auto
  measure_tree
  boundary pico "$PICO" pico --dtype auto
}

d=$(mktemp -d)
scripts=$data
pico_series
mkdir "$d/nano-ref"
cp "$NANO_REF/bench.jsonl" "$d/nano-ref/"
head -n 3 "$NANO_REF/systemone.jsonl" > "$d/nano-ref/systemone.jsonl"
for variant in nano nanof16
do
  dtype=auto
  if [ "$variant" = nanof16 ]; then dtype=f16; fi
  compare_export "$variant" "$NANO" "$d/nano-ref" --dtype "$dtype" --table-offload on
  measure "$variant" "$NANO" nano 5 --dtype "$dtype" --table-offload on
  boundary "$variant" "$NANO" nano --dtype "$dtype" --table-offload on
done

# W drugim porównaniu Pico nazwy B1 i B2 oznaczają przebiegi v3.
(
  B=$C
  d=$(mktemp -d)
  scripts=$data/v3
  pico_series
)
```

Skrypt wykonuje eksport przed pomiarem czasu każdej wersji. W sesji
dla Pico v2 wykonaliśmy A1 jeszcze przed kompilacją i eksportem B.
Stan pamięci podręcznej plików przy pierwszym uruchomieniu mógł się różnić.
Każdą długość rozgrzewaliśmy osobno. Skrypt powtarza też eksport A
na granicach dla Pico v3. W sesji użyliśmy ponownie eksportu A z próby Pico v2.

Skrypty zwracają JSON po kompresji zlib i kodowaniu Base64. Wiersze zawierają
rodzaj danych, wariant, przesunięcie znakowe, SHA-256 nieskompresowanych
danych oraz fragment Base64. W archiwum dane są już rozpakowane.
