# Czas odpowiedzi Omni 2.0 Mini i Bielika 3.0 Mini na M1 Pro bez kwantyzacji

21 grudnia 2026 r.

- **Omni Mini BF16** skrócił medianę czasu o 14,96–21,38% przy
  64–512 tokenach. Dla każdej długości najwolniejsza próba B była szybsza
  od najszybszej A. Wszystkie 46 decyzji pozostało zgodnych z FP32.
  Zostawiliśmy zmianę. Pomiar dotyczy tekstu na zweryfikowanych wejściach
  i specjalnie przygotowanej kopii wag.
- **Bielik Mini FP16** zachował wszystkie 48 decyzji względem FP32,
  ale żaden z dwóch wariantów nie przyniósł stabilnego przyspieszenia.
  Przywróciliśmy dotychczasowe obliczenia.

W `9d9fca17` usunęliśmy zmiany Bielika. Na Macu zmierzyliśmy bazę A
i warianty B i C. Oba warianty przeszły Clippy na Metal. Po wycofaniu Bielika
porównaliśmy źródła i ponowiliśmy kontrole na Linuksie. Kod obliczeń
Omni w wersji końcowej jest taki sam jak w mierzonej B.

## Warunki pomiaru

MacBook Pro z M1 Pro i 32 GiB pamięci wspólnej, macOS 27.0.1 arm64,
Metal na urządzeniu 0, Rust 1.95.0 i Candle 0.11.0. Wszystkie wersje zbudowaliśmy w trybie release bez
LTO i symboli debugowania. Bazą A był `d5d9f2471f392dca3a9498b1e49dba2d32b3b967`,
a kandydatem B `e5e97b1a58ce9a211753bf48161173cb433961cf`. Użyliśmy
domyślnego planu adaptacyjnego i jednej kolejności opcji. Bielik pracował
w FP16 po konwersji wag BF16, Omni w BF16 z `--table-offload on`.

Każdy proces `bench-requests` obsługiwał jeden model i po jednym pytaniu
w trybie `single`. Pytania dotyczyły pierwszego słowa w syntetycznych
tekstach o rosnącej długości. Liczby tokenów obejmują szablon i odpowiedzi.
Dla każdej długości po rozgrzewce mierzyliśmy pięć powtórzeń. Mediany
A i B obejmują po dziesięć czasów z dwóch procesów. Zmiana czasu to
`100 × (mediana B / mediana A − 1)`. Do obliczeń użyliśmy pełnej precyzji
median. W tabelach zaokrąglamy czasy do 0,01 ms.
Ujemny wynik oznacza krótszy czas. Czasy pomijają ładowanie wag
i profilowanie. Próby nie określają przepustowości serwera, czasu zimnego
startu, wydajności wielu pytań, pracy z mediami ani minimalnej ilości RAM.

### Porównanie z upstream FP32

Do `basal export --upstream` i `basal compare` użyliśmy osobnych danych
z referencji CPU. [Wersja 3.0.5](../upstream-305-2026-12-12/README.md)
dostarczyła 44 przykłady bench Bielika i pierwsze trzy żądania System One
z `mini-wide` (cztery odczyty) oraz jedno żądanie z `omni-mini-cpu-1`
(dwa odczyty). Dla 44 przykładów bench Omni użyliśmy
[referencji 3.0.7](../omni-307-rtx4060-2026-12-20/README.md) z wagami
rozwijanymi warstwami do FP32. Porównaliśmy logity i skalibrowane
prawdopodobieństwa z `bench/fp32-mini-stream.jsonl`. Surowe wartości
i temperatury pochodzą z tego samego pełnego eksportu. Skrypt `refs.py`
łączy te liczby z wejściami `nano-wide`. Wszystkie 44 rekordy odtworzyliśmy
dokładnie, łącznie z promptami, maskami i tokenami. Zakres długości
referencji wyniósł 80–185 tokenów dla Bielika i 87–192 dla Omni.

W tabeli podajemy największe różnice bezwzględne między Metal i FP32.
Zgodność dotyczy tokenizacji oraz wyboru odpowiedzi przed kalibracją
i po niej. Nie mierzy trafności względem etykiet. Dodatkowo sprawdziliśmy,
czy najwyższe prawdopodobieństwo osiąga 0,90. Jest to próg pomocniczy
niezależny od progów certyfikowanych modelu.

| Model | Zbiór | Zgodne | Δ logitu | Δp surowe | Δp kalibrowane |
|---|---|---:|---:|---:|---:|
| Bielik A | bench | 44/44 | 0,0319516 | 0,0155096 | 0,0146487 |
| Bielik A | System One | 4/4 | 0,0164664 | 0,0000403 | 0,0000823 |
| Bielik B | bench | 44/44 | 0,0317273 | 0,0121416 | 0,0114619 |
| Bielik B | System One | 4/4 | 0,0124438 | 0,0000381 | 0,0000777 |
| Bielik C | bench | 44/44 | 0,0317273 | 0,0065182 | 0,0061532 |
| Bielik C | System One | 4/4 | 0,0124438 | 0,0000569 | 0,0000777 |
| Omni A | bench | 44/44 | 0,1399768 | 0,0098404 | 0,0090485 |
| Omni A | System One | 2/2 | 0,0407921 | 0,0000515 | 0,0000866 |
| Omni B | bench | 44/44 | 0,1655198 | 0,0051111 | 0,0059189 |
| Omni B | System One | 2/2 | 0,0538611 | 0,0001132 | 0,0001792 |

W żadnym z tych porównań z FP32 ani w dodatkowych próbach granicznych
pomiędzy wersjami Metal nie zmienił się wynik sprawdzenia progu 0,90.

## Czas odpowiedzi w milisekundach

### Omni Mini BF16

W A działa `mini-last-token.v1` z poprzedniej rundy. W B
(`mini-last-token.v2`) nowe kernele dotyczą pojedynczego tekstu
dwukierunkowego od 2 do 512 tokenów, bez mediów, przesunięcia
i dopełnienia. Jeden kernel wykonuje RMSNorm na ciągłych wierszach
o szerokości 256, 512 lub 2560. Sumuje kwadraty i stosuje skalę
oraz wagę w FP32. Wynik zapisuje w BF16. Drugi łączy GELU i mnożenie
w MLP, zachowując zaokrąglenie do BF16 między tymi operacjami.
W obu wersjach 18 ostatnich warstw aktualizuje tylko pozycję odpowiedzi.

| Tokeny | A1 | B1 | B2 | A2 | A | B | Zmiana czasu |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 204,47 | 174,73 | 173,63 | 205,25 | 204,59 | 173,97 | −14,96% |
| 128 | 362,10 | 299,21 | 302,24 | 363,65 | 363,29 | 299,38 | −17,59% |
| 256 | 675,77 | 552,15 | 544,73 | 688,03 | 685,95 | 546,31 | −20,36% |
| 512 | 1370,23 | 1088,51 | 1083,17 | 1403,29 | 1381,09 | 1085,84 | −21,38% |

Na 44 przykładach bench maksymalna różnica prawdopodobieństwa
po kalibracji względem FP32 zmalała z 0,905 do 0,592 pkt proc.
W dwóch odczytach System One wzrosła z 0,009 do 0,018 pkt proc.
Największa różnica logitu wzrosła w obu zbiorach.
Pomiędzy samymi wersjami Metal maksymalna różnica prawdopodobieństwa
wyniosła 0,835 pkt proc. przed kalibracją i 0,773 pkt proc. po niej.

Dla 64, 128, 255, 256, 257, 511, 512 i 513 tokenów obie wersje
uzyskały identyczne tokeny i decyzje. Największa różnica logitu
wyniosła 0,095633, surowego prawdopodobieństwa 0,000115,
a skalibrowanego 0,000192. Przy 513 tokenach obie wersje wykonały
obliczenia ogólne i wszystkie zapisane liczby były identyczne.

### Zakres próby Omni

W [poprzedniej sesji](../metal-mini-2026-12-21/README.md) zabrakło
miejsca na powtórzenia z kompletem wag tekstowych przy wymaganej
rezerwie dysku. W tej próbie obie wersje czytały tę samą, tymczasową
kopię do pomiarów. **Kopia jest poprawna tylko dla sprawdzonych wejść.**
Do zwykłej inferencji używaj pełnego modelu wydawcy.

Skrypt `fixture.py` sprawdza SHA-256 całego strumienia i wydziela 665
tensorów tekstowych. Zachowuje pełne osadzenia wejścia i wagi wyjścia.
W tabeli osadzeń poszczególnych warstw (PLE) pomija zapis 106 496
wierszy w blokach po 128, które nie zawierają żadnego używanego tokenu.
Odczyt tych miejsc w pliku rzadkim zwraca zera. Pozostałe wartości
zachowują oryginalną precyzję. Na Linuksie porównaliśmy z oryginałem
bajt po bajcie wszystkie 1128 potrzebnych wierszy i pozostałe tensory
poza PLE. Na Macu potwierdziliśmy skrót pliku z tej niezależnej próby.
Plik ma 14 926 114 988 bajtów logicznych.

Wszystkie pytania czasowe należą do zbioru prób granicznych.
Skrypt `edges.py` sprawdza każdy token Omni z obu eksportów względem
`edge-ids.json`. Na wejściach referencyjnych A odtworzyła dokładnie
liczby wersji `mini-last-token.v1` z pełną tabelą PLE w poprzedniej sesji.
Wyniki czasu opisują wyłącznie porównanie na tych wejściach.

Zmiana skrótu wag powoduje ostrzeżenie
`checkpoint content differs from calibration`. Silnik zachowuje
temperatury z oryginalnego `CALIBRATION.json` i wyłącza certyfikowane
progi. Nie zmienialiśmy walidacji.

APFS początkowo przydzielił plikowi 14 650 040 320 bajtów. Wolny dysk
spadł z 85,96 do 72,11 GiB i próg startu wstrzymał próby. Po sprawdzeniu
zer w 832 pominiętych blokach PLE zwolniliśmy przydzielone miejsce
wewnątrz tych zakresów (`F_PUNCHHOLE`, wyrównanie 16 KiB do wewnątrz).
Przydział spadł do 12 649 406 464 bajtów. Przy 73,97 GiB wolnego dysku
ponownie zweryfikowaliśmy pełny SHA-256 pliku przed wczytaniem modelu.
Wielkość przydziału na innych systemach plików może być inna.

### Bielik, pierwsza seria

W B (`bielik-residual.v1`) jedna grupa SIMD z 32 wątkami sumuje
kwadraty 2048 elementów wiersza w FP32. W tym samym wywołaniu GPU
dodajemy bias i połączenie rezydualne, zachowujemy oba zaokrąglenia FP16
i normalizujemy wiersz. Zmienia się kolejność sumowania.

W `profile` po jednej rozgrzewce zmierzyliśmy pięć przykładów,
średnio po 148,2 tokena. W A sekcje `gate_up_proj` oraz
`down_proj+bias+residual` zajęły razem 430,14 ms z 659,58 ms na przykład.
W B czas osobnego etapu `rms_norm` spadł z 20,18 do 3,56 ms.
Część normalizacji przenieśliśmy do sekcji z projekcjami. Łączny czas
profilowany wzrósł z 660,42 do 670,31 ms. Synchronizacja po każdej sekcji
wpływa na te liczby. O wyborze ścieżki zdecydował pomiar bez profilowania.

| Tokeny | A1 | B1 | B2 | A2 | A | B | Zmiana czasu |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 96 | 284,90 | 278,26 | 277,66 | 275,76 | 276,86 | 277,88 | +0,37% |
| 128 | 336,80 | 399,77 | 415,63 | 350,16 | 339,48 | 407,70 | +20,10% |
| 160 | 468,34 | 726,22 | 659,16 | 667,69 | 532,88 | 692,69 | +29,99% |
| 256 | 662,03 | 783,62 | 769,61 | 736,05 | 687,46 | 779,91 | +13,45% |
| 512 | 1353,45 | 1773,15 | 1901,28 | 1588,06 | 1469,89 | 1803,82 | +22,72% |

Zbiorcza mediana B wzrosła dla każdej długości. Widać też zmienność
samej bazy, szczególnie przy 160 tokenach.

### Bielik, druga seria

C (`57d7f558054fb15329d5a6d977e997d9a98ee624`, `bielik-residual.v2`)
używa 256 wątków na wiersz i łączy pary kolumn w takiej kolejności
jak w kodzie redukcji Candle na 1024 wątkach. Każdy wątek zachowuje
lokalnie osiem wartości do końca normalizacji. Nie ustaliliśmy, dlaczego
wyniki różnią się liczbowo od A. Nie sprawdziliśmy faktycznej szerokości
grupy w Candle ani wpływu optymalizacji arytmetyki przez kompilator Metal.
Zmierzyliśmy bazę od nowa, w tym samym układzie z C zamiast B.

| Tokeny | A1 | C1 | C2 | A2 | A | C | Zmiana czasu |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 96 | 275,86 | 273,62 | 273,97 | 274,42 | 274,50 | 273,97 | −0,19% |
| 128 | 350,92 | 333,63 | 587,20 | 513,74 | 365,47 | 409,50 | +12,05% |
| 160 | 491,98 | 466,54 | 790,56 | 655,36 | 555,03 | 593,45 | +6,92% |
| 256 | 648,91 | 670,53 | 936,36 | 1060,55 | 804,66 | 801,57 | −0,38% |
| 512 | 1326,56 | 1308,96 | 2344,62 | 2157,55 | 1612,06 | 1802,03 | +11,78% |

Dla 128–512 tokenów drugie przebiegi C i A były wyraźnie wolniejsze
od pierwszych. Nie ustaliliśmy przyczyny. Przy 96 i 256 tokenach zmiana
łącznej mediany była mniejsza niż 0,4%. Dla pozostałych długości C
wydłużył czas o 6,92–12,05%. Żadna z tych prób nie uzasadnia włączenia
nowego kernela. Wycofaliśmy obie wersje dla Bielika.

Wszystkie 48 odczytów każdej wersji zachowało decyzje względem FP32.
Kalibracja pozostała aktywna. W porównaniu z A każdy z 48 rekordów
zmienił co najmniej jedną wartość liczbową zarówno w B, jak i w C.
Maksymalna różnica prawdopodobieństwa opcji przed i po kalibracji
wyniosła odpowiednio 2,764 i 2,610 pkt proc. dla B oraz 2,203
i 2,080 pkt proc. dla C.

Przy długościach 96, 127, 128, 129, 160, 255, 256, 257, 511, 512
i 513 tokenów oba warianty zachowały tokenizację i decyzje A.
W tej dodatkowej próbie maksymalna różnica prawdopodobieństwa po
kalibracji względem A wyniosła 1,43 × 10⁻⁶ w B i 1,92 × 10⁻⁶ w C.

## Pamięć i dysk

| Seria | Szczyty RSS kolejnych procesów w MiB | Min. rezerwa RAM w GiB | Min. wolny dysk w GiB |
|---|---|---:|---:|
| Omni ABBA | 7175,19 / 6265,56 / 6456,97 / 6402,23 | 9,348 | 71,952 |
| Bielik ABBA | 9031,09 / 8596,19 / 9319,80 / 8754,50 | 8,256 | 76,527 |
| Bielik ACCA | 6867,08 / 7404,11 / 7498,34 / 6700,88 | 6,528 | 75,006 |

Suma stron wolnych i plikowych jest orientacyjną rezerwą.
RSS procesu nie obejmuje całego zużycia pamięci wspólnej.
Przed każdym ładowaniem wymagaliśmy co najmniej 13 GiB rezerwy
dla Bielika i 12 GiB dla Omni oraz 73 GiB wolnego dysku.
Podczas ostatniego A2 Omni wolne miejsce spadło poniżej progu startu,
ale pozostało powyżej progu przerwania 60 GiB. Nie uruchamialiśmy już kolejnego modelu.
Poziom presji pamięci wynosił 1. Nie przybyło stron zapisanych do swapu.
Po sprzątaniu było 85,864 GiB wolnego dysku oraz 17,412 GiB rezerwy RAM.

## Dane i odtworzenie

- URI `hf://buckets/itsoltech/basal-rs/measurements/metal-mini-norm-2026-12-21/7515c4f3bda8727ae4d6950f0ff1e302546387af3833a0e53beaec76a9270f60/measurement-data.tar.gz`
- SHA-256 `7515c4f3bda8727ae4d6950f0ff1e302546387af3833a0e53beaec76a9270f60`

W katalogu `reports/metal-mini-norm-2026-12-21/` podkatalog `inputs/`
zawiera pytania pomiarowe, `latency/` wszystkie czasy w ms, `pairs/`
logity i prawdopodobieństwa A, B, C i FP32 wraz z wynikami porównań,
a `edges/` wyniki na granicach długości. W `profile.json` są profile
Bielika w kolejności A, B. W `resources.json` podajemy statystyki zasobów.
Skrypt `audit.py` odtwarza `summary.json` z danych liczbowych.
Pliki `bielikC.json` dotyczą drugiej serii. Nazwy skryptów i ich argumenty
podajemy przy poszczególnych krokach.

Po pobraniu z logowaniem i anonimowo potwierdziliśmy SHA-256 archiwum,
sumy wszystkich 25 plików oraz identyczny wynik ponownego przeliczenia.
Bloki poleceń wykonuj w osobnym skrypcie powłoki. W razie błędu
`set -e` przerwie jego działanie.

```sh
set -eu
key=metal-mini-norm-2026-12-21
sha=7515c4f3bda8727ae4d6950f0ff1e302546387af3833a0e53beaec76a9270f60
cd "$(mktemp -d)"
hf buckets cp "hf://buckets/itsoltech/basal-rs/measurements/$key/$sha/measurement-data.tar.gz" data.tar.gz
echo "$sha  data.tar.gz" | shasum -a 256 -c -
tar -xzf data.tar.gz
shasum -a 256 -c SHA256SUMS
data=$PWD/reports/$key
python3 -I "$data/audit.py" "$data" > result.json
cmp result.json "$data/summary.json"
```

### Przygotowanie prób na Macu

Zbuduj A, B i dla drugiej serii Bielika także C w osobnych katalogach
ze wskazanych rewizji. Ustaw `A` i `B`
na bezwzględne ścieżki do plików wykonywalnych.

```sh
export CARGO_INCREMENTAL=0 CARGO_PROFILE_RELEASE_DEBUG=0 CARGO_PROFILE_RELEASE_LTO=false
nice -n 15 cargo build --locked --release -p basal-cli --bin basal -j2
```

Pobierz [archiwum referencji 3.0.5](../upstream-305-2026-12-12/README.md)
o SHA-256 `33b934090a4babe71d231d97f4c21cbee1b77a4d67f70a7c29c716d15afd9ab9`.
Po weryfikacji sum ustaw `refs` na rozpakowany katalog
`reports/upstream-305-2026-12-12/refs`. Zachowaj `data` z pierwszego bloku.

```sh
work=$(mktemp -d)
mkdir "$work/refs"
python3 -I "$data/refs.py" "$refs" "$data/mini-vectors.jsonl" "$work/refs"
```

| Model | Rewizja | SHA-256 oryginalnego model.safetensors |
|---|---|---|
| Remek/basal-3.0-mini | `a05d0ba2b6da4ba370a0f95c9a51c2dcb8db3a5d` | `abcd47e157f8704aa8fe6bd84b28723d565073425099e4ff325ffe25a7e6b975` |
| Remek/basal-omni-2.0-mini | `b536a8ad60f8dde12560378b4f36042197387012` | `79e5e05f91e6ae539215df474b2e2ad7366b306d9379583abbc4bd47f22b8bff` |

Dla Bielika użyj oryginalnego katalogu modelu. Tylko dla Omni przygotuj
w osobnym, pustym katalogu `MODEL` kopie oryginalnych plików konfiguracji,
kalibracji i tokenizera. Ustaw `ORIGINAL` na katalog wydawcy. Na dysku
z obsługą plików rzadkich wykonaj poniższe polecenia. Na Macu podaliśmy
oryginalny plik na standardowe wejście wprost z pobierania.

```sh
python3 -I "$data/fixture.py" "$MODEL/model.safetensors" "$work/refs/omni" \
  "$data/edge-ids.json" < "$ORIGINAL/model.safetensors"
echo "d9ca6a3c0bd423f21ddd8e722c0587a3d5a69397181818c8cac86c920d710fdb  $MODEL/model.safetensors" | shasum -a 256 -c -
```

### Uruchomienie

Ustaw `MODEL` na właściwy katalog, a `variant` na `bielik` lub `omni`.
Uruchamiaj po jednym modelu, pod nadzorem zasobów. Skrypty wypisują
skompresowane wyniki liczbowe. Dla Omni sprawdź przed dalszymi próbami,
czy `numeric.py omniA` daje skrót
`be353d8317ccb4286e95409c2baddb3a3225c0a465edbfe8129bd6387cedb23c`.

```sh
set -eu
: "${data:?}" "${work:?}" "${A:?}" "${B:?}" "${MODEL:?}" "${variant:?}"
unset BASAL_HOST_TIMING BASAL_ATT BASAL_ATT_SG
export RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
d=$(mktemp -d)
ref=$work/refs/$variant
input=$data/inputs/$variant.jsonl
case "$variant" in
  bielik)
    set -- --dtype auto
    for run in A B
    do
      engine=$A
      if [ "$run" = B ]; then engine=$B; fi
      nice -n 15 "$engine" profile --model "$MODEL" --reference "$ref" \
        --n 5 --batch 1 "$@" > "$d/profile-$run.json"
    done
    python3 -I "$data/profile.py" "$d/profile-A.json" "$d/profile-B.json"
    ;;
  omni) set -- --dtype auto --table-offload on ;;
  *) exit 1 ;;
esac
for run in A B
do
  engine=$A
  label=${variant}A
  if [ "$run" = B ]; then engine=$B; label=$variant; fi
  nice -n 15 "$engine" export --model "$MODEL" --orders 1 --batching single \
    --upstream --inputs "$ref" --out "$d/$run" "$@"
  "$engine" compare --a "$ref" --b "$d/$run" --out "$d/$run.json"
  python3 -I "$data/numeric.py" "$label" "$d/$run" "$d/$run.json" > "$d/$run.txt"
  cat "$d/$run.txt"
  if [ "$label" = omniA ]; then
    test "$(awk 'NR==1 {print $4}' "$d/A.txt")" = be353d8317ccb4286e95409c2baddb3a3225c0a465edbfe8129bd6387cedb23c
  fi
done
boundaries() {
  mkdir "$d/edges"
  : > "$d/edges/bench.jsonl"
  python3 -I "$data/edges.py" "$variant" "$input" > "$d/edges/systemone.jsonl"
  for run in A B
  do
    engine=$A
    if [ "$run" = B ]; then engine=$B; fi
    nice -n 15 "$engine" export --model "$MODEL" --orders 1 --batching single \
      --inputs "$d/edges" --out "$d/edge-$run" "$@"
  done
  python3 -I "$data/edges.py" "$variant" "$d/edge-A" "$d/edge-B"
}
if [ "$variant" = omni ]; then boundaries "$@"; fi
for run in A1 B1 B2 A2
do
  case "$run" in
    A*) engine=$A ;;
    B*) engine=$B ;;
  esac
  nice -n 15 "$engine" bench-requests --model "$MODEL" --orders 1 --batching single \
    --reps 5 --requests "$input" --out "$d/$run.json" "$@"
done
python3 -I "$data/latency.py" "$variant" "$d/A1.json" "$d/B1.json" "$d/B2.json" "$d/A2.json"
if [ "$variant" = bielik ]; then boundaries "$@"; fi
```

### Powtórzenie z wersją C

W tej samej powłoce po serii Bielika ustaw `C` na bezwzględną ścieżkę
do trzeciej binarki. Zachowaj A i jej eksporty do kontroli liczb.
Skrypt czasu dla C sprawdza nowy identyfikator. Dane mają oznaczenie
`bielikC`. W jego plikach danych litera B oznacza wariant porównywany
z bazą, czyli C w tej serii.

```sh
[ "$variant" = bielik ] || exit 1
: "${C:?}"
nice -n 15 "$C" export --model "$MODEL" --orders 1 --batching single --dtype auto \
  --upstream --inputs "$ref" --out "$d/C"
"$C" compare --a "$ref" --b "$d/C" --out "$d/C.json"
python3 -I "$data/numeric.py" bielikC "$d/C" "$d/C.json"
nice -n 15 "$C" export --model "$MODEL" --orders 1 --batching single --dtype auto \
  --inputs "$d/edges" --out "$d/edge-C"
python3 -I "$data/edgesC.py" bielik "$d/edge-A" "$d/edge-C"
second=$(mktemp -d)
for run in A1 C1 C2 A2
do
  case "$run" in
    A*) engine=$A ;;
    C*) engine=$C ;;
  esac
  nice -n 15 "$engine" bench-requests --model "$MODEL" --orders 1 --batching single \
    --dtype auto --reps 5 --requests "$input" --out "$second/$run.json"
done
python3 -I "$data/latencyC.py" bielik "$second/A1.json" "$second/C1.json" \
  "$second/C2.json" "$second/A2.json"
```
