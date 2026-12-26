# Omni 2.0 Mini i Bielik 3.0 Mini na M1 Pro z pełnymi wagami

21 grudnia 2026 r. Sprawdziliśmy czas odpowiedzi i zgodność wyników
na oryginalnych wagach obu modeli bez kwantyzacji. Zebraliśmy
422 czasy odpowiedzi po rozgrzewce.

- W Omni 2.0 Mini wersja v2 w BF16 skróciła medianę czasu o 14,68–20,05%
  względem v1 na czterech wejściach o długości od 64 do 512 tokenów.
  W powtórzeniu przejście z 512 na 513 tokenów wydłużyło czas v2
  z 1,08 do 2,56 s. Na czterech dłuższych wejściach szybsze było FP16.
- W Bieliku 3.0 Mini SDPA skróciło czas o 1,85–2,79%, ale zwiększyło
  największe odchylenie prawdopodobieństwa po kalibracji względem FP32
  na zestawie bench. Ustawienia domyślne obu modeli pozostały bez zmian.
- Na osobnej próbie każdy wariant zachował tokenizację i decyzje
  referencji FP32 w 46/46 przypadków Omni i 48/48 przypadków Bielika.

## Omni 2.0 Mini

A i B oznaczają odpowiednio v1 i v2 w BF16. F to FP16 w wersji końcowej.
Przy każdej z czterech długości od 64 do 512 tokenów najwolniejsza
odpowiedź w wersji B była szybsza od najszybszej w A.
Przy 513 tokenach różnica między medianami A i B spadła do 0,09%.
Poniżej podajemy mediany w ms.

| Tokeny | A (ms) | B (ms) | F (ms) | B względem A | F względem B |
|---|---:|---:|---:|---:|---:|
| 64 | 201,81 | 172,18 | 270,59 | −14,68% | +57,16% |
| 128 | 355,27 | 294,19 | 514,18 | −17,19% | +74,78% |
| 256 | 662,64 | 539,62 | 1010,23 | −18,57% | +87,21% |
| 512 | 1337,05 | 1068,93 | 2073,29 | −20,05% | +93,96% |
| 513 | 2548,36 | 2546,15 | 2228,47 | −0,09% | −12,48% |

Przy przejściu z 512 na 513 tokenów mediana B wzrosła 2,38 razy.
Próg 512 wynika z warunku `tokens <= sliding_window` w dekoderze.
Dla pojedynczego krótkiego tekstu dwukierunkowego po ostatnim
producencie kluczy i wartości silnik aktualizuje tylko pozycję odpowiedzi.
Przy dłuższym wejściu ten warunek przestaje być spełniony. Skok czasu
dotyczy obu wersji BF16. W FP16 czas wzrósł o około 7,5%.

### Powtórzenie przy granicy i dłuższe wejścia

W osobnej serii użyliśmy tylko wersji końcowej. Dla B1↑ F1↑ F2↓ B2↓
wykonaliśmy po trzy pomiary po rozgrzewce, łącznie po sześć na długość
i wariant. Teksty o długości 511, 512 i 513 tokenów pokrywają się
z wcześniejszą próbą graniczną. Nie łączymy czasów z obu serii.

| Tokeny | B (ms) | F (ms) | F względem B |
|---|---:|---:|---:|
| 511 | 1074,50 | 2155,01 | +100,56% |
| 512 | 1077,60 | 2085,02 | +93,49% |
| 513 | 2563,48 | 2236,38 | −12,76% |
| 640 | 3099,17 | 2679,67 | −13,54% |
| 768 | 3776,47 | 3276,54 | −13,24% |
| 1024 | 5134,35 | 4465,67 | −13,02% |

W powtórzeniu przejście z 512 do 513 tokenów wydłużyło czas BF16
o 137,89%, a FP16 o 7,26%. Na wejściach o długościach 513, 640, 768
i 1024 tokenów FP16 skróciło medianę względem BF16 o 12,76–13,54%.
Przy każdej z tych długości wszystkie pomiary FP16 były krótsze
od wszystkich pomiarów BF16.

W obu precyzjach uzyskaliśmy takie same tokeny i decyzje na wszystkich
sześciu tekstach. Maksymalna różnica prawdopodobieństwa po kalibracji
między B i F wyniosła 0,00130903. Dla 511, 512 i 513 tokenów każda
precyzja odtworzyła dokładnie swoje wartości z pierwszej serii.
W pierwszej serii A, B i F dały zgodne tokeny i decyzje dla 64, 128,
255, 256, 257, 511, 512 i 513 tokenów. Tylko przy 513 tokenach A i B
miały identyczne zapisane logity i prawdopodobieństwa. Dla tekstów
syntetycznych nie mieliśmy osobnej referencji FP32.

## Bielik 3.0 Mini

T oznacza domyślne `attn_tree_f32`, a S to SDPA. Oba warianty
korzystają z FP16. SDPA skróciło medianę czasu o 1,85–2,79%. Przy każdej
długości najwolniejszy pomiar S był krótszy od najszybszego T.
W tabeli pary 1–4 pokazują zmianę czasu S względem T z kolejnych
porównań procesów. Dla każdej długości mediana T i mediana S
obejmują po 20 odpowiedzi.

| Tokeny | T (ms) | S (ms) | S względem T | Para 1 | Para 2 | Para 3 | Para 4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 96 | 271,79 | 265,80 | −2,20% | −2,09% | −2,24% | −2,44% | −2,16% |
| 128 | 333,88 | 327,71 | −1,85% | −1,74% | −2,04% | −1,75% | −1,91% |
| 160 | 440,57 | 432,23 | −1,89% | −1,94% | −1,82% | −1,85% | −2,06% |
| 256 | 638,86 | 624,96 | −2,18% | −2,19% | −2,26% | −2,22% | −2,16% |
| 512 | 1302,42 | 1266,02 | −2,79% | −2,78% | −2,81% | −2,78% | −2,76% |

Oszczędność wyniosła około 6 ms przy 96 tokenach i 36 ms przy 512.
Dla wszystkich 48 odczytów referencyjnych T i S różniły się co najmniej
jedną liczbą. Maksymalna różnica prawdopodobieństwa po kalibracji
między T i S wyniosła 0,835 pkt proc. Dodatkowe 11 tekstów o długościach
96, 127, 128, 129, 160, 255, 256, 257, 511, 512 i 513 tokenów dało
zgodne tokeny i decyzje. Największa różnica prawdopodobieństwa
po kalibracji wyniosła tu 1,67 × 10⁻⁶.

Wynik potwierdza kierunek zmiany z
[pierwszej próby SDPA](../metal-mini-2026-12-21/README.md).
Pozostawiliśmy domyślne `attn_tree_f32`. Zysk SDPA był mały, a na
zestawie bench wzrosło największe odchylenie od referencji FP32.

## Metoda

MacBook Pro, M1 Pro z 32 GiB pamięci wspólnej, Metal GPU 0, Rust 1.95.0 i Candle 0.11.0.
Porównaliśmy bazę `d5d9f2471f392dca3a9498b1e49dba2d32b3b967`
z wersją `a2830bbd432225454a2d4f213e29acd101c368b7` po wycofaniu
eksperymentalnych zmian w Bieliku. Użyliśmy oryginalnych plików
`model.safetensors` i konfiguracji z rewizji wydawcy. Sprawdziliśmy
sumy SHA-256. Oba modele pracowały bez kwantyzacji.

| Wariant | Model | Wersja | Precyzja i metoda |
|---|---|---|---|
| A | Omni 2.0 Mini | baza | BF16, `mini-last-token.v1` |
| B | Omni 2.0 Mini | końcowa | BF16, `mini-last-token.v2` |
| F | Omni 2.0 Mini | końcowa | FP16, ogólna ścieżka Gemmy |
| T | Bielik 3.0 Mini | końcowa | FP16, domyślne `attn_tree_f32` |
| S | Bielik 3.0 Mini | końcowa | FP16, diagnostyczne `BASAL_ATT=sdpa` |

W Omni wszystkie przebiegi korzystały z `--table-offload on`.
Silnik czytał z pliku potrzebne wiersze tabel. W B normalizacja
i GELU z mnożeniem korzystają z nowych kerneli dla pojedynczego
tekstu dwukierunkowego od 2 do 512 tokenów bez dopełnienia.
Przy 513 tokenach obie wersje BF16 korzystają z ogólnej ścieżki.
Porównanie F z B obejmuje jednocześnie zmianę precyzji i wybór
innych kerneli.

### Jak czytać czas

W dwóch głównych seriach każdy proces `bench-requests` wykonywał
jedną rozgrzewkę dla każdej długości i pięć pomiarów tego samego
pytania o pierwsze słowo.
Czas obejmuje wywołanie `Engine::decide` w trybie `single` z jednym
porządkiem opcji. Ładowanie wag i rozgrzewka są poza pomiarem.
Długość uwzględnia szablon i opcje odpowiedzi. Wyniki dotyczą tekstu,
jednego klienta i syntetycznych wejść. Nie opisują mediów, pracy wielu
klientów, zimnego startu ani minimalnej ilości pamięci.

Strzałka pokazuje kolejność długości w procesie. Porównujemy mediany
ze wszystkich powtórzeń danego wariantu przy danej długości. Zmiana
czasu wynosi `100 × (mediana wariantu / mediana bazy − 1)`.
Procenty liczymy przed zaokrągleniem median. Ujemna zmiana oznacza
krótszy czas. Porównania w parach używają median z procesów
o tej samej kolejności długości.

- Omni, po dziesięć pomiarów na wariant i długość. Kolejność
  A1↑ B1↑ F1↑ F2↓ B2↓ A2↓. Porównujemy osobno B z A i F z B.
- Bielik, po dwadzieścia pomiarów na wariant i długość. Kolejność
  T1↑ S1↑ S2↓ T2↓ S3↑ T3↑ T4↓ S4↓. Porównujemy S z T o tym samym
  numerze. W każdej kolejności długości oba warianty wystąpiły raz
  jako pierwsze i raz jako drugie w parze.

### Jak sprawdzaliśmy wyniki

Porównaliśmy `basal export --upstream` z osobnymi referencjami FP32
upstreamu na CPU przez `basal compare`. Zestawy referencyjne odtworzone
dla obu modeli są identyczne bajtowo z użytymi w
[poprzednim pomiarze](../metal-mini-norm-2026-12-21/README.md).
Dla Bielika użyliśmy 44 przykładów bench i czterech odczytów System One
z `mini-wide` z [wersji 3.0.5](../upstream-305-2026-12-12/README.md).
Dla Omni użyliśmy 44 przykładów bench z
[wersji 3.0.7](../omni-307-rtx4060-2026-12-20/README.md)
i dwóch odczytów System One z `omni-mini-cpu-1` z wersji 3.0.5.

Zgodność decyzji oznacza ten sam wybór przed kalibracją i po niej.
Nie mierzy trafności względem etykiet. Sprawdziliśmy też, czy
największe prawdopodobieństwo osiąga pomocniczy próg 0,90.
Oddzielne porównania na granicach długości zestawiają wyniki wersji
Metal między sobą. Obejmują wszystkie wejścia użyte do pomiarów czasu.

### Kalibracja i odchylenia od FP32

We wszystkich pięciu wariantach tokenizacja i decyzje zgadzały się
z referencją. Żadna różnica nie zmieniła wyniku sprawdzenia progu 0,90.
W tabeli podajemy największe różnice bezwzględne między Metal i FP32.
Wartości Δp są w skali od 0 do 1.

| Wariant i zbiór | Zgodne | Maks. Δ logitu | Maks. Δp surowe | Maks. Δp po kalibracji |
|---|---:|---:|---:|---:|
| A bench | 44/44 | 0,13997685 | 0,00984037 | 0,00904852 |
| A System One | 2/2 | 0,04079208 | 0,00005155 | 0,00008663 |
| B bench | 44/44 | 0,16551985 | 0,00511110 | 0,00591892 |
| B System One | 2/2 | 0,05386112 | 0,00011318 | 0,00017916 |
| F bench | 44/44 | 0,02112317 | 0,00173521 | 0,00159782 |
| F System One | 2/2 | 0,00909797 | 0,00003535 | 0,00005639 |
| T bench | 44/44 | 0,03195160 | 0,01550961 | 0,01464874 |
| T System One | 4/4 | 0,01646644 | 0,00004030 | 0,00008225 |
| S bench | 44/44 | 0,05052560 | 0,02434391 | 0,02299672 |
| S System One | 4/4 | 0,01358144 | 0,00006443 | 0,00007910 |

W Omni najmniejsze maksymalne różnice dla tych wejść uzyskaliśmy
w FP16. W BF16 wersja B zmniejszyła maksymalne odchylenie po
kalibracji na bench z 0,905 do 0,592 pkt proc. W dwóch odczytach
System One wzrosło ono z 0,009 do 0,018 pkt proc. Dla Bielika
przejście na SDPA zwiększyło maksymalne odchylenie na bench z 1,465
do 2,300 pkt proc. W obu wariantach maksimum wystąpiło
na tym samym przykładzie.

Pełny checkpoint Omni usunął ostrzeżenie
`checkpoint content differs from calibration` z poprzedniej próby.
Temperatury wszystkich wariantów zgadzały się z referencją. Dla każdego
wariantu Omni kalibracja zmieniła 37 z 46 rozkładów, a w Bieliku 48 z 48.
Z prawdopodobieństw surowych i temperatur odtworzyliśmy rozkłady
po kalibracji. Maksymalna różnica wyniosła 1,40 × 10⁻⁷.
W odpowiedziach System One brak pola `calibration` jest zapisany jako
`null` w danych pomiarowych. Te próby nie potwierdzają certyfikacji
progów automatycznych akcji.

Dla A i B na oryginalnym Omni wszystkie logity liter i oba rozkłady
prawdopodobieństw zgadzają się dokładnie z poprzednimi odpowiednikami
na kopii z niepełną tabelą PLE. Dotyczy to 46 odczytów porównanych
z FP32 i ośmiu dodatkowych tekstów. Porównanie dotyczy liczb zapisanych
w eksportach. Nie ustala zgodności na innych wejściach.

## Zasoby

Monitorowaliśmy zasilanie, temperaturę, presję pamięci, swap i dysk.
Pracował jeden proces modelu naraz. Przed każdym wczytaniem wymagaliśmy
12 GiB rezerwy RAM dla Omni i 13 GiB dla Bielika. Suma stron
wolnych i plikowych jest orientacyjna. Szczyt RSS procesu nie mierzy
całej pamięci wspólnej. Tabela pokazuje minima rezerwy i wolnego
miejsca w trakcie pomiaru czasu. Przed wczytaniem modelu rezerwa
wynosiła co najmniej 19,57 GiB dla Omni i 20,88 GiB dla Bielika.
W trakcie pracy próg przerwania wynosił 3 GiB.

Dla wolnego miejsca na dysku przyjęliśmy twarde minimum 20 GB
(20 000 000 000 bajtów). Przed rozpoczęciem zadania sprawdzaliśmy
przewidywany szczyt zajętości. Automatyczny próg zatrzymania wynosił
23 GB, aby zachować zapas. W tabeli rozmiary dysku podajemy w GiB.

| Seria | Maks. RSS procesu (MiB) | Min. rezerwa RAM (GiB) | Min. wolny dysk (GiB) |
|---|---:|---:|---:|
| Omni | 8564 | 12,20 | 68,62 |
| Bielik | 11239 | 11,55 | 59,73 |
| Omni, powtórzenie | 8576 | 10,27 | 59,65 |

Najmniej wolnego miejsca w czasie pomiarów było w ostatniej serii,
59,65 GiB (około 64,05 GB). Presja pamięci pozostawała na poziomie 1,
swap wynosił 238,31 MiB i licznik stron zapisanych do swapu nie wzrósł.
Komputer pracował na zasilaniu sieciowym bez ostrzeżeń termicznych.
Po usunięciu tymczasowych kopii modeli i plików roboczych zwolniliśmy
28,08 GB. Na dysku pozostało 92,20 GB wolnego miejsca. Rezerwa RAM
wyniosła 14,45 GiB. Wszystkie procesy sesji zakończyły pracę.

## Dane i odtworzenie

- URI `hf://buckets/itsoltech/basal-rs/measurements/metal-mini-full-2026-12-21/803a0044b857b6783f397d88531e8e3610f4df28ecef3af2e91ea5d8b5ac5499/measurement-data.tar.gz`
- SHA-256 `803a0044b857b6783f397d88531e8e3610f4df28ecef3af2e91ea5d8b5ac5499`

Katalog `reports/metal-mini-full-2026-12-21/` zawiera dane liczbowe
i skrypty. W `inputs/` są oba porządki pytań dla każdego modelu,
w `latency/` czasy pojedynczych odpowiedzi w ms, w `edges/` wyniki
dla dodatkowych długości, a w `results/` referencje oraz wyniki wariantów
wraz z temperaturami i oznaczeniami kalibracji. Pliki `resources.json`
i `summary.json` zawierają odpowiednio dane o zasobach i wynik
`audit.py`. W obrębie każdego pytania program zapisuje czasy
posortowane rosnąco. Zachowujemy kolejność procesów i pytań.

Pobraliśmy archiwum po zalogowaniu i anonimowo do osobnych katalogów.
W obu kopiach potwierdziliśmy SHA-256 archiwum oraz wszystkich 29 plików
i odtworzyliśmy identyczny `summary.json`.

### Weryfikacja bez GPU

Uruchom w osobnej powłoce z Pythonem 3 i narzędziem `hf`.

```sh
set -eu
cd "$(mktemp -d)"
get_archive() {
  key=$1
  sha=$2
  mkdir "$key"
  (
    cd "$key"
    hf buckets cp "hf://buckets/itsoltech/basal-rs/measurements/$key/$sha/measurement-data.tar.gz" data.tar.gz
    echo "$sha  data.tar.gz" | shasum -a 256 -c -
    tar -xzf data.tar.gz
    shasum -a 256 -c SHA256SUMS
  )
}
full=metal-mini-full-2026-12-21
previous=metal-mini-norm-2026-12-21
get_archive "$full" 803a0044b857b6783f397d88531e8e3610f4df28ecef3af2e91ea5d8b5ac5499
get_archive "$previous" 7515c4f3bda8727ae4d6950f0ff1e302546387af3833a0e53beaec76a9270f60
data=$PWD/$full/reports/$full
python3 -I "$data/audit.py" "$data" "$PWD/$previous/reports/$previous" > result.json
cmp result.json "$data/summary.json"
```

Dodatkowy argument `audit.py` pozwala sprawdzić zgodność liczb
z poprzednim pomiarem. Wyniki tej kontroli trafiają do standardowego
strumienia błędów. Bez drugiego argumentu można odtworzyć podsumowanie
z samego nowego archiwum.

### Powtórzenie na Macu

Zbuduj rewizje `d5d9f247` i `a2830bbd` w osobnych katalogach.
Zapisz bezwzględne ścieżki do binarek w zmiennych `A` (baza)
i `B` (wersja końcowa).

```sh
export CARGO_INCREMENTAL=0 CARGO_PROFILE_RELEASE_DEBUG=0 CARGO_PROFILE_RELEASE_LTO=false
nice -n 15 cargo build --locked --release -p basal-cli --bin basal -j2
```

Wybierz oryginalne katalogi modeli z konfiguracją, kalibracją
i tokenizerem. Zweryfikuj sumy wydawcy.

| Model | Rewizja | SHA-256 model.safetensors |
|---|---|---|
| Remek/basal-omni-2.0-mini | `b536a8ad60f8dde12560378b4f36042197387012` | `79e5e05f91e6ae539215df474b2e2ad7366b306d9379583abbc4bd47f22b8bff` |
| Remek/basal-3.0-mini | `a05d0ba2b6da4ba370a0f95c9a51c2dcb8db3a5d` | `abcd47e157f8704aa8fe6bd84b28723d565073425099e4ff325ffe25a7e6b975` |

W powłoce z funkcją `get_archive` i zmienną `data` z pierwszego bloku
ustaw `OMNI` i `BIELIK` na bezwzględne ścieżki katalogów modeli.
Skrypt `repeat.sh` odtwarza wywołania CLI. Nadzór nad zasobami
uruchom osobno. Skrypt nie monitoruje pamięci, temperatury ani dysku.

```sh
: "${A:?}" "${B:?}" "${OMNI:?}" "${BIELIK:?}"
up=upstream-305-2026-12-12
get_archive "$up" 33b934090a4babe71d231d97f4c21cbee1b77a4d67f70a7c29c716d15afd9ab9
work=$(mktemp -d)
mkdir "$work/refs"
python3 -I "$data/refs.py" "$PWD/$up/reports/$up/refs" "$data/mini-vectors.jsonl" "$work/refs"
sh "$data/repeat.sh" omni "$OMNI" "$work/refs" "$A" "$B" "$work/omni"
sh "$data/repeat.sh" bielik "$BIELIK" "$work/refs" "$A" "$B" "$work/bielik"
LONG=1 sh "$data/repeat.sh" omni "$OMNI" "$work/refs" "$A" "$B" "$work/extended"
```

Skrypt `boundary.py` tworzy zestaw długości granicznych.
`extract.py` sprawdza wybór ścieżki i długości. Wypisuje dane liczbowe
jako fragmenty z oznaczeniem wariantu, przesunięciem, SHA-256 danych
JSON oraz zawartością skompresowaną przez zlib i zakodowaną w Base64.
W katalogach wyników pozostają także oryginalne eksporty i czasy.
