# Metal na M1 Pro. Omni 2.0 Mini i Bielik 3.0 Mini bez kwantyzacji

Na pełnych wagach oba modele zwracały te same decyzje co referencja FP32
w zestawie jakości. **Nie potwierdziliśmy przewagi dla całego kontekstu.**
Podajemy osobno wyniki na tych samych wejściach i przypadki bez pomiaru
jednej ze stron. Wersja kodu łącząca zmiany obu modeli to `395ede84`.

| Model i mierzona wersja | Upstream 3.0.7 | Zakres par | Krótsza mediana Rust | Mediana zmian czasu | Decyzje jak FP32 w zestawie jakości |
|---|---|---:|---:|---:|---:|
| Omni 2.0 Mini, Join FP16 | Edge F16 | 62–8192 | 48/53 | −3,90% | 46/46 |
| Bielik 3.0 Mini, R FP16 | MLX Metal BF16 | 96–16 384 | 14/14 | −17,93% | 48/48 |

W Omni do 512 tokenów Join wygrał w 31/36 parach, mediana zmian
wyniosła −2,32%. Powyżej 512 wygrał w 17/17 parach z medianą −14,19%.
Jedna wygrana przy 191 i dwie straty przy 63 i 97 mają status **SIGNAL**.
Wiersz Bielika podaje wynik R (`42b0b36b`).

Wyniki odnoszą się do wybranych długości, pojedynczych żądań i rozgrzanych
modeli. Każda długość ma równą wagę. Bielik R i U różnią się sposobem
odczytu liter w partii. Pomiary pojedynczych żądań R pozostają przypisane
do jego binarki. Podstawowe porównanie czasu nie obejmuje danych
wielopytaniowych.

## Omni 2.0 Mini względem Edge

Join (`395ede84`) łączy kopie między układami głów, dobór kafla
32 × 32 × 32 oraz dopełnienie MLP w pojedynczej binarce. Dla każdej
długości porównujemy cały czas odpowiedzi z nową serią Edge. W serii
`short` było po pięć powtórzeń, w `wide` i w dodatkowej `fresh`
po trzy. Edge wykonał najpierw `short`, potem `wide`. W Join kolejność
zamieniliśmy. Znak † oznacza nakładanie się zakresów od minimum
do maksimum, w tym wierszu traktujemy kierunek różnicy jako **SIGNAL**.

| Tokeny | Upstream (ms) | Rust (ms) | Zmiana |
|---:|---:|---:|---:|
| 62 | 115,97 | 118,01 | +1,75% |
| 63 | 116,01 | 117,14 | +0,98% † |
| 64 | 116,04 | 113,33 | −2,34% |
| 65 | 160,99 | 158,80 | −1,36% |
| 79 | 162,02 | 160,41 | −1,00% |
| 80 | 160,88 | 159,21 | −1,03% |
| 95 | 161,46 | 158,53 | −1,81% |
| 96 | 161,53 | 155,42 | −3,78% |
| 97 | 193,17 | 195,15 | +1,03% † |
| 112 | 194,84 | 195,85 | +0,52% |
| 121 | 194,17 | 189,56 | −2,38% |
| 126 | 195,08 | 190,58 | −2,30% |
| 127 | 194,37 | 191,62 | −1,42% |
| 128 | 194,93 | 186,69 | −4,23% |
| 129 | 233,98 | 232,15 | −0,78% |
| 144 | 235,26 | 234,09 | −0,50% |
| 159 | 235,67 | 233,06 | −1,11% |
| 160 | 235,31 | 228,75 | −2,79% |
| 161 | 271,36 | 278,29 | +2,56% |
| 191 | 272,41 | 271,72 | −0,25% † |
| 192 | 272,31 | 267,19 | −1,88% |
| 193 | 312,18 | 303,38 | −2,82% |
| 225 | 346,79 | 342,64 | −1,20% |
| 255 | 348,57 | 335,86 | −3,65% |
| 256 | 348,22 | 329,80 | −5,29% |
| 257 | 394,90 | 379,48 | −3,90% |
| 273 | 396,74 | 380,21 | −4,17% |
| 289 | 428,20 | 426,78 | −0,33% |
| 321 | 473,40 | 453,47 | −4,21% |
| 383 | 511,99 | 483,83 | −5,50% |
| 384 | 512,05 | 477,98 | −6,65% |
| 449 | 644,12 | 604,83 | −6,10% |
| 480 | 647,15 | 598,83 | −7,47% |
| 481 | 674,61 | 643,23 | −4,65% |
| 511 | 677,45 | 632,47 | −6,64% |
| 512 | 677,12 | 624,63 | −7,75% |
| 513 | 730,65 | 700,45 | −4,13% |
| 544 | 732,93 | 704,55 | −3,87% |
| 577 | 813,76 | 784,09 | −3,65% |
| 640 | 850,12 | 774,80 | −8,86% |
| 704 | 941,71 | 859,97 | −8,68% |
| 768 | 1044,60 | 924,33 | −11,51% |
| 896 | 1253,16 | 1075,32 | −14,19% |
| 1024 | 1419,61 | 1228,35 | −13,47% |
| 1025 | 1481,23 | 1325,46 | −10,52% |
| 1536 | 2252,60 | 1840,29 | −18,30% |
| 2048 | 3249,37 | 2455,86 | −24,42% |
| 2049 | 3347,97 | 2602,77 | −22,26% |
| 3072 | 5456,77 | 3716,45 | −31,89% |
| 4096 | 7814,27 | 5005,54 | −35,94% |
| 4097 | 7078,22 | 4956,50 | −29,98% |
| 6144 | 11069,75 | 7449,13 | −32,71% |
| 8192 | 15637,08 | 10038,02 | −35,81% |

- **27/27** na długościach używanych podczas doboru wariantów,
  mediana zmian −6,64%. Każda próba Join była krótsza od każdej
  próby Edge dla tej samej długości. Względem wcześniejszych serii
  `repeatE` i `shortE` również 27/27, mediana −6,68%. Powtórzenie
  Edge dało identyczne prawdopodobieństwa i odchylenia median
  nie większe niż 0,64%.
- **21/26** na nowych długościach, mediana zmian −2,34%.
  Przy 62, 63, 97, 112 i 161 tokenach Join był wolniejszy.
  Największa strata to 2,56% przy 161. Na wszystkich 53 długościach
  mediana zmian wynosi −3,90%. Przy 8192 czas spadł z 15 637,08
  do 10 038,02 ms. Nie interpolujemy pomiędzy długościami.
- **53/53** zgodnych decyzji i identyfikatorów tokenów z FP32
  i Edge. Największa różnica prawdopodobieństw Join względem Edge
  wyniosła 0,0387 punktu procentowego. Względem FP32 największa różnica
  logitu to 0,02920 przy 511. Dla prawdopodobieństw maksima wyniosły
  0,0486 punktu przed i 0,0542 po kalibracji, oba przy 4096.
  Osobne eksporty Join i Heads były identyczne bajtowo dla wszystkich
  53 długości oraz 46 odczytów jakości.

### Dłuższy kontekst

W wariancie Heads (`06c8f6e0`) porównaliśmy pięć dalszych długości
z FP32 bez obcięcia. Nie przypisujemy tych pomiarów innym binarkom.
Wszystkie decyzje zgadzały się z FP32 przed i po kalibracji. Największe
odchylenie po kalibracji wyniosło 0,0266 punktu procentowego przy 8193.

| Tokeny | P(a) po kalibracji | Minimalna rezerwa RAM w procesie (GiB) | Szczyt RSS (MiB) |
|---:|---:|---:|---:|
| 8193 | 0,877603 | 8,045 | 8511 |
| 12 288 | 0,861937 | 8,045 | 8511 |
| 16 384 | 0,865953 | 8,045 | 8511 |
| 24 576 | 0,830180 | 8,224 | 8562 |
| 32 768 | 0,838355 | 7,965 | 8537 |

Pierwsze trzy długości korzystały ze wspólnego procesu. Przy 65 536
i 131 072 tokenach same globalne K/V zajęłyby odpowiednio 1 i 2 GiB,
a ich kopie dla odczytu około 256 i 512 MiB. To oszacowanie wybranych
buforów, bez nakładania się alokacji podczas wzrostu pamięci i puli
Candle. Nie zastępuje pomiaru szczytu.

## Bielik 3.0 Mini

### Czas względem MLX

Każdy wiersz porównuje to samo wejście w obu silnikach. Dla pierwszych
11 długości podajemy powtórkę z trzema próbami na długość
(`repeatL`, `repeatLxl` i `repeatR`). Powyżej 8192 mamy po dwie
próby (`longL`, `longR`). Wariant R to `42b0b36b`, SDPA z wejściem
FP16 i z odczytem liter w FP32. MLX działał z wagami BF16.

| Tokeny | Upstream (ms) | Rust (ms) | Zmiana |
|---:|---:|---:|---:|
| 96 | 362,33 | 264,46 | −27,01% |
| 128 | 397,83 | 324,49 | −18,44% |
| 160 | 555,14 | 428,18 | −22,87% |
| 256 | 771,20 | 612,41 | −20,59% |
| 512 | 1474,95 | 1214,69 | −17,65% |
| 513 | 1663,55 | 1456,32 | −12,46% |
| 1024 | 2992,30 | 2468,58 | −17,50% |
| 2048 | 6348,07 | 5205,90 | −17,99% |
| 4096 | 14214,93 | 11573,62 | −18,58% |
| 4097 | 12879,59 | 11101,96 | −13,80% |
| 8192 | 28225,79 | 23326,40 | −17,36% |
| 8193 | 28683,05 | 24529,24 | −14,48% |
| 12288 | 46963,16 | 38573,23 | −17,86% |
| 16384 | 68809,47 | 56159,12 | −18,38% |

W tych 14 parach mediana zmian wynosi −17,93%. Wszystkie pomiary R
są krótsze niż wszystkie pomiary MLX na odpowiadającej długości.
Przy 4097 oba silniki przechodzą z pełnej uwagi dwukierunkowej na
przyczynową. Zmniejsza się praca przypadająca na wiersz. Dlatego czas
przy 4097 jest krótszy niż przy 4096.

- W pilocie wykonaliśmy po dwie próby na długość. Kod wyjściowy T z uwagą
  `attn_tree_f32` przegrał z MLX przy 2048, 4096 i 4097.
  Wariant C (`9f6a789c`) używa SDPA w FP32 bez maski na osobnych
  dwukierunkowych sekwencjach. Wygrał z MLX na 8 z 10 długości.
  Przy 512 był o 0,22% wolniejszy, przy 4097 o 11,00%.
- J (`2dc76075`) stosuje SDPA również do pojedynczych przyczynowych
  sekwencji bez prefiksu. W Candle 0.11 koniec bloku zapytań
  wyznacza granicę odczytu K i V. Przy wymiarze głowy 128 blok ma
  32 zapytania i czyta klucze po 16. Dopełniamy Q, K i V z prawej
  do wielokrotności 32, żeby wszystkie odczyty mieściły się w buforze.
  Maska wyklucza dodane klucze, a dodatkowe wiersze wyniku odrzucamy.
  Sprawdziliśmy m.in. 4111, 4112, 4127 i 4128.
- J wyprzedził MLX na 11/11 długości do 8192 w obu kolejnościach.
  Przy 16 384 przegrał o 1,31% (69 714 wobec 68 809 ms).
  R po obliczeniu RoPE rzutuje Q, K i V na FP16 i wraca do FP32 przed
  łączeniem głów. Mediana R była niższa od mediany J na 14/14 długości.
  Przy 96 i 128 zakresy prób R i J nakładają się (**SIGNAL**).
  Dla zapisanych prefiksów i pozostałych układów drzewa pozostaje
  `attn_tree_f32`.

### Jakość i grupowanie pytań

| Wariant | Maks. Δ logitu | Maks. Δ przed (pkt proc.) | Maks. Δ po (pkt proc.) | Zgodne decyzje po |
|---|---:|---:|---:|---:|
| C | 0,05053 | 2,4344 | 2,2997 | 48/48 |
| J | 0,05053 | 2,4344 | 2,2997 | 48/48 |
| R | 0,02176 | 0,5056 | 0,4828 | 48/48 |
| TreeR | 0,02175 | 0,5056 | 0,4828 | 48/48 |
| U | 0,02176 | 0,5056 | 0,4828 | 48/48 |
| TreeU | 0,02176 | 0,5056 | 0,4828 | 48/48 |

Wariant R zmniejszył największy błąd po kalibracji względem J na
zestawie jakości, ale na 18 długościach od 96 do 16 384 zwiększył go
z 1,0624 do 1,3554 punktu procentowego. Oba maksima wystąpiły przy
4096. Tam MLX odbiegał od FP32 o 3,4657 punktu, a R od MLX o 4,8212.
Na trzech długościach powyżej 8192 błąd R względem FP32 nie przekroczył
0,077 punktu. Decyzje R i J przed i po kalibracji były zgodne z FP32
w 18/18 przypadkach. MLX zwrócił ten sam wybór na 14/14 mierzonych
długościach.

W R grupowanie pytań zmieniało redukcję przy odczycie liter. Różnice
objęły 44/44 odczyty bench, do 0,000031 dla logitów i 0,000006735 dla
prawdopodobieństw po kalibracji. Cztery odczyty System One pozostały
identyczne. W U (`d8abe0bb`, w gałęzi głównej pomiaru `bd2b52a8`)
każdy wiersz wsadu używa GEMV w FP32, tak jak pojedyncze pytanie.
Eksporty `single` i `tree` były identyczne bajtowo. Wektory liczbowe
U i R w `single` były identyczne dla 48 odczytów. W zbiorczej
odpowiedzi System One `multi` największa różnica między odpowiedzią
a składowymi spadła z 2,57×10⁻⁷ do 1,85×10⁻⁸.

Dodatkowe trzy żądania wielopytaniowe, po trzy pomiary czasu w ms.
Liczby tokenów to sumy długości pytań po złożeniu szablonów.

| Pytania | Tokeny | R tree | U single | U tree |
|---:|---:|---:|---:|---:|
| 2 | 217 | 616,74 | 675,99 | 614,81 |
| 4 | 720 | 1877,63 | 1929,48 | 1877,42 |
| 2 | 872 | 2223,45 | 2161,20 | 2222,77 |

W U oba sposoby grupowania zwróciły te same prawdopodobieństwa
i 8/8 decyzji zgodnych z FP32. Przy 872 tokenach `tree` trwało
o 2,85% dłużej niż `single`. Nie ma podstaw do automatycznego wyboru
`tree` ze względu na czas.

## Co i jak mierzyliśmy

MacBook Pro z M1 Pro i 32 GiB pamięci wspólnej. Metal, jeden proces
modelu naraz, pełne wagi, bez kwantyzacji. Zestawienie dotyczy
odpowiedzi na tekstowe pytanie wyboru. Nie mierzy mediów, generowania
tekstu, zimnego startu, ruchu wielu klientów ani przepustowości serwera.

Porównaliśmy `Engine::decide` z `bench-requests` i `Server.decide`
z basal 3.0.7 (`f871378959c4dbe8c72fdc4af035fcb4ed73fafc`) na identycznych
żądaniach z `cases.py`. Oba czasy obejmują przygotowanie żądania przez
silnik i wyliczenie odpowiedzi. Po stronie Pythona wchodzi też obsługa
kolejki roboczej. W obu przypadkach pomijamy HTTP, ładowanie modelu
i jedną rozgrzewkę dla każdej długości. Pomiar upstreamu używa
oryginalnej metody. Tylko podczas rozgrzewki przechwytujemy identyfikatory
tokenów w `assemble`. Długość zawiera szablon i opcje odpowiedzi.

- Jeden klient i jedno pytanie „First?” z dwoma opcjami, ukryte litery,
  język angielski, `--orders 1`. Stan Omni zaczyna się od „red”,
  po którym następują powtórzenia „blue”. W Bieliku powtarzamy „red”.
  Wszystkie referencyjne odpowiedzi na te pytania to „a”. To pozwala
  zmierzyć wpływ długości, ale słabo sprawdza trafność na realnych danych.
- Rust 1.95.0, Candle 0.11.0, release, `--batching single`,
  `--kernels fused`, `--inference-mode auto`, jedna karta.
  Omni używa `--table-offload on`. Silnik pobiera z tabel na hoście
  potrzebne wiersze. Warianty FP16 i BF16 różnią się również kernelami.
- Upstream działał na Pythonie 3.12.14 z zależnościami z pliku blokady
  (`uv sync --frozen --extra mlx --extra edge`), PyTorch 2.13.0,
  Transformers 5.17.0, MLX 0.32.3 i MLX-LM 0.32.0. Ustawiliśmy
  `--stall-s off`. Dla Omni wybraliśmy Edge 0.1.0, Metal i GGUF F16
  wydawcy. Dla Bielika użyliśmy `--mode mlx --mlx-forward metal`,
  BF16 i `CALIBRATION.llamagraph.json`. MLX zgłosił
  `calibration: unvalidated` i nie zastosował certyfikowanych progów
  `max_error`. Różnica czasu obejmuje różnicę precyzji obu backendów Bielika.
- Zmiana czasu to `100 × (mediana Rust / mediana upstream − 1)`.
  Ujemna wartość oznacza krótszy czas Rust. Liczymy na pełnych
  wartościach przed zaokrągleniem. Małe różnice median przy kilku
  próbach traktujemy jako sygnał. Nie wyznaczaliśmy przedziałów ufności.

### Modele

| Model | Rewizja | SHA-256 model.safetensors |
|---|---|---|
| Remek/basal-omni-2.0-mini | `b536a8ad60f8dde12560378b4f36042197387012` | `79e5e05f91e6ae539215df474b2e2ad7366b306d9379583abbc4bd47f22b8bff` |
| Remek/basal-3.0-mini | `a05d0ba2b6da4ba370a0f95c9a51c2dcb8db3a5d` | `abcd47e157f8704aa8fe6bd84b28723d565073425099e4ff325ffe25a7e6b975` |

Dla pliku `basal-omni-2.0-mini-edge-F16.gguf` SHA-256 wynosi
`e25385144534b114113e2e99ae002bebeca70c661dd2df6f7bb15783548de417`,
dla kalibracji Edge
`81f4b1aac38020e23fa719f65847d5eeaa0de144156decf7c27b91bfd350146f`.
Seria główna używała `--edge-gpu-mb 10240 --edge-batch-tokens 8192`.
Plan MTL0 przewidywał 7579 MiB na wagi, 1264 MiB na bufor roboczy
i 384 MiB rezerwy. Pilot miał odpowiednio 9216 MiB budżetu i 2048
tokenów na partię. Wyniki pilota podajemy osobno.

## Jak sprawdzaliśmy obliczenia

Na zestawie jakości porównaliśmy `basal export --upstream` z referencjami
FP32 na CPU przez `basal compare`. To te same wejścia i referencje,
co w [pomiarze na pełnych wagach](../metal-mini-full-2026-12-21/README.md).
W obu modelach są 44 przykłady bench. System One dodaje dwa odczyty
Omni i cztery Bielika. Referencje bench Omni pochodzą z 3.0.7,
System One Omni i oba zestawy Bielika z 3.0.5. Porównujemy logity
liter, rozkłady przed i po kalibracji oraz decyzje na obu rozkładach.
Dodatkowo sprawdzamy przejścia przez 90% dla maksymalnego
prawdopodobieństwa. Ten próg jest diagnostyczny.

Dla syntetycznych długości zbudowaliśmy oddzielne referencje FP32
z 3.0.7 przez `tools/reference/export_reference_v3.py`. Dopasowujemy
długość i SHA-256 listy identyfikatorów tokenów, a nie tylko wybór litery.
Dla Rust łączymy osobny eksport z odpowiedzią z rozgrzewki
`bench-requests`. Ten program zapisuje posortowane czasy i jedną
odpowiedź na długość. Nie sprawdza każdego powtórzenia osobno.
Skrypt upstreamu sprawdza też każdą odpowiedź po rozgrzewce.

Do 16 384 tokenów podstawową referencję liczono na CPU. Wagi wydawcy w BF16
rozszerzyliśmy dokładnie do FP32. Przy ograniczonej pamięci używaliśmy
plików mapowanych do pamięci lub rozszerzaliśmy macierze każdej warstwy
w momencie jej wykonywania. Omni korzysta z `Gemma4Forward`.
Dla Bielika adapter referencyjny obsługuje maskę dwukierunkową w HF eager.
Dwa procesy przy większych długościach zakończyły się sygnałem SIGTERM.
Ograniczyliśmy liczbę wierszy zapytań w jednym wywołaniu do 256
z zachowaniem całej osi kluczy. Powtórzenie przy 2048 tokenach
dało identyczne liczby jak bez podziału, a przy 512 potwierdziliśmy
identyczność po przejściu na ładowanie warstw na żądanie.

Powyżej 16 384 tokenów część obliczeń referencyjnych wykonywała lokalna
RTX 4060 8 GB w FP32 z wyłączonym TF32. Jej czasu nie używamy
w porównaniach. W Omni przenieśliśmy duże projekcje i SDPA w trybie
math, wcześniej dzieląc zapytania. W Bieliku przenosiliśmy po jednej
warstwie, wyliczając przyczynową maskę uwagi dla 256 zapytań naraz
i MLP po 2048 tokenów. Oba warianty zachowują pełny zakres widocznych
kluczy. To adaptacje do ograniczeń pamięci. Przy 8192 i 16 384
tokenach sprawdziliśmy je również względem CPU.
Decyzje przed i po kalibracji zgodziły się na obu długościach w każdym
modelu. Największa różnica po kalibracji wyniosła 0,000316 punktu
procentowego dla Omni oraz 0,004074 punktu dla Bielika.

Także w referencji Bielika upstream ostrzega o użyciu kalibracji
z innego silnika. Adapter wymaga parametrów FP32 w chwili obliczeń.
Użycie temperatur wydawcy nie potwierdza certyfikacji progów
automatycznych akcji dla żadnej z badanych ścieżek.

## Skąd pochodzi zmiana czasu Omni

### Pilot

Poniżej mediany po dwóch próbach, w ms. A to poprzedni kod
(`a2830bbd`, `mini-last-token.v2`). B i F (`6f33474b`, v3)
rozszerzają odczyt ostatniego tokenu i dzielą uwagę na kafle.
E to upstream Edge z mniejszym budżetem pilota.

| Tokeny | A BF16 | B BF16 | F FP16 | E F16 |
|---:|---:|---:|---:|---:|
| 64 | 174,4 | 173,5 | 146,8 | 120,7 |
| 128 | 299,9 | 298,9 | 247,5 | 196,4 |
| 256 | 606,6 | 546,8 | 450,3 | 349,9 |
| 512 | 1097,5 | 1123,5 | 891,3 | 680,1 |
| 513 | 2632,3 | 1184,7 | 984,2 | 733,9 |
| 1024 | 5266,9 | 2293,8 | 1837,3 | 1440,3 |
| 2048 | 11175,9 | 4566,8 | 3766,7 | 3326,7 |

B usunął skok czasu między 512 i 513. Przy 512 był jednak o 2,37%
wolniejszy od A. Na pięciu wspólnych długościach do 512 włącznie
wyniki A i B były identyczne. Edge wygrywał z F w całym pilocie.
W pilocie A przy 2048 oraz w pilocie C Bielika potwierdziliśmy
liczbę tokenów z pomiaru czasu, ale zabrakło osobnych eksportów
identyfikatorów dla tych wejść. Pilota nie wliczamy do głównych par.

### Kolejne wersje

W serii `wide` sprawdziliśmy 12 długości od 64 do 8192, w `short`
15 dalszych od 65 do 1025. Dla niżej opisanych wersji użyliśmy trzech
powtórzeń, o ile nie podano inaczej. Porównania między wersjami
korzystają z wcześniejszych pomiarów tych samych wejść.
Dodatnia zmiana czasu oznacza regresję.

- D i G (`ae227279`, v4) wprowadziły kafle globalnej uwagi przyczynowej
  i widoki K/V. Wobec B i F różnice liczbowe wśród 12 długości
  wystąpiły tylko przy 4097. Po skróceniu tabel RoPE i projekcji
  ostatniego zapytania (`494f9651`) wersja v6 (`e7f550d3`, K FP16
  i V BF16) liczy zakres okna bezpośrednio w softmaksie FP32.
  K w dwóch próbach wygrał z Edge tylko przy 4096, 4097 i 8192.
  Przy 512 czasy ok. 1010 i 1365 ms wskazują na duży rozrzut.
- P (`d2cd3b61`, v8) połączył iloczyny uwagi FP16 z akumulacją
  i softmaksem FP32 (`e8410d33`), wybór kafli Steel oraz GELU
  z mnożeniem dla osadzeń warstw. P był szybszy od K na 12/12
  długości i od Edge na 6/12, od 1024 tokenów. Błąd po kalibracji
  na zestawie jakości wzrósł. Q w BF16 zachował liczby V na 46
  odczytach i siedmiu wspólnych długościach.
- W i Y (`9ead40b9`, v9) ograniczyły wielkość kafla wyników uwagi
  dla długich dokumentów i wprowadziły automatyczny wybór FP16 przy
  tabelach na hoście na M1 Pro. Wyniki W i Y były identyczne z P
  i Q na zestawie jakości. W i P zwróciły identyczne liczby na
  12/12 długości. Powtórzenie w kolejności W, Edge potwierdziło
  przewagę od 1024. Zmiany median obu silników względem pierwszej
  serii wynosiły poniżej 0,4%.
- Z (`e93408ee`, kod inferencji `ed00d540`) łączy skalowanie,
  normalizację i dodawanie osadzeń warstw. Czasy spadły na 12/12
  długości wobec W, mediana o 0,77%. Alternatywny GEMV jednego
  wiersza N (`661ab112`) poprawił wynik Z przy 64 i 128 o 0,7–0,8%,
  ale mediana zmiany na 12 długościach wyniosła −0,04%. Zostawiliśmy
  GEMV Candle. Z i N zachowały liczby W na 46 i 12 odczytach.
- S (`7205ba72`) grupuje kafle korzystające z tych samych wag,
  dopisuje globalne K/V do bufora dokumentu i kończy pośrednie
  fragmenty po ostatnim producencie K/V. Zachował liczby Z na 27/27
  długości i W do 16 384. Wyprzedził Z na 19/27 długości oraz
  Edge na 7/27. Zysk wobec Z przy 65–96 i 129–160 wynosił 7–10%.
- O (`27e9b707`, v12) łączy RMSNorm z dodawaniem połączenia
  rezydualnego i zmienia kolejność redukcji. Wyprzedził S na 27/27
  długości, typowo o 0,87%, Edge na 8/27. X (`9835a27b`, v13)
  badany osobno na bazie bez O współdzieli przygotowane K/V ostatniego
  zapytania i zmienia grupowanie kafli o 64 wierszach. Wyprzedził S
  na 25/27 długości, typowo o 0,96%. Nie rozdzielamy efektów tych
  dwóch zmian w X.
- M (`d73d4063`, v14) łączy obie zmiany. Wyprzedził X na 27/27,
  O na 24/27 i Edge na 9/27 długości. Heads (`06c8f6e0`) kopiuje
  osiem wartości FP16 naraz podczas zamiany osi głów i tokenów.
  Logity i prawdopodobieństwa były identyczne z M na 46 odczytach
  jakości i 27 dodatkowych wejściach. Czas spadł na 27/27 długości,
  mediana o 9,51%. Heads wyprzedził Edge na 21/27. Pozostały straty
  przy 65, 80, 127, 129, 160 i 257, największa 5,90% przy 129.
- v15 (`c19f02f8`) wektoryzuje też dwie wcześniejsze normalizacje.
  Względem M skrócił czas na 18/27 długości, mediana o 0,16%,
  ale wydłużył przy 480 o 6,24% i przy 544 o 3,13%. Maksymalny
  błąd po kalibracji wzrósł. Nie przyjęliśmy tego wariantu.
- v16 (`2dcdfcdb`) używa przyczynowego SDPA w pierwszym oknie
  do 512 tokenów zamiast mnożeń i osobnego softmaksu. W pięciu
  próbach wyprzedził M na wszystkich 15 długościach do 512,
  typowo o 3,27%. Dla sześciu większych długości do 1025 liczby
  były identyczne z M. Wygrane z Edge na 6/21 długości obejmują
  256, gdzie przewaga 0,17% mieści się w rozrzucie. SDPA w Steel
  skaluje zapytania przez log₂(e) zaokrąglone do FP16. Sam ten
  współczynnik przesuwa skalę o ok. −0,022%.
- v17 (`eddf1d7e`) stosuje SDPA dla pierwszych 512 zapytań
  na bazie Heads, także przy długościach do 1024. Pierwsze 15 punktów
  było liczbowo identycznych z v16, sześć powyżej 1024 z M.
  Względem Heads mediana czasu wzrosła o 0,51%, a przy 513–1024
  v17 przegrał wszystkie sześć porównań. Odrzuciliśmy tę zmianę.
- Mini32 (`89c92f7d`) dodaje konfigurację Steel 32 × 32 × 32 dla
  krótkich projekcji. W siedmiu zmierzonych przypadkach spełniających
  warunek wyboru kafla (65, 80, 96, 129, 160, 257 i 480) wszystkie
  mediany były niższe niż w Heads i Edge. Typowe skrócenie czasu
  wyniosło odpowiednio 3,61% i 3,05%. W całej serii pięciu powtórzeń
  na 21 długościach Mini32 wygrał z Edge w 20 przypadkach.
  Przy 127 przegrał o 2,59%. Względem Heads wszystkie 46 odczytów
  jakości i 21 długości zachowały identyczne liczby.
- Near (`c0486660`) dopełnia jednorazowo wejście MLP dla prawie
  pełnych kafli i odcina dodane wiersze po trzeciej projekcji.
  W pięciu próbach skrócił czas względem Heads przy 127 i 511
  do 191,89 i 632,81 ms. W dodatkowej serii w kolejności 511, 127,
  po siedem prób, mediany spadły z 647,14 do 633,08 i z 198,74
  do 191,04 ms. Wszystkie próby Near były szybsze od wszystkich
  prób Heads na obu długościach. Liczby zgadzały się z Heads
  na 46 i 21 odczytach.

### Omni na zestawie jakości

Maksima dotyczą wszystkich 46 odczytów, łącznie z System One.
Różnice prawdopodobieństw podajemy w punktach procentowych.

| Wariant | Maks. Δ logitu | Maks. Δ przed (pkt proc.) | Maks. Δ po (pkt proc.) | Zgodne decyzje po |
|---|---:|---:|---:|---:|
| B | 0,16552 | 0,5111 | 0,5919 | 46/46 |
| F | 0,01272 | 0,0611 | 0,0676 | 46/46 |
| K | 0,01710 | 0,0395 | 0,0391 | 46/46 |
| V | 0,14712 | 0,8267 | 0,7214 | 46/46 |
| P | 0,01632 | 0,3182 | 0,2930 | 46/46 |
| Q | 0,14712 | 0,8267 | 0,7214 | 46/46 |
| W | 0,01632 | 0,3182 | 0,2930 | 46/46 |
| Y | 0,14712 | 0,8267 | 0,7214 | 46/46 |
| Z | 0,01632 | 0,3182 | 0,2930 | 46/46 |
| N | 0,01632 | 0,3182 | 0,2930 | 46/46 |
| S | 0,01632 | 0,3182 | 0,2930 | 46/46 |
| O | 0,02778 | 0,3066 | 0,2827 | 46/46 |
| X | 0,01841 | 0,3633 | 0,3346 | 46/46 |
| M | 0,01739 | 0,3191 | 0,2949 | 46/46 |
| heads | 0,01739 | 0,3191 | 0,2949 | 46/46 |
| v15 | 0,01817 | 0,4058 | 0,3736 | 46/46 |
| v16 | 0,02287 | 0,1096 | 0,1086 | 46/46 |
| v17 | 0,02287 | 0,1096 | 0,1086 | 46/46 |
| mini32 | 0,01739 | 0,3191 | 0,2949 | 46/46 |
| near | 0,01739 | 0,3191 | 0,2949 | 46/46 |
| join | 0,01739 | 0,3191 | 0,2949 | 46/46 |

W tych seriach przed kalibracją również uzyskaliśmy 46/46 decyzji
jak w FP32. W zestawie jakości obu modeli nie zaobserwowaliśmy
przejść przez diagnostyczny próg 90% względem FP32, przed ani po
kalibracji. Zestaw długości jest syntetyczny. Nie uzasadnia wniosku
o braku zmian decyzji w szczególności blisko remisu.

Wariant Join stosuje FP16 w profilu M1 Pro. Przy `--dtype auto`
wymaga jawnego `--table-offload on`, `--kernels fused`,
`--inference-mode auto`, braku kwantyzacji i adaptacyjnego planu.
Jawne FP16 na M1 Pro może włączyć te kernele również bez tabel
na hoście. Nie mierzyliśmy tej konfiguracji. Jawne BF16 pozwala
zachować dotychczasową precyzję. W `doctor` ogólna estymacja
precyzji może nadal wskazywać BF16. FP16 zajmuje tyle samo bajtów.
Precyzję przebiegu potwierdzaliśmy w metadanych załadowanego backendu.

### Pomiary operacji na GPU

Profil diagnostyczny `6d06a4e7` rozdzielił etapy barierami GPU.
Przy 2048 tokenach przygotowanie wejścia zajęło około 163 ms, projekcje
Q/K/V 810 ms, uwaga 1004 ms, projekcja wyjścia 186 ms, a MLP razem
z osadzeniami warstw 2080 ms. Bariery zmieniają wykonanie, więc tych
czasów nie porównujemy bezpośrednio z czasem odpowiedzi.

- W pierwszym pomiarze GEMM zebraliśmy 1656 wierszy dla dziewięciu
  długości i ośmiu kształtów. Własne kafle 32 i 64 przegrywały
  z najlepszymi ustawieniami Steel. Dla co najmniej 64 wierszy
  maksymalna różnica względem Candle wyniosła zero. Przy jednym
  wierszu osiągnęła 0,000977. Pozostał GEMV Candle.
- W Z przetestowaliśmy jeszcze 10 konfiguracji Steel. Dla 2400
  porównań z Candle na 40 kształtach różnica wyniosła zero.
  Przy projekcji 10 240 × 2560 i 96 lub 160 wierszach stosunek czasu W
  do najlepszego nowego kafla osiągnął odpowiednio 1,605 i 1,655.
  Dużą część tego zysku dawała sama zmiana kolejności grup wątków.
- Ułożenie wag w panelach (`3a8dfaa6`, 1288 wierszy) nie przyniosło
  stałej korzyści. Panel 16 wygrał z S tylko w 2 z 28 prób dużych
  projekcji. Panel 32 przegrał wszystkie 56 porównań.
  Warianty ze współdzieleniem danych w grupie wątków
  (`2af65244`, 2112 wierszy) przegrały po 88/88 porównań z M.
  Dopełnianie wejścia osobno dla każdego mnożenia wygrywało w 31/88
  parach, mediana stosunku M do czasu z dopełnieniem wyniosła 0,9984.
  Wszystkie te wyniki liczbowe były zgodne z Candle.

Liczby wierszy powyżej dotyczą surowych danych. W archiwum
zachowaliśmy skrócone zestawienia. Z pierwszej serii są to 216
pomiarów Candle i dwóch własnych kerneli oraz 72 najlepsze kafle
Steel, po jednym na kształt i długość. Z Z zachowaliśmy 160 wierszy,
z eksperymentu paneli 56, a ze współdzielenia danych 88. Zakresy
porównań z Candle na wszystkich surowych wierszach pochodzą z kontroli
w trakcie pomiaru. Nie da się ich przeliczyć z samego archiwum.

W archiwum `trace.json` zawiera osiem wierszy (rozgrzewka i próba
przy 64, 512, 513 i 2048). Po długości i czasie przygotowania w ns
następują cztery czasy w ns (Q/K/V, uwaga, wyjście, MLP z osadzeniami)
dla warstw 0–22, potem te same pola dla 23 i dla 24–41.
W plikach GEMM pierwsze trzy liczby oznaczają M, K i N.
`gemm.json` podaje dalej kod kernela (0 dla Candle), ms i maksymalną
różnicę. `steel.json` i `extraSteel.json` podają BM, BN, BK, WM, WN,
logarytm swizzle, ms i różnicę. W `extraSteel.json` każdy blok czterech
wierszy opisuje Candle, najlepszy wcześniejszy i nowy kafel oraz W.
W `panel.json` następne pola to ms dla Candle, paneli 16, 32 oraz S,
potem różnice obu paneli. W `coop.json` są to ms dla Candle, coop2,
coop4, dopełnienia do 32 i M oraz różnice trzech eksperymentów.
`swizzle64.json` podaje czasy z tego samego pomiaru dla kafla
64 × 32 × 32 i czterech ustawień grupowania (0–3).

## Bezpieczeństwo i granice porównania

- **GAP dla Omni powyżej 8192.** W upstreamie 3.0.7
  `native/edge/src/model.h` definiuje `max_causal = 8192`.
  `native/edge/src/edge.cpp` odrzuca dłuższą sekwencję.
  Samo podniesienie budżetu GPU lub rozmiaru partii tego nie zmienia.
  Modele dwukierunkowe w trybie MLX wymagają `--mlx-forward metal`
  (`basal/server.py`), a `basal/mlx_metal.py` przyjmuje tam Llamę.
  Nie zastępowaliśmy Omni innym checkpointem ani nie skracaliśmy
  pytań. Brak czasu upstreamu nie jest wygraną Rust.
- **STOP dla MPS.** Próba eager w BF16 przy ładowaniu osiągnęła
  poziom presji pamięci 2 przy rezerwie 4,11 GiB. Nie uzyskaliśmy
  czasu odpowiedzi. Przy zatrzymywaniu grupy procesów pierwszy
  nadzorca otrzymał `EPERM`. Proces zakończył się bez pozostawienia
  procesów potomnych. Po poprawce sprawdziliśmy osobno zatrzymywanie
  grup i dodatkowy nadzór na wypadek zakończenia głównego nadzorcy.
  Nie ponawialiśmy MPS.
- Mac pracował na zasilaniu sieciowym, z jednym procesem obliczeniowym
  naraz i obniżonym priorytetem. Pilnowaliśmy minimum 20 GB wolnego
  miejsca, z wcześniejszym zatrzymaniem przy 23 GB. Rezerwa RAM to
  suma wolnych stron i stron opartych na plikach. Progi zatrzymania
  obejmowały rezerwę poniżej 3 GiB, wzrost presji pamięci powyżej 1,
  przyrost swapu o 256 MiB lub powtarzające się zapisy do swapu,
  ostrzeżenia termiczne i utratę zasilania sieciowego.
  Przed najdłuższymi próbami wymagaliśmy dodatkowo prognozy szczytu
  i co najmniej 18 GiB rezerwy.
- Przy eksporcie `shortEdgeS` wystąpił pojedynczy przyrost
  o 20 stron zapisu do swapu. Zajętość wzrosła z 238,31 do
  238,62 MiB. Przed kolejnym procesem wstrzymaliśmy pomiary do
  potwierdzenia stabilizacji. Pomiarów czasu nie prowadziliśmy
  równocześnie z eksportem.

### Wybrane pomiary zasobów

Odczyty pochodzą z lokalnych logów nadzorcy. Archiwum publiczne
nie zawiera surowej telemetrii i nie pozwala przeliczyć tych wartości.
Minimalna rezerwa i maksymalny RSS pochodzą z nadzoru całego procesu.
RSS nie obejmuje wprost wszystkich alokacji GPU. Na Apple Silicon CPU
i GPU dzielą pamięć. Różnicy między RSS a rezerwą nie można traktować
jako pamięci zajętej przez inny proces.

| Proces | Min. rezerwa RAM (GiB) | Szczyt RSS (MiB) |
|---|---:|---:|
| Join, kontrola jakości | 8,80 | 7906 |
| Join, 12 długości | 7,98 | 8367 |
| Join, 15 krótszych | 8,92 | 8564 |
| Join, 26 nowych | 7,65 | 8494 |
| Edge, powtórka 12 długości | 7,60 | 15 424 |
| Edge, powtórka 15 krótszych | 8,27 | 14 254 |
| Edge, 26 nowych | 7,94 | 14 656 |
| Bielik R, powtórka do 8192 | 7,10 | 7516 |
| Bielik R, 8193–16 384 | 6,06 | 12 299 |
| Bielik U, kontrola jakości | 7,90 | 12 303 |
| MLX, 8193–12 288 | 5,405 | 8151 |
| MLX, 16 384 | 5,76 | 9000 |

W seriach Join oraz powtórce Edge wolne miejsce na dysku nie spadło
poniżej odpowiednio 43,61 i 44,09 GB. Presja utrzymywała się na
poziomie 1, bez ostrzeżeń termicznych i nowych zapisów do swapu.
W osobnej próbie po Join nadzór zatrzymał oczekiwanie po utracie
zasilania sieciowego przed załadowaniem Bielika. W chwili zatrzymania
rezerwa wynosiła 13,42 GiB, wolny dysk 43,66 GB.

### Czego nie potwierdziliśmy

- **GAP dla Omni na M1 Pro ponad 32 768.** Podczas oczekiwania na 18 GiB
  przed 65 536 dostępna rezerwa osiągnęła najwyżej 17,746 GiB.
  Pozostały tylko referencje FP32 dla 65 536 i 131 072. Dla pięciu
  eksportów Heads ponad 8192 zabrakło przy ponownym starcie 17 GiB
  wymaganych do pomiaru czasu. Nie podajemy czasu eksportu jako latencji.
- **GAP dla Bielika w Join.** Zestawienie główne dotyczy 14 par
  R z MLX oraz osobnej kontroli odczytu U. Po utracie zasilania
  nie udało się wykonać na Join eksportów ani kontroli czasu Bielika.
  Dla 11 nowych długości od 85 do 3072 mamy tylko MLX (`freshL`)
  i referencje FP32. Przy 6144 zabrakło 18 GiB do dodatkowej próby MLX.
  Nie liczymy żadnej z tych długości jako wygranej.
- **GAP przy 24 576 i 32 768 dla Bielika.** Mamy tylko referencje FP32.
  W R już przy 16 384 rezerwa spadła o około 12,3 GiB. W I (`6ca32564`)
  podzieliliśmy MLP na części od 2048 do 4095 wierszy w celu
  ograniczenia wymaganej pamięci. Przed sprawdzeniem I przy 8193–16 384
  rezerwa nie osiągnęła wymaganych 18 GiB. Nie przenieśliśmy tej zmiany
  do Join. Przy 32 768 w FP32 prawdopodobieństwo zwycięskiej odpowiedzi
  to tylko 52,29%, więc zachowania decyzji nie można ekstrapolować.
- **GAP dla BF16 po integracji.** Ostatnią kontrolą jakości BF16
  był Y. Późniejsze zmiany dotyczą także zarządzania K/V i obsługi
  fragmentów. Nie mamy ponownego pomiaru BF16 w Join.
- **GAP dla dwóch dalszych eksperymentów Omni.** Fill (`edfff5a0`)
  dopełnia większą część niepełnych kafli MLP. v18 (`73ac8282`)
  wektoryzuje normalizację przy 2–256 wierszach fragmentu, co zmienia
  kolejność obliczeń również na krótkich końcówkach długich tekstów.
  Oba warianty przeszły kompilację i Metal Clippy. W dwóch ośmiominutowych
  oknach rezerwa osiągnęła odpowiednio 12,862 i 10,633 GiB, poniżej
  wymaganych 14 GiB. Żaden nie wchodzi do Join. Przy 4098, 4196, 4352
  i 4353 są tylko referencje FP32 na potrzeby sprawdzenia końcówek.

## Dane i odtworzenie

- URI `hf://buckets/itsoltech/basal-rs/measurements/metal-context-2026-12-21/be659d57c0c745185a66e9e66824b6a04633ba73e8ccddb0a8875ef8722a0739/measurement-data.tar.gz`
- SHA-256 `be659d57c0c745185a66e9e66824b6a04633ba73e8ccddb0a8875ef8722a0739`

W katalogu `reports/metal-context-2026-12-21/` archiwum są skrypty,
`series.json` z przypisaniem plików do serii oraz wynik `summary.json`.
Plik `binaries.json` wiąże kody serii Rust z rewizją oraz SHA-256
binarki, także dla wariantów zbudowanych bez pomiaru. `pairs.json`
wskazuje pary do głównych tabel i grupy eksportów sprawdzanych
w `paired.py`. Wyniki tej kontroli zawiera `paired.json`.
Podkatalog `measurements/` zawiera dane liczbowe bez ścieżek lokalnych.

- `ref-*.json` zawierają referencje FP32. W `control-*.json` są
  powtórki na CPU i lokalnej karcie CUDA. Pole `ids` to SHA-256 kompaktowej
  listy JSON identyfikatorów tokenów.
- Pliki `quality*` zawierają wynik porównania oraz tablice logitów,
  prawdopodobieństw przed kalibracją i po niej, w tej kolejności.
  Pliki `edge*` i `*Edge*` to osobne eksporty długości. W nazwach serii
  czasowych E oznacza silnik Edge, L oznacza MLX. Przyrostek `xl`
  rozdziela procesy uruchamiane dla różnych zakresów.
- W plikach czasowych pole `ms` zawiera wszystkie próby po rozgrzewce.
  Rust sortuje je według czasu. Pliki `multiB.json` i `ref-multi.json`
  dotyczą trzech żądań wielopytaniowych. Wyniki `R-tree`, `U-single`,
  `U-tree` zapisaliśmy w tej kolejności. Skrypty `record.py`
  i `multi_results.py` pokazują, jak wydzieliliśmy liczby z wyników.
- Pełne surowe logi, eksporty i pliki binarne pozostały poza archiwum.
  Eksperymentalne rewizje w opisie identyfikują lokalne wersje pomiarowe.
  Dane do porównań można odczytać bez tych rewizji.

Pobrania z autoryzacją i anonimowe do osobnych katalogów potwierdziły
SHA-256 archiwum, wszystkie sumy plików (161) i wynik obliczeń audytu.

### Weryfikacja bez GPU

W osobnej powłoce z Pythonem 3 i narzędziem `hf` wykonaj poniższe polecenia.

```sh
set -eu
cd "$(mktemp -d)"
key=metal-context-2026-12-21
sha=be659d57c0c745185a66e9e66824b6a04633ba73e8ccddb0a8875ef8722a0739
hf buckets cp "hf://buckets/itsoltech/basal-rs/measurements/$key/$sha/measurement-data.tar.gz" data.tar.gz
echo "$sha  data.tar.gz" | shasum -a 256 -c -
tar -xzf data.tar.gz
shasum -a 256 -c SHA256SUMS
data=$PWD/reports/$key
python3 -I "$data/audit.py" "$data" > result.json
cmp result.json "$data/summary.json"
python3 -I "$data/paired.py" --measurement-artifacts "$data" > pairs-result.json
cmp pairs-result.json "$data/paired.json"
```

### Odtworzenie jednej pary

Na gałęzi `perf/metal-mini-norm` wybierz rewizję `395ede84` dla Omni
(Join) lub `42b0b36b` dla Bielika (R). Zbuduj każdą binarkę osobno
poleceniem `cargo build --locked --release -p basal-cli --bin basal -j2`.
Użyj środowiska Pythona upstreamu 3.0.7 z zależnościami podanymi w metodzie.
`OMNI` wskazuje katalog modelu z oryginalnym tokenizerem, konfiguracją
i kalibracją, `GGUF` plik F16, `BASAL` binarkę, a `data` katalog
z poprzedniego bloku. Ustaw zewnętrzny nadzór zasobów dla każdego procesu.
Poniższe polecenia same nie sprawdzają stanu Maca.

```sh
: "${OMNI:?}" "${GGUF:?}" "${BASAL:?}" "${data:?}"
work=$(mktemp -d)
python3 -I "$data/cases.py" omni 512 > "$work/questions.jsonl"
nice -n 15 python3 "$data/upstream.py" edge "$OMNI" "$work/questions.jsonl" "$work/edge.jsonl" \
  --gguf "$GGUF" --gpu-mb 10240 --batch-tokens 8192 --reps 3
mkdir "$work/inputs"
: > "$work/inputs/bench.jsonl"
cp "$work/questions.jsonl" "$work/inputs/systemone.jsonl"
nice -n 15 "$BASAL" export --upstream --inputs "$work/inputs" --out "$work/export" \
  --model "$OMNI" --table-offload on --orders 1 --batching single
nice -n 15 "$BASAL" bench-requests --model "$OMNI" --table-offload on --orders 1 \
  --batching single --requests "$work/questions.jsonl" --reps 3 --out "$work/rust.json"
```

Dla Bielika użyj `cases.py bielik`, trybu `mlx` w `upstream.py`
i katalogu Bielika. Pomiń opcje GGUF, budżetu Edge i umieszczenia tabel.
Przed porównaniem czasów sprawdź zgodność identyfikatorów tokenów
w eksporcie Rust i wynikach upstreamu. Wejścia do kontroli jakości opisuje
[poprzedni raport](../metal-mini-full-2026-12-21/README.md#dane-i-odtworzenie).
Skrypty `fp32.py`, `bielik_fp32.py`, `omni_long.py` i `bielik_long.py`
pokazują adaptacje referencji. Używają `export_reference_v3` z
`tools/reference` oraz `BASAL_UPSTREAM` wskazującego checkout 3.0.7.
