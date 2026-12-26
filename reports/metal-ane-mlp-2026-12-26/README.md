# Omni 2.0 Mini na M1 Pro z pierwszym MLP w Core ML i Metal

**Pozostawiamy Metal jako domyślną ścieżkę.** Równoległe obliczenie
części pierwszego MLP przez Core ML skróciło czas odpowiedzi na długich
wejściach o kilka milisekund. W polskich pytaniach oba warianty zachowały
wszystkie poprawne decyzje, ale żaden nie poprawił jednocześnie dokładności
logitów i prawdopodobieństw względem FP32.

Na ośmiu polskich pytaniach przyspieszenie względem upstreamu Edge
wyniosło **1,108×** dla hybrydy i **1,103×** dla samego Metal
(mediany ilorazów). Wszystkie trzy silniki odpowiedziały poprawnie.
Mediana różnic czasu między hybrydą i Metal wyniosła 5,51 ms na korzyść hybrydy.
W pięciu z ośmiu par zakresy czasów tych dwóch wersji się nakładały.

Na osobnym zadaniu z powtarzanymi kolorami wariant przekazujący
do Core ML 256 wierszy ze środka wejścia uzyskał
**1,117× względem upstreamu Edge 3.0.7** na ośmiu długościach
511–1536 tokenów. Ten sam silnik działający wyłącznie na Metal uzyskał
**1,112× względem Edge**. Większość przewagi była więc obecna już
w wersji bazowej. Mediana różnic po włączeniu Core ML na siedmiu
aktywnych długościach wyniosła 4,14 ms na korzyść hybrydy.
W sześciu z tych siedmiu porównań zakresy czasów się nakładały.

## Jak działa eksperyment

MacBook Pro, M1 Pro z 32 GiB pamięci, macOS 27.0.1, Xcode 27.0.
Każde żądanie zawiera jedno pytanie tekstowe i jedną kolejność odpowiedzi.
Rust 1.95.0, Candle 0.11.0, release, Metal, FP16, tabele na hoście.
Użyliśmy pełnych wag `Remek/basal-omni-2.0-mini` z rewizji
`b536a8ad60f8dde12560378b4f36042197387012` bez kwantyzacji.
Pozostałe 41 warstw, uwaga i kalibracja działają jak w Join.

Pierwsza warstwa podaje na wejście MLP znormalizowane wiersze po 2560
liczb. Każdy wiersz można przetwarzać niezależnie do chwili dodania
wyniku do strumienia rezydualnego. Program Core ML wykonuje trzy
projekcje jako sploty 1 × 1. Dwie rozszerzają wejście do 10 240 kanałów.
Po GELU z przybliżeniem tanh i mnożeniu trzecia wraca do 2560 kanałów.
Każdy program ma jeden stały kształt i 150 MiB samych macierzy FP16.

| Wariant | Rewizja | Wybór wierszy pierwszego MLP |
|---|---|---|
| Metal (Join) | `395ede84` | Wszystkie wiersze na GPU |
| Prefiks | `bf464347` | 2–64 w Core ML z dopełnieniem do 64, 65–256 do 256. Przy 512–4096 pierwsze 256 w Core ML i reszta na Metal. Poza tym Metal |
| Sonda prefiksu | `0ca4b327` | Ten sam podział, dodatkowy warunek `two_way` i jedna rejestracja na długość |
| Środek | `03f0bc14` | Przy 512–4096 wiersze o indeksach 128–383 w Core ML, pozostałe na Metal. Poza tym Metal |

Reguły dotyczą liczby wierszy we fragmencie przetwarzanym przez model.
Na długich wejściach Core ML działa w osobnym wątku. Wariant środkowy
łączy początek i koniec do jednego obliczenia MLP na GPU, po czym przywraca
kolejność wierszy. Transpozycje FP16 w obu kierunkach wykonuje GPU.
Pozwala to odczytać z GPU tylko potrzebny wycinek. Zmieniliśmy równocześnie
położenie wycinka i sposób kopiowania, więc porównanie ocenia cały wariant.

Oba programy powstały z oryginalnego checkpointu. Sprawdziliśmy SHA-256
macierzy BF16 przy ładowaniu i osobno zawartość `weights/weight.bin`
przed i po kompilacji grafów. Kod Objective-C działa synchronicznie
przy ustawieniu `.cpuAndNeuralEngine`. Dla 64 i 256 wierszy
`MLComputePlan` podał 16-rdzeniowy Neural Engine jako preferowane
urządzenie dla każdej z pięciu operacji. Każda dopuszcza też CPU.
**GAP** — brak sprzętowego śladu wykonania. Wyniki opisują konfigurację
Core ML z dopuszczonym CPU i ANE. Nie przypisujemy czasu wyłącznie ANE.

## Czas odpowiedzi względem upstreamu

Punktem odniesienia jest `Server.decide` z basal 3.0.7
(`f871378959c4dbe8c72fdc4af035fcb4ed73fafc`) z Edge 0.1.0,
Metal MTL0 i GGUF F16 wydawcy. Używamy wcześniejszych pomiarów z tego
samego Maca i tych samych wejść z [porównania z Edge](../metal-context-2026-12-21/README.md#co-i-jak-mierzyliśmy).
Serie `checkEwide`, `freshE` mają po trzy próby, `checkEshort` po pięć.
W dwóch poniższych tabelach czasy Edge pochodzą z wcześniejszej sesji.
Pytanie „First?” dotyczy pierwszego koloru w ciągu zaczynającym się
od „red”, po którym następują powtórzenia „blue”. Liczymy wszystkie
tokeny wraz z szablonem i opcjami. Weryfikujemy SHA-256 listy tokenów.

Dla każdego wariantu hybrydowego uruchomiliśmy oddzielny pomiar ABBA.
A to Metal, B to hybryda. Najpierw oba procesy szły od najkrótszego
wejścia, potem w odwrotnej kolejności od najdłuższego. Każdy proces
wykonał jedną rozgrzewkę i pięć prób na długość. Podajemy medianę
dziesięciu czasów `Engine::decide`, łącznie z przygotowaniem pytania,
kopiami i oczekiwaniem na obliczenia. Po stronie upstreamu wchodzi też
kolejka robocza. Pomijamy HTTP, ładowanie i rozgrzewkę. Rust zapisuje
odpowiedź z rozgrzewki. Sprawdzamy wybór i prawdopodobieństwa względem
eksportu, bez osobnej kontroli odpowiedzi w każdej próbie czasowej.

Przyspieszenie to mediana czasu Edge podzielona przez medianę czasu
Rust na tej samej długości. Wartość powyżej 1 oznacza przewagę nad Edge.
Każda długość ma równą wagę. Ostatnia kolumna podaje różnicę w ms
między hybrydą i kontrolą Metal. Znak † oznacza **SIGNAL** przy
nakładających się zakresach minimum–maksimum danej pary. To prosta
kontrola rozrzutu przy niewielu próbach. Nie wyznaczamy przedziałów
ufności. Tabele obejmują różne zestawy długości.

### Prefiks

| Tokeny | Edge (ms) | Metal (ms) | Hybryda (ms) | Edge / hybryda | Hybryda − Metal (ms) |
|---:|---:|---:|---:|---:|---:|
| 62 | 115,97 | 117,68 | 120,62 | 0,962× | 2,94 |
| 64 | 116,04 | 112,99 | 115,62 | 1,004× † | 2,64 |
| 65 | 160,99 | 158,40 | 167,31 | 0,962× | 8,91 |
| 97 | 193,17 | 194,24 | 201,86 | 0,957× | 7,62 |
| 128 | 194,93 | 185,98 | 194,21 | 1,004× † | 8,23 |
| 161 | 271,36 | 277,40 | 283,13 | 0,958× | 5,72 |
| 256 | 348,22 | 329,73 | 333,70 | 1,044× | 3,98 |
| 257 | 394,90 | 379,45 | 379,01 | 1,042× | -0,45 † |
| 511 | 677,45 | 633,54 | 632,61 | 1,071× | -0,93 † |
| 512 | 677,12 | 624,64 | 619,95 | 1,092× | -4,69 † |
| 513 | 730,65 | 700,76 | 693,50 | 1,054× | -7,26 † |
| 768 | 1044,60 | 923,72 | 919,46 | 1,136× | -4,26 |
| 1024 | 1419,61 | 1229,96 | 1222,42 | 1,161× | -7,54 † |

Prefiks uzyskał krótszą medianę niż Edge na 9/13 długościach.
Mediana przyspieszeń wyniosła 1,042×, przy samym Metal 1,043×.
Na wszystkich siedmiu wejściach do 256 tokenów przełączenie na Core ML
wydłużyło czas o 2,64–8,91 ms. Przy 257 i 511 wariant pozostawał
na Metal. Drobne różnice w tych dwóch wierszach pokazują rozrzut
między procesami. Dla 512–1024 obie kolejności dały niższe mediany
hybrydy na czterech długościach, ale jedynie przy 768 zakresy czasów
obu wersji Rust były rozłączne.

### Środek

| Tokeny | Edge (ms) | Metal (ms) | Hybryda (ms) | Edge / hybryda | Hybryda − Metal (ms) |
|---:|---:|---:|---:|---:|---:|
| 511 | 677,45 | 633,07 | 633,24 | 1,070× | 0,17 † |
| 512 | 677,12 | 625,69 | 620,72 | 1,091× | -4,97 † |
| 513 | 730,65 | 702,62 | 698,48 | 1,046× | -4,14 † |
| 640 | 850,12 | 777,64 | 774,17 | 1,098× | -3,47 † |
| 768 | 1044,60 | 923,70 | 919,64 | 1,136× | -4,06 |
| 896 | 1253,16 | 1077,49 | 1071,58 | 1,169× | -5,91 † |
| 1024 | 1419,61 | 1230,40 | 1226,16 | 1,158× | -4,23 † |
| 1536 | 2252,60 | 1841,47 | 1838,74 | 1,225× | -2,73 † |

Przy 511 tokenach wariant środkowy pozostawił całe MLP na GPU.
Na siedmiu pozostałych długościach mediana hybrydy była niższa
od mediany Metal w obu kolejnościach. Różnice wyniosły 2,73–5,91 ms.
Tylko przy 768 zakresy czasów obu wersji Rust były rozłączne.
Dla wszystkich ośmiu długości oba warianty miały krótszą medianę
od Edge. Na przykład przy 1536 tokenach z różnicy 413,86 ms
między Edge a hybrydą tylko 2,73 ms przypada na zmianę względem
kontroli Metal w tej serii.

### Polskie pytania z nowym pomiarem upstreamu

Edge i oba warianty Rust zmierzyliśmy na tych samych ośmiu pytaniach
tego samego dnia. Najpierw uruchomiliśmy Edge, Metal i środek rosnąco
według liczby tokenów. Potem odwróciliśmy obie kolejności. Każdy z
sześciu procesów wykonał jedną rozgrzewkę i pięć powtórzeń na pytanie.
Daje to po dziesięć czasów na pytanie dla każdego silnika.

| Tokeny | Edge (ms) | Metal (ms) | Środek (ms) | Edge / środek | Środek − Metal (ms) |
|---:|---:|---:|---:|---:|---:|
| 596 | 816,26 | 788,56 | 784,64 | 1,040× | -3,93 † |
| 651 | 903,33 | 863,57 | 859,78 | 1,051× | -3,79 † |
| 712 | 1000,43 | 935,54 | 929,69 | 1,076× | -5,85 |
| 762 | 1048,11 | 950,08 | 946,26 | 1,108× | -3,82 |
| 821 | 1147,49 | 1040,08 | 1034,53 | 1,109× | -5,54 † |
| 875 | 1255,32 | 1104,52 | 1099,04 | 1,142× | -5,48 |
| 945 | 1325,95 | 1198,77 | 1187,08 | 1,117× | -11,69 † |
| 1012 | 1423,54 | 1262,29 | 1255,83 | 1,134× | -6,45 † |

Na tej próbie mediana przyspieszeń względem Edge wyniosła **1,108×**
dla środka i **1,103×** dla Metal. Hybryda wyprzedziła Edge na 8/8
pytań, bez nakładania się zakresów. W obu kolejnościach uzyskała
także krótsze mediany niż Metal na 8/8 pytań. Mediana różnic to
5,51 ms, w pięciu parach zakresy się nakładały. Suma median
wyniosła 8920,43 ms dla Edge, 8143,39 ms dla Metal i 8096,84 ms
dla środka. Iloraz sum Edge i środka wynosi 1,102×. Ta miara
daje większą wagę pytaniom o dłuższym czasie odpowiedzi.

## Dokładność

Porównaliśmy logity liter, prawdopodobieństwa przed kalibracją i po niej
z obliczeniami upstreamu na CPU w FP32. Zestaw 46 odczytów obejmuje
44 przykłady bench z referencją 3.0.7 i dwa odczyty System One z 3.0.5.
Dla wszystkich pozostałych wejść referencją jest 3.0.7. Wagi BF16
rozszerzyliśmy do FP32. Dla każdej pozycji porównujemy całe wektory.
RMSE liczymy po wszystkich elementach, a przy porównaniu przykładów
bierzemy największy błąd bezwzględny w danym wektorze. Prawdopodobieństwa
są w skali 0–1. Próg 0,9 dla maksymalnego prawdopodobieństwa służy
wyłącznie do diagnostyki.

Osiem dodatkowych pytań po polsku dotyczy fikcyjnych ustaleń biblioteki.
Każde korzysta z coraz dłuższej części tej samej historii i ma dwie
możliwe odpowiedzi. Dokument zawiera m.in. plany, propozycje, korekty
i ostateczne decyzje. Klucz ustaliliśmy przed pomiarem. Ta próba
nie uczestniczyła w wyborze wierszy dla Core ML. Pytania są powiązane,
więc nie można uogólnić wyniku na niezależne dokumenty.

| Zestaw | Wariant | Maks. błąd logitu | RMSE logitów | Maks. błąd po kalibracji | RMSE po kalibracji | Zgodne decyzje |
|---|---|---:|---:|---:|---:|---:|
| Jakość (46) | Metal | 0,017389 | 0,006517 | 0,00294858 | 0,00041338 | 46/46 |
| Jakość (46) | Prefiks | 0,024792 | 0,006817 | 0,00105450 | 0,00017253 | 46/46 |
| Długości (13) | Metal | 0,029201 | 0,009407 | 0,00018853 | 0,00008136 | 13/13 |
| Długości (13) | Prefiks | 0,029201 | 0,008511 | 0,00034970 | 0,00011690 | 13/13 |
| Polski (8) | Metal | 0,009937 | 0,005114 | 0,00001729 | 0,00000680 | 8/8 |
| Polski (8) | Prefiks | 0,019505 | 0,007953 | 0,00001258 | 0,00000599 | 8/8 |
| Jakość (46) | Środek | 0,017389 | 0,006517 | 0,00294858 | 0,00041338 | 46/46 |
| Długości (16) | Metal | 0,029201 | 0,009193 | 0,00038552 | 0,00014344 | 16/16 |
| Długości (16) | Środek | 0,029201 | 0,007967 | 0,00033460 | 0,00010549 | 16/16 |
| Polski (8) | Środek | 0,015156 | 0,007652 | 0,00004563 | 0,00001657 | 8/8 |

Na 46 odczytach prefiks zmniejszył RMSE prawdopodobieństw, ale zwiększył
maksymalny błąd logitu. Po kalibracji był bliżej FP32 w 24 przypadkach,
dalej w 21, w jednym był remis. Mediana maksymalnego błędu na odczyt
zmieniła się z 0,00001162 na 0,00001189. Dla 13 wejść „First?”
prefiks był bliżej w 4, dalej w 7, a przy 257 i 511 dał identyczne
wartości jak Metal.

Środek odtworzył wartości Metal na wszystkich 46 odczytach jakości
i dziewięciu długościach do 511. Spośród siedmiu długości z aktywnym
Core ML pięć zbliżyło się do FP32 po kalibracji. Dwie oddaliły się
od referencji, przy 513 i 768 tokenach. Na tych siedmiu wejściach
łącznie RMSE prawdopodobieństw spadło z 0,00020432 do 0,00014196,
a maksymalny błąd logitu z 0,016416 do 0,006147. To wyniki dla
jednego powtarzalnego zadania z tą samą poprawną literą.

Na polskich pytaniach o długości 596–1012 tokenów FP32, Metal i obie
hybrydy dały 8/8 odpowiedzi zgodnych z kluczem. Edge także uzyskał 8/8. Jego maksymalny
błąd względem FP32 wyniósł 0,00001663 po kalibracji, a RMSE
0,00000599. Edge używa własnej kalibracji wydawcy. W referencji po
kalibracji każda zwycięska opcja dostała ponad 99% prawdopodobieństwa.
Takie pytania nie sprawdzają wrażliwości decyzji w pobliżu remisu.
Prefiks zbliżył się do FP32 po kalibracji w trzech przypadkach,
a oddalił w pięciu. Środek zbliżył się w czterech i oddalił w czterech.
W tej grupie wzrosły zarówno maksymalny błąd logitu, jak i RMSE logitów
obu hybryd. Dla środka wzrosły również obie miary błędu
prawdopodobieństw po kalibracji. To powód pozostawienia wariantu
poza domyślną ścieżką.

Środek zgodził się z FP32 na 70/70 odczytach (46 + 16 + 8), a prefiks
na 67/67 (46 + 13 + 8). Zgodność utrzymała się przed kalibracją i po
niej. W żadnym z porównań z FP32 maksymalne prawdopodobieństwo
nie przeszło przez próg 0,9.
Liczebności dotyczą odczytów. Kilka pytań może dotyczyć tych samych
dokumentów.

## Samo MLP w pierwszej warstwie

Na pierwszym wystąpieniu danej długości podczas osobnego eksportu
zapisaliśmy wejście FP16. Sonda uruchamiała oba warianty na tym samym
wejściu, naprzemiennie zmieniając kolejność. Podajemy medianę ośmiu
prób po czterech rozgrzewkach. Oczekiwanie na wcześniejsze prace GPU
poprzedza start zegara. Końcowa synchronizacja, przestawienie danych,
kopie i ponowne złożenie wierszy wchodzą do czasu. Czasu eksportu z sondą
nie używamy jako czasu odpowiedzi.

Dla zapisanego wejścia i oryginalnych macierzy BF16 po rozszerzeniu do
FP32 policzyliśmy wynik w NumPy z GELU-tanh. Błąd względny L2 to norma
różnicy podzielona przez normę tej referencji. Tabela obejmuje wszystkie
wiersze. W archiwum osobno podajemy porównanie na wierszach Core ML.

| Wariant | Tokeny | Metal (ms) | Hybryda (ms) | L2 Metal | L2 hybryda |
|---|---:|---:|---:|---:|---:|
| Prefiks | 64 | 3,318 | 4,135 | 0,0003399 | 0,0004335 |
| Prefiks | 128 | 6,236 | 12,828 | 0,0003490 | 0,0005196 |
| Prefiks | 256 | 11,297 | 13,652 | 0,0003356 | 0,0006142 |
| Prefiks | 512 | 21,547 | 14,682 | 0,0003330 | 0,0005145 |
| Prefiks | 1024 | 43,824 | 34,066 | 0,0003496 | 0,0004276 |
| Środek | 512 | 22,366 | 16,195 | 0,0003330 | 0,0005521 |
| Środek | 768 | 32,046 | 24,662 | 0,0003482 | 0,0004815 |
| Środek | 1024 | 43,335 | 34,639 | 0,0003496 | 0,0004457 |
| Środek | 1536 | 62,619 | 55,567 | 0,0003544 | 0,0004157 |

We wszystkich dziewięciu parach zakresy czasów MLP były rozłączne.
Dla 512–1536 tokenów równoległa praca skracała czas tego bloku.
Na krótkich wejściach cały blok przekazany Core ML działał wolniej.
Wszystkie wiersze zlecone Metal w obu podziałach były bitowo zgodne
z tymi samymi wierszami pełnego MLP na GPU. Dla czterech długości
środka eksport z sondą dał takie same wartości jak eksport bez sondy.

**W każdej parze względny błąd L2 całego MLP był większy z Core ML.**
Dla samych 256 środkowych wierszy L2 wynosiło 0,00079855 wobec
0,00033142 na Metal. Na tym zadaniu otrzymaliśmy te same wartości błędu wycinka
w czterech długościach. Zmiana błędu na wyjściu tego bloku nie wystarcza
do przewidzenia błędu po kalibracji całego modelu.

Pierwszy przebieg sondy prefiksu w `bf464347` zakończył się błędem
przy drugim wywołaniu dla 64 wierszy. Eksport ponownie oblicza odpowiedź
zbiorczą. Zachowaliśmy tę niepełną serię oddzielnie. W `0ca4b327`
zapisujemy tylko pierwsze wystąpienie każdej długości. Pięć pełnych
odczytów końcowych z poprawioną sondą odtworzyło wartości z eksportu
`bf464347` bez sondy. Wywołania całego modelu mierzyliśmy zawsze
z wyłączoną sondą.

## Ograniczenia i zasoby

Zmieniliśmy tylko pierwsze MLP jednego checkpointu na M1 Pro.
Nie sumujemy zysków z jednej warstwy dla 42 warstw. Programy Core ML
wymagają dodatkowych kopii wag. Program ładujemy przy
pierwszym wywołaniu danego kształtu. Nie mierzyliśmy osobno kosztu
inicjalizacji Core ML, zużycia energii, wielu klientów, mediów ani
odpowiedzi przy pełnym limicie kontekstu. Prefiks może załadować
dwa programy z macierzami po 150 MiB, środek tylko jeden.

Wersje pomiarowe wymagają zaufanego katalogu skompilowanych programów.
Zgodność grafu i jego wag potwierdziliśmy poza procesem inferencji.
W razie błędu Core ML żądanie kończy się błędem. Dla tej gałęzi
nie kwalifikowaliśmy współbieżności wielu żądań ani pracy na innych
układach Apple. Zachowaliśmy kod eksperymentu oddzielnie od domyślnego
silnika.

| Seria | Minimum rezerwy RAM (GiB) | Minimum wolnego dysku (GB) | Szczyt RSS hybrydy w pomiarze czasu (B) |
|---|---:|---:|---:|
| Prefiks, sonda i ABBA | 10,658 | 26,445 | 5 845 270 528 |
| Środek, przygotowanie i pomiary | 11,019 | 25,655 | 6 041 321 472 |
| Pytania po polsku, Edge i oba warianty Rust | 10,673 | 26,027 | 7 059 963 904 |

Wartości pochodzą z prywatnej telemetrii. Wcześniejszy eksport jakości
i przerwana sonda prefiksu miały minimum rezerwy 9,809 GiB. System
nie zgłaszał wzrostu swapu ani nowych zapisów do swapu. Przed startem
kilku procesów wstrzymała nas prognoza zajętości dysku. Powtórki
uruchomiliśmy po oszacowaniu szczytu dla konkretnych komend offline.
Próg zatrzymania pozostał na 23 GB. Zmiana dwóch roboczych kopii wag
na klony APFS zachowała SHA-256 i nie dała zauważalnego odzysku miejsca.

Czas ładowania raportowany przez silnik w pomiarach czasu odpowiedzi wyniósł około
4,4 s dla Metal, 4,8 s dla prefiksu i 4,8–4,9 s dla środka w obu zestawach. Pierwsze
wywołanie Core ML odbywa się dopiero podczas rozgrzewki.

## Dane i odtworzenie

- URI `hf://buckets/itsoltech/basal-rs/measurements/metal-ane-mlp-2026-12-26/745199a182b7a76d72913dc91b5000672da3f40362c4c69e17c503743affc407/measurement-data.tar.gz`
- SHA-256 `745199a182b7a76d72913dc91b5000672da3f40362c4c69e17c503743affc407`

Katalog `reports/metal-ane-mlp-2026-12-26/` w archiwum zawiera
`summary.json`, `binaries.json`, skrypty i trzy niezależne łatki względem
`395ede84`. Każdą stosuje się osobno w czystej kopii kodu. Łatki
służą wyłącznie do odtworzenia eksperymentu na zweryfikowanym modelu.
W `measurements/` są następujące dane.

- `ref-*` zawierają wektory FP32. Z [poprzednich pomiarów](../metal-context-2026-12-21/README.md#dane-i-odtworzenie)
  pochodzą `ref-omni`, `ref-quality-omni`, `qualityjoin`, `edgejoin`,
  `shortEdgejoin`, `freshEdgejoin` oraz trzy serie czasowe Edge.
  W plikach z wynikami `values` ma kolejno logity, rozkład surowy
  i skalibrowany. Pole `ids` oznacza SHA-256 listy identyfikatorów tokenów.
- `quality*`, `edge*` i `pl*` zawierają eksporty jakości, długości
  i pytań po polsku. Nazwa `edge` w eksporcie Rust oznacza zestaw
  wejść porównywanych z Edge. `time*` to próby hybrydy, `control*`
  to próby Metal. Przyrostek `Back` oznacza odwróconą kolejność.
  Program `records.py` pokazuje redukcję wyników.
- `plans.json` zawiera preferencje Core ML, `partial.json` przerwaną
  serię, `mlp1.json` i `mlp2.json` czasy w ns oraz porównania w kolejności
  maksimum, RMSE i względne L2. W pliku `mlp2.json` pola `*_prefix` dotyczą
  środka, a `tail_equal` obu zewnętrznych części. Logi, telemetria,
  rzeczywiste aktywacje, skompilowane programy i wagi pozostały prywatne.
  Weryfikacja bez sprzętu przelicza tabele z czasów i wektorów,
  a błędy bloku odczytuje z zapisanych podsumowań.

Pobrania z autoryzacją i anonimowe potwierdziły SHA-256 archiwum,
54/54 sum plików oraz zgodność przeliczonego podsumowania.

### Sprawdzenie bez GPU

```sh
set -eu
cd "$(mktemp -d)"
key=metal-ane-mlp-2026-12-26
sha=745199a182b7a76d72913dc91b5000672da3f40362c4c69e17c503743affc407
hf buckets cp "hf://buckets/itsoltech/basal-rs/measurements/$key/$sha/measurement-data.tar.gz" data.tar.gz
echo "$sha  data.tar.gz" | shasum -a 256 -c -
tar -xzf data.tar.gz
shasum -a 256 -c SHA256SUMS
data=$PWD/reports/$key
python3 -I "$data/analyse.py" --measurement-artifacts "$data/measurements" ane middle > result.json
cmp result.json "$data/summary.json"
```

Porównanie bajtowe sprawdziliśmy w Pythonie 3.14.

### Powtórzenie eksperymentu na Macu

`data` oznacza katalog z poprzedniego bloku. Ustaw `OMNI` na pełną ścieżkę do
katalogu modelu. Wymagany SHA-256 pliku `model.safetensors` to
`79e5e05f91e6ae539215df474b2e2ad7366b306d9379583abbc4bd47f22b8bff`.
Użyliśmy Pythona 3.12, coremltools 9.0 i NumPy 2.3.5. Eksport można
wykonać na innej maszynie. Do odtworzenia pakietu z metadanych
i tego samego lokalnego checkpointu służy `materialize.py`.
Wykonuj komendy pod nadzorem zasobów. Skrypty nie uruchamiają
automatycznie zewnętrznego nadzoru.

```sh
set -eu
: "${data:?}" "${OMNI:?}"
work=$(mktemp -d)
shard="$OMNI/model.safetensors"
echo "79e5e05f91e6ae539215df474b2e2ad7366b306d9379583abbc4bd47f22b8bff  $shard" | shasum -a 256 -c -
python3 "$data/export.py" "$shard" "$work/models"
xcrun swiftc -parse-as-library -swift-version 5 -O "$data/MLPPlan.swift" -o "$work/MLPPlan"
export BASAL_ANE_DIR="$work/models"
for n in 64 256
do
  nice -n 15 "$work/MLPPlan" compile-plan "$BASAL_ANE_DIR/$n"
  file="$BASAL_ANE_DIR/$n/MLP.mlmodelc/weights/weight.bin"
  echo "db62188c98c7f2a92a6712f732bd8354cbe706e192a19ca7be5d6da9c73fc013  $file" | shasum -a 256 -c -
done
```

Zostań w tej samej powłoce. Przejdź do czystego katalogu roboczego rewizji
`395ede84` po sprawdzeniu planu i potwierdzeniu pola `two_way`
w `basal.json`. Dla kontroli Metal pomiń łatkę i buduj z wyłączoną
zmienną `BASAL_BUILD_ANE`.
Dla prefiksu do pomiaru czasu służy `full.patch`, do sondy
`probe.patch`. Do odtworzenia ABBA zachowaj osobne binarki.

```sh
set -eu
: "${data:?}" "${OMNI:?}" "${work:?}" "${BASAL_ANE_DIR:?}"
unset BASAL_ANE_PROBE
git apply "$data/middle.patch"
BASAL_BUILD_ANE=1 cargo build --locked --release -p basal-cli --bin basal -j2
bin=target/release/basal
mkdir "$work/inputs"
: > "$work/inputs/bench.jsonl"
python3 -I "$data/cases.py" omni 511 512 513 640 768 896 1024 1536 > "$work/inputs/systemone.jsonl"
nice -n 15 "$bin" export --upstream --inputs "$work/inputs" --out "$work/export" \
  --model "$OMNI" --table-offload on --dtype f16 --orders 1 --batching single
nice -n 15 "$bin" bench-requests --requests "$work/inputs/systemone.jsonl" --reps 5 \
  --model "$OMNI" --table-offload on --dtype f16 --orders 1 --batching single --out "$work/times.json"
```

Do pomiaru bloku użyj osobnego eksportu z `BASAL_ANE_PROBE`
wskazującym nowy pusty katalog i długości z tabeli MLP. Każda długość
powinna utworzyć pliki `input`, `metal` i `hybrid`. Wyłącz zmienną
przed pomiarem czasu całego modelu. Porównanie z FP32 wykonaj przez
`python3 "$data/compare_block.py" --middle --measurement-artifacts "$probe" "$shard"`,
gdzie `probe` wskazuje katalog sondy. Dla prefiksu pomiń `--middle`.

Dane po polsku odtwarza `python3 -I "$data/polish.py"`. Wynik JSONL
podstaw w osobnym eksporcie jako `systemone.jsonl`. Na CPU uruchom
`python3 "$data/fp32.py" "$OMNI" "$questions" "$out"` z plikiem pytań,
nowym katalogiem wyników, `PYTHONPATH` wskazującym `tools/reference`
i `BASAL_UPSTREAM` wskazującym checkout 3.0.7. Warunki dla
[upstreamu Edge](../metal-context-2026-12-21/README.md#odtworzenie-jednej-pary)
i [46 odczytów jakości](../metal-mini-full-2026-12-21/README.md#dane-i-odtworzenie)
pozostały bez zmian.

Do powtórzenia czasów PL wstaw w wygenerowanych wierszach identyfikatory
`t596`, `t651`, `t712`, `t762`, `t821`, `t875`, `t945` i `t1012` zgodnie z liczbą
tokenów. Pozostaw zawartość `request` bez zmian. Użyj takiego pliku
w `bench-requests` oraz w `upstream.py edge` z opcjami
`--gpu-mb 10240 --batch-tokens 8192 --reps 5` i wagami Edge
z poprzedniego pomiaru. Do porównania identyfikatorów tokenów użyj
oryginalnego eksportu z nazwami `p1`–`p8`. W archiwum `plE`, `plA`
i `plB` to odpowiednio Edge, Metal oraz środek. Surowe czasy Edge
zachowują kolejność, Rust sortuje czasy w obrębie każdego procesu.
