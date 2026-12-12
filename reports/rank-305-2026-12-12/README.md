# Ranking i planowanie Basal 3.0.5 na dwóch kartach Ada

12 grudnia 2026 r. Porównanie lokalnych wersji Rust po PR #31.

**Wniosek.** W badanej konfiguracji FIFO największy zysk daje zebranie
gotowych kroków rankingu podczas planowania. Przy ośmiu klientach
wysyłających ten sam ranking trzech produktów RTX 4060 obsłużyła
64,20 → 90,92 żądania/s (+41,6%), a RTX 6000 Ada 203,18 → 313,82
(+54,5%). Przy czterech różnych stanach i ośmiu klientach wzrost
wyniósł odpowiednio 21,3% i 4,0%. W tym drugim przypadku p95 na RTX 6000
Ada wzrosło z 57,77 do 58,49 ms. Zwykłe pytania przy czterech klientach
miały zmianę przepustowości o −0,07% i −0,41%. Dla jednego klienta
i dużych rankingów nie wykazaliśmy powtarzalnego zysku.

## Zgodność i ograniczenia

- **PASS.** W głównym porównaniu A/D sprawdzono 3236 par odpowiedzi
  na kartę, 6472 łącznie. Sparowano tę samą pozycję cyklu, klienta
  i treść. Wszystkie zapisane odpowiedzi i ślady po odczycie JSON
  były zgodne, włącznie z wartościami liczbowymi i kolejnością rankingów.
  Potwierdzono liczniki `usage` poza `latency_ms`. Nie porównywano
  nagłówków transportowych ani surowych bajtów HTTP.
- **PASS.** Na RTX 4060 pliki `bench.jsonl` i `systemone.jsonl`
  z eksportów A i D są bajtowo identyczne dla `orders=1`, `2` i `auto`.
  Po cztery rekordy bench i dziesięć System One obejmują m.in. pytania
  warunkowe, ślady, błędy indywidualne, 32 pytania ze wspólnym stanem
  i rankingi z automatycznym podziałem przy 10, 50 i 100 kandydatach.
  `basal compare` wykazał 0 braków i 0 różnic tokenów dla 48, 96 i 48
  porządków. Rank jest porównywany przez odpowiedź, bez surowych logitów
  jego podżądań. Eksport B także był identyczny z A.
- **GAP.** Brak nowego porównania jakości z FP32 upstream. Nie zmieniano
  arytmetyki modelu. Skład partii może zmienić wybór algorytmu GEMM
  poza sprawdzoną konfiguracją. Wyniki nie obejmują domyślnego HRRN,
  drugiego toru, innego dtype, Cortex, ruchu produkcyjnego, odłączeń
  ani przeciążenia serwera. Dwa przebiegi na wersję nie wystarczają
  do wyznaczenia stabilnej granicy zysku. Zmiany czasu i regresje
  z małych prób są sygnałami do interpretacji w tym zakresie.

## Metoda

Baza A to kod z `0ae05cf9` po PR #31. Użyto tej samej binarki `145bba54`
co w [poprzednim porównaniu](../pr31-ada-2026-12-12/README.md).
Różnica w Git obejmuje wyłącznie dwa raporty. D to commit
`f950c53b` (binarka z `69f5549a`, identyczne drzewo Git). W obu przypadkach
użyto CUDA, kompilacji release dla SM89,
Basal 2.0 Mini FP16 z rewizji `cb81b32ce89b0b87e62fcdad28f0435e25c953f3`
oraz stałej tabeli GEMM na kartę. Sprzęt i tabele były następujące.

- GeForce RTX 4060 8 GiB, sterownik 615.78.08, limit 115 W,
  [tabela Mini 2.0](../../crates/basal-cli/gemm-tables/nvidia-geforce-rtx-4060--basal-2.0-mini--f16--cublaslt120901.json).
- RTX 6000 Ada Generation 48 GiB, sterownik 580.159.03, limit 300 W,
  [tabela Mini 1.5](../../crates/basal-cli/gemm-tables/nvidia-rtx-6000-ada-generation--basal-1.5-mini--f16--cublaslt120901.json).
  Mini 2.0 używa tych samych czterech kształtów macierzy. Przed serią
  dostępne było 14 246 MiB. Na karcie pozostawały inne procesy.

Zegary nie były zablokowane. Nie porównujemy bezwzględnych wyników między
kartami. W trakcie części serii rozpoznawczych na komputerze RTX 4060
pracował też kompilator. Końcową serię na RTX 4060 rozpoczęto po Clippy
i Rustdoc. Pomiary klientów i serwera odbywały się lokalnie na tej samej
maszynie. Ustawiono po cztery wątki Rayon, MKL i OMP oraz jeden OpenBLAS.
Dla każdego przebiegu uruchomiono nowy proces. Parametry serwera można
odtworzyć po podstawieniu binarki, modelu i tabeli danej karty.

```sh
"$bin" serve --model "$model" --dtype f16 --device 0 --orders 1 \
  --gemm-table "$table" --inference-mode auto --context-overflow refuse \
  --schedule fifo --long-tokens 0 --state-cache-mb 0 --no-prefix-cache --metrics
```

Budżet partii wynosił 8192 tokeny. Cache odpowiedzi był wyłączony. Każdy klient
Python wysyłał JSON do `POST /v1/basal` na stałym połączeniu HTTP/1.1.
Kolejne żądanie wysyłał po odebraniu poprzedniej odpowiedzi. Klienci
przechodzili przez wszystkie przypadki cyklicznie z przesunięciem zależnym
od numeru klienta. Rozgrzewkę pominięto w wynikach. Po niej wątki klientów
zwalniano razem. Odczyty `/metrics` wykonano poza oknem pomiaru.
Mierzono czas do odczytania całej odpowiedzi, bez dekodowania wyników.
Do porównania dopuszczano jedynie kompletne serie HTTP 200.

### Wejścia i liczebności

W każdym katalogu przebiegu `inputs.json` zawiera dokładne treści wejść.
W głównym porównaniu A–D–D–A na każdej karcie wykorzystano ten sam program.

| Scenariusz | Przypadki i ustawienia | Cykle na klienta w procesie po rozgrzewce |
|---|---|---|
| `r3` | Jeden identyczny ranking SDK, trzech kandydatów, `chunk=2`, `top=2`, dwa ekrany i jeden wybór, 555 tokenów logicznych | Kolejno 20, 16, 36, 36, 16 i 8 dla 1, 2, 4, 8, 16 i 32 klientów. Wcześniej dwa cykle |
| `different` | Cztery różne treści stanu, te same trzy produkty, `chunk=0`, `top=2`. Jeden ekran i wybór | Cztery po jednym rozgrzewkowym, osobno 4 i 8 klientów |
| `mix` | Dwa przypadki tekstowe po dwa pytania oraz dwa rankingi z `chunk=0` i `top=0` bez końcowego wyboru | Tak jak `different` |
| `short` | Cztery zwykłe przypadki po dwa pytania, `choice` oraz `noul` | 12 po dwóch rozgrzewkowych, 4 klientów |
| `r10` do `r1000` | Lista z powtarzanych kategorii z różnymi numerami, `chunk=25`, `top=5`, `limit=5` | 10, 50 i 100 kandydatów odpowiednio 8, 2 i 1 po jednym rozgrzewkowym, 4 klientów. 500 i 1000 jeden klient i jeden pomiar bez dodatkowej rozgrzewki |

Dla każdej komórki zsumowano liczby odpowiedzi i podzielono przez sumę
czasów od pierwszego wysłania do ostatniego odbioru w jej przebiegach.
Percentyle dotyczą połączonych czasów, z pozycją `ceil(q × n)`.
W tabelach pomijamy p95 poniżej 32 obserwacji. Małe liczebności, w tym
dwa odczyty dla 500 i 1000 kandydatów, służą wyłącznie diagnostyce.
Liczbę podżądań na partię wyznaczono z przyrostów `basal_batch_requests_sum`
i `basal_batch_requests_count`. Ta miara dotyczy partii schedulera.
Liczba wywołań kerneli może być inna. Identyczne prompty w jednej partii
współdzielą prefiksy również przy wyłączonych cache. `different` używa
czterech różnych stanów, więc przy ośmiu klientach treści mogą się powtarzać.

## Porównanie główne

Wartości w parach przedstawiają A → D. Zmiany procentowe obliczono przed zaokrągleniem. Każde n dotyczy jednej wersji.

### RTX 4060

| Scenariusz | Klienci | n na wersję | Żądania/s | Zmiana | p95 ms | Podżądania na partię |
|---|---:|---:|---:|---:|---:|---:|
| Rank 3 | 1 | 40 | 18,89 → 18,86 | −0,15% | 54,5 → 54,4 | 1,50 → 1,50 |
| Rank 3 | 2 | 64 | 19,90 → 37,73 | +89,62% | 108,5 → 54,2 | 1,57 → 3,00 |
| Rank 3 | 4 | 288 | 32,25 → 49,40 | +53,16% | 132,0 → 93,4 | 3,00 → 4,41 |
| Rank 3 | 8 | 576 | 64,20 → 90,92 | +41,62% | 154,0 → 94,3 | 6,45 → 8,31 |
| Rank 3 | 16 | 512 | 147,83 → 176,90 | +19,67% | 152,9 → 116,8 | 14,09 → 16,52 |
| Rank 3 | 32 | 512 | 315,65 → 309,86 | −1,83% | 130,7 → 121,9 | 28,98 → 32,00 |
| Różne stany | 4 | 128 | 24,01 → 25,96 | +8,15% | 172,5 → 159,1 | 2,00 → 2,84 |
| Różne stany | 8 | 256 | 32,85 → 39,85 | +21,31% | 288,6 → 245,9 | 4,27 → 5,57 |
| Mieszany | 4 | 128 | 49,39 → 49,37 | −0,04% | 88,0 → 89,0 | 2,00 → 2,00 |
| Mieszany | 8 | 256 | 74,17 → 79,53 | +7,23% | 126,5 → 106,6 | 4,00 → 4,00 |
| Zwykłe | 4 | 384 | 59,04 → 58,99 | −0,07% | 71,5 → 71,3 | 2,00 → 2,00 |
| Rank 10 | 4 | 64 | 13,47 → 20,94 | +55,44% | 347,8 → 206,1 | 2,03 → 2,72 |
| Rank 50 | 4 | 16 | 5,13 → 5,12 | −0,19% | — | 4,00 → 4,00 |
| Rank 100 | 4 | 8 | 2,73 → 2,78 | +1,86% | — | 6,67 → 6,67 |
| Rank 500 | 1 | 2 | 0,286 → 0,286 | −0,02% | — | 4,20 → 4,20 |
| Rank 1000 | 1 | 2 | 0,143 → 0,143 | −0,11% | — | 4,56 → 4,56 |

Przy czterech klientach p95 zwykłych żądań w serii mieszanej wyniosło 83,3 → 84,0 ms (n = 64 na wersję).
Przy ośmiu klientach p95 zwykłych żądań w serii mieszanej wyniosło 125,7 → 106,5 ms (n = 128 na wersję).

### RTX 6000 Ada

| Scenariusz | Klienci | n na wersję | Żądania/s | Zmiana | p95 ms | Podżądania na partię |
|---|---:|---:|---:|---:|---:|---:|
| Rank 3 | 1 | 40 | 69,77 → 70,33 | +0,81% | 15,0 → 14,6 | 1,50 → 1,50 |
| Rank 3 | 2 | 64 | 71,23 → 110,69 | +55,40% | 29,5 → 24,8 | 1,50 → 2,56 |
| Rank 3 | 4 | 288 | 127,69 → 145,72 | +14,12% | 34,5 → 32,4 | 3,01 → 4,04 |
| Rank 3 | 8 | 576 | 203,18 → 313,82 | +54,46% | 44,4 → 27,5 | 6,26 → 8,07 |
| Rank 3 | 16 | 512 | 479,47 → 577,38 | +20,42% | 39,3 → 33,1 | 13,84 → 16,34 |
| Rank 3 | 32 | 512 | 840,17 → 856,37 | +1,93% | 46,5 → 51,9 | 28,98 → 30,72 |
| Różne stany | 4 | 128 | 99,28 → 108,85 | +9,64% | 43,6 → 39,1 | 2,00 → 3,20 |
| Różne stany | 8 | 256 | 153,62 → 159,79 | +4,02% | 57,8 → 58,5 | 4,03 → 5,45 |
| Mieszany | 4 | 128 | 201,75 → 199,85 | −0,94% | 22,8 → 21,4 | 2,00 → 2,00 |
| Mieszany | 8 | 256 | 334,93 → 333,07 | −0,56% | 26,2 → 26,5 | 4,00 → 4,00 |
| Zwykłe | 4 | 384 | 212,29 → 211,42 | −0,41% | 21,1 → 21,0 | 2,00 → 2,00 |
| Rank 10 | 4 | 64 | 70,36 → 91,47 | +30,02% | 58,9 → 50,8 | 2,00 → 2,98 |
| Rank 50 | 4 | 16 | 17,70 → 18,91 | +6,82% | — | 3,00 → 4,00 |
| Rank 100 | 4 | 8 | 10,36 → 11,93 | +15,25% | — | 5,00 → 6,67 |
| Rank 500 | 1 | 2 | 1,175 → 1,220 | +3,79% | — | 4,20 → 4,20 |
| Rank 1000 | 1 | 2 | 0,608 → 0,630 | +3,69% | — | 4,56 → 4,56 |

Przy czterech klientach p95 zwykłych żądań w serii mieszanej wyniosło 21,3 → 21,2 ms (n = 64 na wersję).
Przy ośmiu klientach p95 zwykłych żądań w serii mieszanej wyniosło 25,6 → 26,4 ms (n = 128 na wersję).

## Dłuższe powtórzenia i sygnały regresji

Po porównaniu głównym odwrócono kolejność na D–A–A–D. Na RTX 6000 Ada
zwiększono liczbę cykli na klienta do 80, 60 i 48 przy odpowiednio
4, 8 i 32 klientach dla `r3`. Na RTX 4060 powtórzono punkt z 32 klientami
przez 64 cykle na klienta. Rozgrzewka trwała po pięć cykli. Dwa dodatkowe
przypadki na RTX 6000 Ada miały po 12 cykli przy ośmiu klientach po dwóch
rozgrzewkowych. RTX 4060 otrzymała także drugi długi blok A–D–D–A
z identyczną liczbą cykli, by sprawdzić wpływ kolejności.

| Karta i przypadek | Klienci | n na wersję | Żądania/s A → D | Zmiana | p95 ms A → D |
|---|---:|---:|---:|---:|---:|
| 4060 rank 3, D–A–A–D | 32 | 4096 | 323,82 → 318,26 | −1,72% | 118,87 → 121,01 |
| 4060 rank 3, A–D–D–A | 32 | 4096 | 307,26 → 324,81 | +5,71% | 120,71 → 118,81 |
| 6000 Ada rank 3 | 4 | 640 | 111,95 → 160,24 | +43,14% | 37,39 → 32,12 |
| 6000 Ada rank 3 | 8 | 960 | 192,06 → 304,78 | +58,69% | 44,87 → 28,40 |
| 6000 Ada rank 3 | 32 | 3072 | 884,92 → 932,62 | +5,39% | 41,30 → 40,92 |
| 6000 Ada różne stany | 8 | 768 | 123,19 → 172,06 | +39,67% | 68,72 → 49,53 |
| 6000 Ada mieszany | 8 | 768 | 314,68 → 318,61 | +1,25% | 27,66 → 27,45 |

**SIGNAL na RTX 4060 przy 32 klientach.** Krótka seria dała −1,83%
przepustowości i niższe p95, pierwsze powtórzenie −1,72% i wyższe p95.
W pierwszym długim bloku poszczególne procesy A osiągnęły 316,98 i 330,96
żądania/s, a D 315,75 i 320,82. W drugim długim bloku kierunek zmiany się odwrócił.
Po połączeniu obu długich bloków przepustowość wyniosła 315,32 → 321,50
żądania/s (+1,96%), a p95 120,33 → 120,13 ms. Na tej podstawie nie
rozstrzygamy, czy przy 32 klientach występuje trwała poprawa lub regresja.

**SIGNAL na RTX 6000 Ada.** Wzrost p95 przy 32 klientach w krótszej
serii z 46,49 do 51,92 ms nie powtórzył się w dłuższej. Przy różnych
stanach i ośmiu klientach zakres zaobserwowanego wzrostu przepustowości
od 4,02% do 39,67% pokazuje, jak wynik zależy od przebiegu.
Przy mieszanym obciążeniu p95 zwykłych pytań w serii głównej wzrosło
z 25,6 do 26,4 ms. Tych wahań nie można przypisać konkretnej operacji GPU.

**PASS.** W dodatkowych blokach porównano 14 400 par odpowiedzi
i nie znaleziono rozbieżności w zapisanych wynikach ani użyciu tokenów.
Razem z głównym A/D daje to 20 872 pary. Zestawienia A/B i B/C są
diagnostyczne i nie wchodzą do tej liczby.

## Skąd pochodzi różnica

### Planowanie na CPU

Wariant B wylicza przyrost drzewa po posortowaniu referencji dla grup
większych niż dwa prompty. Wykonanie nadal pakuje wiersze w dotychczasowym
porządku. Zniknęło kopiowanie kompletu pytań przy porządkowaniu ich według
języka i stanu. Dla jednego planu silnik korzysta też bezpośrednio z jego
przygotowanych pytań. Przy FIFO bez drugiego toru wylicza tylko budżet
wspólnej partii. Dla `chunk=0` i do 50 kandydatów nie wykonuje próbnej
tokenizacji całej listy, bo obie gałęzie i tak dają jeden ekran.
Zachowuje kontrolę wielkości rozwinięcia i rezerwację pamięci.

Profile `pa` i `pb` wykonano oddzielnie z `BASAL_PHASE_TIMING=1` i
`BASAL_HOST_TIMING=1`, bez rozgrzewki poszczególnych przypadków. Objęły
32 małe rankingi przy czterech klientach, następnie 4, 4 i 1 żądanie dla
50, 100 i 1000 kandydatów przy jednym kliencie. Dla ostatniego żądania
41 wywołań planowania zajęło w sumie 148,1 → 127,0 ms na RTX 4060
oraz 278,4 → 192,4 ms na RTX 6000 Ada. Suma czasu oczekiwania hosta
na zakończenie pracy GPU wyniosła odpowiednio 6723 → 6783 ms
i 1257 → 1376 ms. Pomiar planowania kończy się przed obliczaniem
przyrostu drzewa w kolejce. Profil obejmuje po jednej obserwacji
dużego rankingu na wariant. Nie przypisujemy różnic w nim konkretnej
zmianie kodu. W pierwszej serii A/B bez diagnostyki różnica przepustowości
dla 1000 kandydatów wyniosła −0,02% i −0,40%.

W izolowanym pomiarze `TrieSize::growth` na Ryzen 5 5600X wariant B
dla trzech i czterech promptów w pustym drzewie był wolniejszy.
Mediany wyniosły 205 → 374 ns oraz 420 → 631 ns. W D przenieśliśmy
granicę sortowania na osiem, czyli pierwszy zbadany większy rozmiar
z korzyścią w obu stanach drzewa. Dla 25 promptów czas wyniósł
34,74 → 9,93 μs przy pustym drzewie oraz 49,34 → 25,15 μs po wstawieniu
pierwszych czterech. Dla pojedynczego promptu i pustego drzewa odczytano
3,23 → 4,09 ns. Wyniki w nanosekundach są wrażliwe na kod wygenerowany
przez kompilator. Wszystkie zmierzone przyrosty tokenów były identyczne.

Do odtworzenia użyć kodu `TrieSize`, `common`, `growth` i `insert` z
`crates/basal-core/src/pack.rs` w oddzielnych modułach jednego programu
Rust 1.95.0 z `-O`, przypiętego do jednego logicznego CPU. Źródłem jest
rekord `repeated` w `orders/base-2/systemone.jsonl`. Pierwsze n ciągów
`items[].orders[].input_ids` w kolejności pliku tworzy badaną grupę.
Przygotowanie referencji i wstawienie pierwszych 0 lub 4 ciągów jest
poza pomiarem. Dla każdego n po cztery bloki A–B–B–A, następnie w osobnej
sesji A–D–D–A. Każda próbka to 20 000 wywołań przy n < 8, w pozostałych
przypadkach ⌊1 000 000 / n²⌋. Wejście i wynik przekazano przez `black_box`.
Porównujemy mediany czasów na wywołanie wewnątrz tej samej sesji.

### Kolejka

Wariant C dołącza do B dodatkowy nieblokujący odbiór maksymalnie ośmiu
gotowych kroków rankingu. Obowiązuje wyłącznie dla FIFO z polityką
`Immediate`, bez zaległości i z początkową grupą złożoną z takich
kroków. Limit 16 KiB dotyczy oszacowania rozwiniętego tekstu każdego
ekranu lub wyboru. Pierwsze inne zadanie otwiera kolejny odczyt.
Bez zmiany limitów, czekania na klientów ani przeskakiwania kolejki.
W D klasyfikacja małego kroku znajduje się przy tworzeniu podżądania.

W bloku B–C–C–B przy ośmiu klientach dla `r3` na RTX 4060 średnia liczba
podżądań na partię wzrosła z 6,96 do 8,23, a przepustowość z 74,86
do 89,48 żądania/s. Na RTX 6000 Ada było to 6,11 → 8,08 i 190,98 → 306,17.
Dla różnych stanów zmiana wyniosła odpowiednio +29,0% i +20,0%.
W ruchu mieszanym przy ośmiu klientach było to −4,5% i +22,1%, przy
niezmienionej średniej czterech podżądań na partię. Wynik ruchu
mieszanego nie pozwala przypisać uniwersalnej korzyści kolejce.

W samym A/B kierunek zmiany dla `r3` na RTX 4060 przy czterech klientach
zależał od serii (+6,4% w krótszej i −8,2% w dłuższej). Bezpośrednie
porównanie A/D jest podstawą oceny całości. Efektów z kolejnych
porównań nie należy dodawać.

## Materiały i odtworzenie

Dane znajdują się w publicznym buckecie Hugging Face.
SHA-256 archiwum to `b991c89eaa397936a8867f64565d2fc887f634899afc37afb5d739b8d40016e3`.

`hf://buckets/itsoltech/basal-rs/measurements/rank-305-2026-12-12/b991c89eaa397936a8867f64565d2fc887f634899afc37afb5d739b8d40016e3/measurement-data.tar.gz`

W pustym katalogu, przy użyciu globalnego klienta Hugging Face, pobrać i sprawdzić dane.

```sh
hash=b991c89eaa397936a8867f64565d2fc887f634899afc37afb5d739b8d40016e3
hf_bin=hf
if [ -x "$HOME/.local/bin/hf" ]; then hf_bin="$HOME/.local/bin/hf"; fi
"$hf_bin" buckets cp "hf://buckets/itsoltech/basal-rs/measurements/rank-305-2026-12-12/$hash/measurement-data.tar.gz" measurement-data.tar.gz
echo "$hash  measurement-data.tar.gz" | sha256sum -c -
tar -xzf measurement-data.tar.gz
sha256sum -c SHA256SUMS
cd reports/rank-305-2026-12-12
"$bin" compare --a orders/base-1 --b orders/final-1 --out comparison.json
```

Archiwum pobrano i sprawdzono z uwierzytelnieniem oraz anonimowo.
Wszystkie dalsze ścieżki liczone są od `reports/rank-305-2026-12-12/`.

- `input/{bench,systemone}.jsonl` i `orders/{base,cpu,final}-{1,2,auto}/`
  zawierają wejścia oraz oba pliki wynikowe z `basal export`.
  `orders/{cpu,final}-{1,2,auto}.json` to wyniki `basal compare`.
  Do powtórzenia z nowym katalogiem wyjścia użyć
  `"$bin" export --model "$model" --dtype f16 --orders 1 --gemm-table "$table" --upstream --inputs input --batching tree --out nowy`.
  Zmienić kolejność na `2` albo `auto` dla pozostałych porównań.
- W `trie.json` warianty 0 i 1 oznaczają A i B, w `trie_final.json` A i D.
  Pola zawierają m.in. liczbę wywołań, czas serii w ns i oba przyrosty.
- `4060/summary.json` i `6000/summary.json` podają nazwy porównywanych
  katalogów, liczebności, percentyle, CPU, próbki szczytowej pamięci GPU,
  czasy kolejek i partii oraz liczbę różnic. `AD` to główne porównanie,
  `AD-repeat` to dodatkowa seria w odwrotnej kolejności. Na RTX 4060 `AD-confirm` obejmuje kolejny blok `ar3,dr3,dr4,ar4`.
- Pliki `<karta>/<przebieg>/<scenariusz>-c<klienci>.json` zawierają
  `requests` jako wiersze z numerem klienta, kluczem przypadku, względnym
  początkiem i czasem w ns oraz indeksem wariantu odpowiedzi w `answers`.
  `tokens` przechowuje pola użycia poza czasem. `metrics` zawiera różnice
  liczników serwera. `resource_samples` to próbki hosta i urządzenia.
  Próba co około 100 ms może pominąć krótkie skoki. Gdy nie dało się
  wyodrębnić pamięci procesu, podano przyrost użycia karty względem stanu
  sprzed startu serwera. Nie stosować go do wyznaczania minimalnego VRAM.
- Serie `1,2,3,4` i `x1,x2,x3,x4` to A–B–B–A. Pierwsza obejmuje zwykłe
  pytania, długie rankingi i `r3` dla 1–32 klientów (24, 24, 24, 12, 6, 3 cykle).
  Druga obejmuje po 48 cykli `r3` i po 6 dla różnych stanów oraz ruchu
  mieszanego przy 4 i 8 klientach. Takiego samego ruchu użyto w bloku
  `b1,c1,c2,b2` (B–C–C–B). `fullc` odpowiada wejściom z `1`.
- `pa,pb` zawierają również `timings.json` z profilowaniem A i B.
  `t1,t2,t3` to A, B i C z zapisem śladów przy 4 klientach.
  Na RTX 6000 Ada dodatkowo `ad1,cd1,cd2,ad2` obejmują A–C–C–A
  dla `r3`, różnych stanów i ruchu mieszanego.
- `af1,d1,d2,af2` to A–D–D–A, a `dr1,ar1,ar2,dr2` to D–A–A–D.

| Binarka SM89 | Identyfikator kompilacji | SHA-256 |
|---|---|---|
| A | `145bba54` | `aa66c42a583024f9aa1e46a3e783c7a9d123d7ec7c7584bcdb7c25b3a35507c0` |
| B | drzewo `80831b51` | `4e49573bb74ebe8d62715bc5d9f23f3a8d77e1b8bb1853135129db1465d8a14c` |
| C | drzewo `f4177268` | `382c3f7539419d375c14ec2f1a06177449d37c579a496dfcadfe7cef25060c47` |
| D | `69f5549a`, drzewo `89d74115` | `6540c4b0051647f5b6fb88081c2dfe65cecbe3667ee08e7485808b680f32a02a` |

B i C były lokalnymi wariantami diagnostycznymi. Archiwum zawiera dane,
bez wag, binarek, dzienników serwera i prywatnych manifestów.
