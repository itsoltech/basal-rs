# Nano i Mini na dwóch kartach Ada przy długościach do 8192 tokenów

20 grudnia 2026 r. Porównaliśmy odpowiedzi basal-rs z Basalem 3.0.7 Remka Kinasa i z obliczoną osobno referencją FP32. Sprawdziliśmy też, kiedy równoległe wysyłanie tych samych żądań zmienia wybór albo decyzję o automatyzacji.

**Długie dokumenty.** Na obu kartach Nano Q8 Edge, Nano BF16 i Mini W8A16 poprawnie sklasyfikowały wszystkie 36 syntetycznych raportów. Wynik zgadzał się z upstreamem i FP32 również po przesunięciu polecenia w głąb dokumentu. Próba obejmowała tylko dwa rodzaje poleceń. Przy 8193 tokenach oba serwery Edge na obu kartach zgodnie zwróciły HTTP 422. Kolejne żądanie zakończyło się HTTP 200 z dokładnie takim samym wyborem, prawdopodobieństwem i pewnością jak na początku. To jedyne cztery odmowy w 5514 zapisanych odpowiedziach.

**Zgodność na krótkich tekstach.** Przy pojedynczych żądaniach z próby ogólnej każdy wariant Rust wybrał tę samą klasę co odpowiadający mu wariant upstreamu w 192/192 przypadkach na każdej karcie. W próbie celowej na RTX 6000 Ada Mini miał dwie różnice na 64 wybory. Na RTX 4060 Nano BF16 zakwalifikował do automatyzacji jedną błędną odpowiedź, którą upstream skierowałby do sprawdzenia. Identyczna liczba poprawnych odpowiedzi może więc ukryć różnicę istotną dla użytkownika.

**Czas odpowiedzi.** Nano Q8 Edge miał niższą medianę niż upstream przy każdej z 12 badanych długości na obu kartach. W każdym badanym punkcie od 257 do 4097 tokenów Nano BF16 i Mini W8A16 miały wyższe mediany niż upstream na obu kartach. Na RTX 6000 Ada przy 4096 tokenach mediana Nano BF16 wyniosła 488 ms wobec 251 ms, a Mini 883 ms wobec 506 ms. Na RTX 4060 przy 8192 tokenach oba modele ponownie były szybsze od upstreamu.

## Odpowiedzi pojedyncze

Próg automatyzacji symulujemy po pomiarze. Liczymy odpowiedź jako automatyczną, gdy jej pewność wynosi co najmniej 90%. Poprawność ustalamy według etykiety, także gdy FP32 wybiera inną klasę.

- Kolumny z etykietami pokazują kolejno liczbę poprawnych odpowiedzi w całej próbie, wszystkich odpowiedzi automatycznych i błędnych wśród automatycznych.
- W porównaniach par pierwsza liczba oznacza różnice wyboru klasy, druga różnice kwalifikacji do automatyzacji. Każde żądanie może liczyć się w obu kategoriach.
- Δp to średnia i największa bezwzględna różnica prawdopodobieństwa klasy `calendar` w punktach procentowych po kalibracji. Dla obu wariantów Nano punktem odniesienia jest bazowy Nano FP32.

### Próba ogólna, 192 polecenia

| RTX | Model | Rust i etykiety | Upstream i etykiety | Rust vs upstream | Rust vs FP32 | Upstream vs FP32 | Δp Rust vs FP32 [p.p.] |
|---|---|---:|---:|---:|---:|---:|---:|
| 4060 | Nano Q8 | 178 / 149 / 6 | 178 / 149 / 6 | 0 / 0 | 0 / 1 | 0 / 1 | 0,345 / 4,027 |
| 4060 | Nano BF16 | 178 / 148 / 6 | 178 / 149 / 6 | 0 / 1 | 0 / 2 | 0 / 1 | 0,183 / 2,356 |
| 4060 | Mini W8A16 | 171 / 161 / 7 | 171 / 161 / 7 | 0 / 0 | 0 / 0 | 0 / 0 | 0,162 / 2,425 |
| 6000 Ada | Nano Q8 | 179 / 147 / 6 | 179 / 147 / 6 | 0 / 0 | 1 / 1 | 1 / 1 | 0,358 / 3,987 |
| 6000 Ada | Nano BF16 | 178 / 148 / 6 | 178 / 148 / 6 | 0 / 0 | 0 / 0 | 0 / 0 | 0,155 / 2,046 |
| 6000 Ada | Mini W8A16 | 171 / 162 / 7 | 171 / 162 / 7 | 0 / 0 | 0 / 1 | 0 / 1 | 0,174 / 3,190 |

W referencji FP32 te same trzy liczby dla Nano wyniosły 178 / 148 / 6, a dla Mini 171 / 161 / 7.

### Próba celowa, 64 polecenia

| RTX | Model | Rust i etykiety | Upstream i etykiety | Rust vs upstream | Rust vs FP32 | Upstream vs FP32 | Δp Rust vs FP32 [p.p.] |
|---|---|---:|---:|---:|---:|---:|---:|
| 4060 | Nano Q8 | 46 / 26 / 0 | 46 / 26 / 0 | 0 / 0 | 3 / 8 | 3 / 8 | 0,781 / 3,493 |
| 4060 | Nano BF16 | 46 / 23 / 1 | 46 / 23 / 0 | 0 / 6 | 3 / 3 | 3 / 3 | 0,416 / 2,331 |
| 4060 | Mini W8A16 | 49 / 29 / 1 | 49 / 30 / 1 | 0 / 1 | 1 / 2 | 1 / 3 | 0,476 / 1,960 |
| 6000 Ada | Nano Q8 | 47 / 27 / 0 | 47 / 27 / 0 | 0 / 0 | 2 / 11 | 2 / 11 | 0,854 / 3,364 |
| 6000 Ada | Nano BF16 | 48 / 22 / 1 | 48 / 21 / 1 | 0 / 1 | 1 / 4 | 1 / 5 | 0,420 / 2,996 |
| 6000 Ada | Mini W8A16 | 48 / 31 / 1 | 48 / 29 / 1 | 2 / 2 | 2 / 4 | 0 / 2 | 0,538 / 2,865 |

W referencji FP32 te same trzy liczby dla Nano wyniosły 49 / 22 / 1, a dla Mini 48 / 27 / 0.

### Dokumenty syntetyczne, 36 raportów

| RTX | Model | Rust i etykiety | Upstream i etykiety | Rust vs upstream | Rust vs FP32 | Upstream vs FP32 | Δp Rust vs FP32 [p.p.] |
|---|---|---:|---:|---:|---:|---:|---:|
| 4060 | Nano Q8 | 36 / 36 / 0 | 36 / 36 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0,083 / 0,918 |
| 4060 | Nano BF16 | 36 / 36 / 0 | 36 / 36 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0,050 / 1,044 |
| 4060 | Mini W8A16 | 36 / 36 / 0 | 36 / 36 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0,008 / 0,080 |
| 6000 Ada | Nano Q8 | 36 / 36 / 0 | 36 / 36 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0,080 / 0,840 |
| 6000 Ada | Nano BF16 | 36 / 36 / 0 | 36 / 36 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0,037 / 0,502 |
| 6000 Ada | Mini W8A16 | 36 / 36 / 0 | 36 / 36 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0,011 / 0,107 |

W referencji FP32 te same trzy liczby dla Nano wyniosły 36 / 36 / 0, a dla Mini 36 / 36 / 0.

## Długość i czas odpowiedzi

Mediana trzech czasów klienta HTTP w ms dla każdej długości, bez równoległych wywołań. Pierwsza liczba dotyczy Rust, druga odpowiadającego trybu upstreamu. Każdy punkt zawiera trzy różne raporty. Pomiar służy wykrywaniu dużych skoków czasu, nie pozwala oszacować p99.

### RTX 4060

| Tokeny promptu | Nano Q8 [ms] | Nano BF16 [ms] | Mini W8A16 [ms] |
|---:|---:|---:|---:|
| 192 | 23,4 / 24,6 | 33,3 / 31,4 | 69,4 / 76,2 |
| 255 | 23,5 / 23,9 | 33,4 / 31,7 | 81,6 / 77,0 |
| 256 | 23,4 / 23,8 | 33,2 / 32,1 | 80,3 / 76,8 |
| 257 | 33,6 / 34,6 | 69,9 / 51,0 | 149,2 / 137,5 |
| 512 | 34,3 / 34,8 | 105,3 / 50,4 | 238,0 / 136,5 |
| 1024 | 61,8 / 63,5 | 238,4 / 110,1 | 496,5 / 295,7 |
| 2048 | 122,5 / 123,4 | 575,7 / 286,9 | 1118,7 / 743,0 |
| 4095 | 292,4 / 305,3 | 1570,7 / 921,6 | 2731,0 / 2057,5 |
| 4096 | 290,9 / 308,0 | 1565,9 / 921,0 | 2729,4 / 2058,2 |
| 4097 | 311,4 / 320,9 | 1450,0 / 949,6 | 2573,6 / 2110,7 |
| 6144 | 494,6 / 511,0 | 2228,6 / 1997,7 | 3916,1 / 4130,2 |
| 8192 | 741,7 / 765,8 | 3132,0 / 3650,4 | 5396,7 / 7087,3 |

### RTX 6000 Ada

| Tokeny promptu | Nano Q8 [ms] | Nano BF16 [ms] | Mini W8A16 [ms] |
|---:|---:|---:|---:|
| 192 | 8,6 / 13,6 | 14,0 / 17,3 | 27,3 / 28,5 |
| 255 | 9,0 / 16,6 | 16,3 / 18,1 | 30,4 / 31,8 |
| 256 | 8,9 / 14,3 | 15,7 / 18,2 | 30,1 / 31,6 |
| 257 | 11,6 / 16,5 | 23,3 / 19,4 | 47,0 / 33,0 |
| 512 | 12,4 / 17,6 | 32,6 / 24,0 | 69,2 / 46,8 |
| 1024 | 21,5 / 26,8 | 70,8 / 37,6 | 148,0 / 81,3 |
| 2048 | 41,4 / 49,2 | 164,9 / 88,4 | 342,9 / 189,8 |
| 4095 | 102,2 / 109,7 | 496,5 / 251,3 | 891,2 / 503,8 |
| 4096 | 89,1 / 110,1 | 488,1 / 250,7 | 883,4 / 505,7 |
| 4097 | 98,8 / 117,7 | 600,7 / 365,6 | 861,3 / 724,0 |
| 6144 | 165,4 / 194,8 | 862,3 / 521,8 | 1300,4 / 997,6 |
| 8192 | 254,0 / 288,1 | 1196,9 / 833,9 | 1787,2 / 1605,4 |

## Równoległe żądania

Porównujemy to samo żądanie wysłane osobno i w grupie czterech klientów. W 32 odpowiedziach przypadających na jeden serwer i kartę podajemy liczbę zmienionych wartości liczbowych, wyborów i kwalifikacji przy progu 90%. W kolumnie liczbowej liczymy odpowiedzi, w których zmieniło się prawdopodobieństwo klasy kalendarza lub pewność. Ostatnie kolumny pokazują największą zmianę prawdopodobieństwa klasy kalendarza.

| RTX | Model | Rust, liczby / wybór / próg | Upstream, liczby / wybór / próg | Maks. Δp Rust [p.p.] | Maks. Δp upstream [p.p.] |
|---|---|---:|---:|---:|---:|
| 4060 | Nano Q8 | 0 / 0 / 0 | 0 / 0 / 0 | 0,00000 | 0,00000 |
| 4060 | Nano BF16 | 11 / 0 / 1 | 19 / 0 / 0 | 2,32849 | 1,23899 |
| 4060 | Mini W8A16 | 12 / 0 / 1 | 21 / 0 / 2 | 0,91660 | 1,53738 |
| 6000 Ada | Nano Q8 | 0 / 0 / 0 | 0 / 0 / 0 | 0,00000 | 0,00000 |
| 6000 Ada | Nano BF16 | 12 / 0 / 0 | 27 / 0 / 1 | 1,90076 | 1,30548 |
| 6000 Ada | Mini W8A16 | 12 / 1 / 2 | 28 / 1 / 2 | 0,84396 | 1,40342 |

### Osobna próba Mini przy progu 90%

Każdy proces Rust najpierw obsłużył osobno 64 celowo wybrane polecenia. Potem te same polecenia wysłaliśmy w 16 grupach po cztery, trzykrotnie w tej samej kolejności. Poniżej 192 porównania na proces. Ostatnia kolumna pokazuje medianę i p95 opóźnienia klienta w ruchu równoległym.

| RTX | Budżet tokenów | Odpowiedzi ze wspólnej partii | Zmiana liczb | Zmiana wyboru | Zmiana kwalifikacji | Mediana / p95 [ms] |
|---|---:|---:|---:|---:|---:|---:|
| 4060 | 8192 | 191 | 191 | 0 | 4 | 144,7 / 147,3 |
| 4060 | 1 | 0 | 0 | 0 | 0 | 128,2 / 204,8 |
| 6000 Ada | 8192 | 192 | 192 | 5 | 4 | 48,2 / 49,8 |
| 6000 Ada | 1 | 0 | 0 | 0 | 0 | 57,4 / 90,9 |

Przy budżecie 1 serwer przyjmował każde z tych żądań osobno, bez skracania wejścia. Na obu kartach odtworzył wtedy dokładnie liczby z prób pojedynczych we wszystkich 192 powtórzeniach. W każdym nowym procesie 64 pojedyncze odpowiedzi Mini miały identyczne wybory i obie porównywane liczby jak w serii głównej. Izolacja podniosła jednak p95 na obu kartach. To narzędzie do diagnozy. Nie wykazaliśmy ogólnej deterministyczności ani korzyści ze zmiany ustawień produkcyjnych.

Na RTX 6000 Ada pięć zmian wyboru przy wspólnej partii dotyczyło tylko dwóch poleceń, 377 i 611. Na każdej karcie odnotowaliśmy po cztery zmiany kwalifikacji. Wszystkie dotyczyły poprawnych odpowiedzi. Przy każdym budżecie Mini automatyzował również tę samą błędną odpowiedź dla indeksu 546 we wszystkich trzech powtórzeniach. Samo rozdzielenie żądań nie usunęło tego błędu.

### Kiedy zmienia się decyzja

Indeksy pochodzą z pliku źródłowego MASSIVE PL po podziale w repozytorium i są liczone od zera. Każdy z poniższych przykładów ma etykietę `other`.

- **Pomyłka powyżej progu, indeks 143.** Nano BF16 na RTX 4060 wybrał `calendar` na obu serwerach. Rust zwrócił 90,420% pewności, upstream 89,892%, a FP32 90,542%. Przy progu 90% tylko upstream zatrzymałby błędną automatyzację.
- **Zmiana wyboru bez automatyzacji, indeks 377.** Na RTX 6000 Ada Mini w Rust wybrał pojedynczo `other` z pewnością 50,512%. W grupie z indeksami 313, 405 i 446 wybrał `calendar` z pewnością 50,005%. Pojedynczo upstream wybrał `calendar` z pewnością 50,306%, a FP32 z pewnością 50,632%. Przy indeksie 611 to upstream i FP32 wybrały poprawną klasę, a Rust pojedynczo się pomylił.
- **Zmiana kwalifikacji bez zmiany wyboru, indeks 313.** Na RTX 4060 Mini w Rust wybrał `other` z pewnością 89,911% pojedynczo i 90,042% w tej samej grupie czterech poleceń w serii głównej. FP32 zwrócił 89,837%. W ruchu równoległym odpowiedź przeszłaby bez sprawdzania.

### Różnice między kartami

Porównaliśmy 292 pojedyncze odpowiedzi Rust dla każdego wariantu na tych samych wejściach. W Nano Q8 zmieniły się dwa wybory i siedem kwalifikacji do automatyzacji. W Nano BF16 zmieniły się dwa wybory i pięć kwalifikacji, w Mini jeden wybór i trzy kwalifikacje. Wszystkie te przypadki dotyczyły krótkich poleceń. Karty miały różne sterowniki i środowiska uruchomieniowe. Pomiar nie pozwala przypisać tych zmian wyłącznie sprzętowi.

Na każdej karcie z osobna Nano Q8 miał 292/292 wyborów i kwalifikacji zgodnych z upstreamem. Największa różnica prawdopodobieństwa klasy kalendarza między serwerami wyniosła 0,000243 p.p. na RTX 4060 i 0,000209 p.p. na RTX 6000 Ada. W próbie ogólnej indeks 177 wyjaśnia dodatkową poprawną odpowiedź względem FP32 na RTX 6000 Ada. Obie implementacje Edge wybrały `other`, a FP32 `calendar`.

## Pamięć GPU i granice długości

Maksimum zaobserwowane podczas głównej serii w MiB dla całej karty. Obie liczby obejmują rezerwacje pamięci przez biblioteki. Pierwsza dotyczy Rust, druga upstreamu. Osobne przebiegi FP32 na RTX 6000 Ada osiągnęły 10 214 MiB dla Nano i 18 504 MiB dla Mini.

| RTX | Nano Q8 | Nano BF16 | Mini W8A16 |
|---|---:|---:|---:|
| 4060 | 3264 / 3264 | 4454 / 7006 | 5510 / 7778 |
| 6000 Ada | 3628 / 3628 | 4872 / 13 766 | 5960 / 16 398 |

W Rust po przekroczeniu 256 tokenów kończy się skracanie obliczeń do ostatniego tokenu w profilu Nano BF16 i Mini. Przy 257 tokenach na RTX 4060 mediana Mini wzrosła z 80,3 do 149,2 ms, a na RTX 6000 Ada z 30,1 do 47,0 ms. Powyżej 4096 tokenów modele wychodzą też z zakresu uwagi dwukierunkowej. Nie mierzyliśmy czasu poszczególnych operacji. Dane uzasadniają osobne profilowanie zakresu 257–4096 i ponowne porównanie odpowiedzi przy zmianie kształtu partii.

## Modele i sprzęt

Użyliśmy [tego samego środowiska i modeli co w porównaniu przepustowości](../omni-tiles-2026-12-20/README.md#co-i-jak-mierzymy). Obie karty to SM89 na Linuksie x86_64. RTX 4060 ma 8 GB VRAM, sterownik 615.78.08 i PyTorch 2.11.0+cu128. RTX 6000 Ada ma 48 GB VRAM, sterownik 580.159.03 i PyTorch 2.11.0+cu130.

- [basal-rs](https://github.com/itsoltech/basal-rs/tree/1351808d9f832deded8b941ee46937a6a0b9509e), kompilacja release CUDA 12.9.1 dla SM89. Na obu kartach binarka miała SHA-256 `1fdf1aa04366b89855536c3595806f638713e6bf6d5f8d2ceed011f77be8cc68`. Późniejszy commit `763f7429` dodawał tylko raport. Sprawdziliśmy tę samą wersję silnika bez zmian w kodzie.
- [Basal 3.0.7 Remka Kinasa](https://github.com/rkinas/basal/tree/f871378959c4dbe8c72fdc4af035fcb4ed73fafc) zapewnia bibliotekę Edge ABI 1, tryby serwera odniesienia i referencję FP32. Modele pochodzą z rewizji [Nano](https://huggingface.co/Remek/basal-omni-2.0-nano/tree/bac6fe4106361459088a42e6038106f6993b9802), [Mini](https://huggingface.co/Remek/basal-omni-2.0-mini/tree/b536a8ad60f8dde12560378b4f36042197387012) i [GGUF Nano Q8](https://huggingface.co/Remek/basal-omni-2.0-nano-GGUF/tree/8d4cb3812177c5e71c6cb2f3345c378b5f7b3997).
- Nano Q8 na obu serwerach korzysta z tej samej biblioteki Edge CUDA z czterema wątkami. W Rust pozostawiliśmy domyślne grupowanie. W Nano BF16 i Mini W8A16 użyliśmy tabel na hoście oraz w Rust opcjonalnego `--omni-last-token`. Profil ogranicza część obliczeń do ostatniego tokenu w krótkich tekstach do 256 tokenów. Upstream pracował odpowiednio w trybach `fast-nocompile` i `int8`.
- FP32 obliczyliśmy osobno dla obu bazowych modeli safetensors na RTX 6000 Ada. Każde żądanie obsłużył serwer upstream w trybie `eager`, z implementacją obliczeń Gemma z Basala 3.0.7, parametrem `--dtype float32` i włączonym trybem deterministycznym, który wyłącza TF32. Nano Q8 porównujemy z FP32 bazowego Nano. Każdy wariant korzysta ze swojej kalibracji. Temperatura wyboru spośród dwóch opcji jest wspólna dla wariantów Nano (1,090508) i osobno dla wariantów Mini (1,122462). Jeden porządek opcji, bez pamięci podręcznej odpowiedzi. Porównujemy końcowe odpowiedzi HTTP po kalibracji, w tym prawdopodobieństwo klasy kalendarza i pewność. Nie rejestrowaliśmy logitów ani tensorów pośrednich.
- W każdym przebiegu wykonywaliśmy trzy żądania rozgrzewki, następnie 292 pojedyncze, w tym 36 raportów. W trybach serwujących wykonaliśmy potem osiem grup po cztery równoległe żądania. Dwie grupy dotyczyły wyłącznie krótkich poleceń, pozostałe mieszały długości do 4097 tokenów. Każda grupa startowała po zakończeniu poprzedniej. Klienci nawiązali osobne połączenia i czekali na wspólny sygnał. Nagłówek Rust wskazuje rozmiar partii serwera. Zero w śladzie upstreamu oznacza brak nagłówka. Wspólny start nie gwarantuje wspólnej partii. Po tych próbach Edge dostał również wejście ponad limit. Wszystkie procesy głównej serii otrzymały na koniec ponownie pierwsze polecenie.
- Czas klienta liczony jest od wysłania żądania do odczytu całej odpowiedzi, po nawiązaniu połączenia. Szczyt zajętości pamięci całej karty pochodzi z próbkowania co 100 ms podczas ruchu i nie obejmuje ładowania. Pomiary są krótkie i odbywały się kolejno, z osobnym procesem dla każdego wariantu. Nie traktujemy ich jako porównania maksymalnej przepustowości.

## Dane i ograniczenia

Pierwsze 192 polecenia wybraliśmy przed tym pomiarem przez sortowanie 1263 indeksów [MASSIVE PL](../../examples/optimize-massive-pl/README.md) według SHA-256 tekstu `omni-long-pl-{indeks}`. Zestaw źródłowy był już wykorzystywany we wcześniejszych pracach. W kolejnej, rozłącznej próbie uwzględniliśmy indeksy 377, 313, 405, 446, 143 i 546, o ile nie weszły do pierwszej próby. Dopełniliśmy ją do 64 pozycji, wybierając na podstawie [poprzednich wyników C4a](../omni-tiles-2026-12-20/README.md) polecenia bliskie 90% albo 50% pewności. Archiwum zawiera dokładne listy. Próba celowa służy wykrywaniu rozbieżności, więc jej częstości nie przenosimy na ruch produkcyjny.

Raporty syntetyczne mają sekcje z zapisami kontroli i jedno jawne polecenie na początku, w środku lub pod koniec. Polecenia dotyczą przełożenia spotkania albo wysłania e-maila. Zmieniają się też wpisy tła i wypełnienie, aby osiągnąć dokładną długość po dodaniu pytania i opcji. Etykieta wynika z polecenia. Każda długość ma trzy przykłady, lecz cały zestaw opiera się na dwóch poleceniach. Ten pomiar sprawdza odczyt wyraźnej informacji na tle długiego tekstu. Nie pozwala przewidzieć trafności na umowach, fakturach ani tekstach z wieloma sprzecznymi instrukcjami.

Źródło krótkich poleceń to [MASSIVE 1.1](https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz) © Amazon.com Inc. or its affiliates, [FitzGerald i in.](https://arxiv.org/abs/2204.08582), oparte na [SLURP, Bastianelli i in.](https://aclanthology.org/2020.emnlp-main.588/). Dobór próby i mapowanie na dwie klasy pochodzą z basal-rs. Dane i ich adaptacja na licencji [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Zobacz [NOTICE](../../examples/optimize-massive-pl/NOTICE.md).

## Archiwum i odtwarzanie

- URI `hf://buckets/itsoltech/basal-rs/measurements/omni-long-2026-12-20/c14429580a591a5e9e583f3244a0c31c8ae2bba586a3bf3f33c3a10107586060/measurement-data.tar.gz`
- SHA-256 `c14429580a591a5e9e583f3244a0c31c8ae2bba586a3bf3f33c3a10107586060`

W katalogu `reports/omni-long-2026-12-20` są listy indeksów, mapowanie kolejności na etykiety, generatory, klienci HTTP, audyt oraz `summary.json`. Katalogi `4060` i `ada` zawierają po jednym podkatalogu na wariant. Przedrostki `edge`, `nano` i `mini` oznaczają Nano Q8, Nano BF16 i Mini W8A16. Końcówki `rs`, `up` i `fp` oznaczają Rust, odpowiadający mu tryb upstreamu i referencję FP32. W próbie Mini `shared` oznacza budżet 8192, `solo` budżet 1. Każdy wariant zawiera `identity.json`, `trace.jsonl` i `samples.gpu`. Kolejne kolumny próbek to zajętość pamięci w MiB, wykorzystanie GPU w procentach, zegary SM i pamięci w MHz, temperatura w °C oraz limit mocy w W.

W śladach i audycie `index` oznacza pozycję w `mapping.json` od zera. Dla krótkich poleceń pole `i` wskazuje indeks w `holdout.jsonl`. W przypadku powtórzeń te same indeksy mogą wystąpić wielokrotnie. Archiwum nie zawiera treści żądań. Oba pobrania, z logowaniem i anonimowe, miały prawidłowy SHA-256, 61/61 sum plików i identyczny wynik ponownego audytu.

### Sprawdzenie danych

W katalogu głównym repozytorium z Pythonem 3.11+ i narzędziem `hf` wykonaj poniższe polecenia.

```sh
set -eu
name=omni-long-2026-12-20
sha=c14429580a591a5e9e583f3244a0c31c8ae2bba586a3bf3f33c3a10107586060
mkdir -p .cache/measurement-artifacts
work=$(mktemp -d "$PWD/.cache/measurement-artifacts/$name-XXXXXX")
hf buckets cp "hf://buckets/itsoltech/basal-rs/measurements/$name/$sha/measurement-data.tar.gz" "$work/data.tar.gz"
echo "$sha  $work/data.tar.gz" | sha256sum -c -
tar -xzf "$work/data.tar.gz" -C "$work"
(cd "$work" && sha256sum -c SHA256SUMS)
d="$work/reports/$name"
python3 "$d/audit.py" "$d" > "$work/summary.json"
cmp "$work/summary.json" "$d/summary.json"
```

### Odtworzenie ruchu

Do zbudowania wejść użyliśmy `tokenizers==0.23.3`. Ustaw `NANO` na katalog bazowego modelu Nano z podanej rewizji, z plikiem `tokenizer.json`. Skrypt odtwarza dane na podstawie indeksów, więc nie wymaga wcześniejszych archiwów.

```sh
(cd examples/optimize-massive-pl && sha256sum -c SHA256SUMS)
python3 "$d/build.py" "$NANO/tokenizer.json" "$work/requests.jsonl"
echo "511e34b43b701db02efbf9b50b42011aa8593f15a306569c0336fb404bc543ef  $work/requests.jsonl" | sha256sum -c -
```

Użyj [parametrów serwerów i ustawień wątków](../omni-307-rtx4060-2026-12-20/README.md#powtórzenie-ruchu). Zachowaj jeden porządek, `--context-overflow refuse` i w Rust `--strict-calibration`. W Edge pomiń `batch_window_ms`. Dla Nano BF16 i Mini dodaj w Rust `--omni-last-token`. W obu serwerach dla tych modeli użyj `--table-offload on`. W osobnej próbie `mini-solo` dołącz w Rust `--max-batch-tokens 1`. Referencja FP32 dla każdego modelu bazowego wymaga polecenia upstreamu z poniższymi opcjami.

```sh
python3 -m basal.server --model "$NANO" --orders 1 --device cuda --mode eager \
  --dtype float32 --eager-forward basal --table-offload on --deterministic \
  --context-overflow refuse --host 127.0.0.1 --port 19647
```

Dla Mini zastąp ścieżkę Nano katalogiem bazowego Mini. W powłoce z ustawionymi `work` i `d` uruchom klienta dla każdego serwera osobno. Zmień `run` na nazwę wariantu, np. `mini-fp`, `edge-up`, `nano-rs` lub `mini-solo`. Każdy przebieg wymaga świeżego procesu. Kolejność dopuszczania do partii i czasy odpowiedzi mogą się różnić.

```sh
run=nano-fp
export PORT=19647 LOOPBACK=127.0.0.1
case "$run" in
  mini-shared|mini-solo) client=focus.py ;;
  *) client=traffic.py ;;
esac
trial=$(mktemp -d "$work/$run-XXXXXX")
curl -fsS "http://$LOOPBACK:$PORT/v1/models" > "$trial/models.json"
nvidia-smi --query-gpu=memory.used,utilization.gpu,clocks.sm,clocks.mem,temperature.gpu,power.limit \
  --format=csv,noheader,nounits -i 0 -lms 100 > "$trial/samples.gpu" &
sampler=$!
trap 'kill "$sampler" 2>/dev/null || true' EXIT
(cd "$work" && python3 "$d/$client" "$run" "$trial/trace.jsonl")
kill "$sampler"
wait "$sampler" || true
trap - EXIT
```
