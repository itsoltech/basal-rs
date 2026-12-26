# Omni 2.0 Mini na M1 Pro z adaptacyjnym podziałem pierwszego MLP

**Adaptive wyprzedził upstream Edge z basal 3.0.7 we wszystkich 25 przypadkach.
Mediana przyspieszenia wyniosła 1,102×, czyli czas odpowiedzi był krótszy
o 9,22%.** Kontrolna wersja Join na samym Metal już osiągała 1,100×
względem Edge. Różnica czasu Adaptive względem Join miała medianę
−0,39 ms. W każdej z 25 par zakresy czasów tych dwóch wersji pokrywały się
przynajmniej częściowo.

**Adaptive pozostaje eksperymentem.** Względny błąd L2 prawdopodobieństw
po kalibracji względem FP32 wyniósł 0,05916% dla Adaptive,
0,05122% dla Join i 0,01276% dla Edge. Zmiana poprawia wynik pierwszego
MLP, ale w pełnej inferencji nie potwierdziliśmy jednoczesnej poprawy
czasu i dokładności odpowiedzi. Nie zmieniamy domyślnej ścieżki.

## Co robi pierwszy MLP

Test dotyczy Omni 2.0 Mini na M1 Pro z 32 GiB pamięci, macOS 27.0.1
i Xcode 27.0. Używamy pełnych wag `Remek/basal-omni-2.0-mini`
z rewizji `b536a8ad60f8dde12560378b4f36042197387012` bez kwantyzacji.
Rust 1.95.0 i Candle 0.11.0, kompilacja release, FP16, tabele na hoście.
Wszystkie trzy wersje Rust mają tę samą uwagę i kalibrację. Zmieniamy
tylko MLP pierwszej z 42 warstw.

| Wersja | Rewizja | Obliczenia |
|---|---|---|
| Join | `395ede84` | Dwie oddzielne projekcje gate i up na Metal |
| Paired | `388b85a4` | Wspólny kafel wejścia dla obu projekcji na Metal |
| Adaptive | `c07f0264` | Paired na zewnętrznych wierszach i Core ML w środku |

W Paired akumulacja obu projekcji, GELU z przybliżeniem tanh i mnożenie
odbywają się w FP32. Wynik zaokrąglamy do FP16 raz, przed projekcją down.
Kernel liczy kafle 64 × 32, po cztery grupy SIMD, z ustawieniem
`MTLMathModeSafe`. Kod Rust dopełnia liczbę wierszy do wielokrotności 64 i usuwa nadmiar przed down.
Down i kontrola Join zachowują ustawienia kompilacji Candle.
W starym MLP także wyniki projekcji i GELU były zaokrąglane do FP16.

W Adaptive do Core ML trafia B kolejnych wierszy od indeksu 128. Początek oraz ostatni token zostają na GPU.
Po transpozycji i odczycie wycinka z GPU osobny wątek wywołuje Core ML,
a Metal przetwarza razem obie zewnętrzne części. Silnik czeka na zakończenie
obu obliczeń i przywraca kolejność wierszy przed dodaniem rezydualnym.
Czas obejmuje kopie, transpozycje i synchronizację.

| Wiersze w bieżącym fragmencie | B | Wykonanie |
|---:|---:|---|
| 1–511 | 0 | Join, także w Paired |
| 512–767 | 64 | Adaptive |
| 768–1535 | 128 | Adaptive |
| 1536–4096 | 256 | Adaptive |

W Paired wszystkie wiersze od 512 do 4096 zostają na GPU. Dla dokumentów
powyżej 4096 tokenów model stosuje przyczynowe fragmenty po 2048 tokenów.
Wybór zależy od liczby wierszy we fragmencie, także w ostatnim.

Programy Core ML o stałych kształtach wykonują trzy sploty 1 × 1,
GELU i mnożenie. Każdy zawiera 150 MiB macierzy FP16. Przed pomiarem
sprawdziliśmy pole `two_way`, skrót wag BF16 i skróty trzech skompilowanych
plików `weight.bin`. Dla wszystkich 15 operacji `MLComputePlan` wskazał
16-rdzeniowy Neural Engine jako urządzenie preferowane. Tryb
`.cpuAndNeuralEngine` dopuszcza też CPU. **GAP** — nie mamy sprzętowego
śladu wykonania. Czasu konfiguracji Core ML nie przypisujemy samemu ANE.

## Czas całej odpowiedzi

Punktem odniesienia jest niezmieniony upstream basal 3.0.7
(`f871378959c4dbe8c72fdc4af035fcb4ed73fafc`) z Edge 0.1.0,
Metal MTL0 i GGUF F16 wydawcy. Budżet GPU wynosił 10 240 MiB,
limit partii 8192 tokeny. Wszystkie czasy pochodzą z tego samego M1 Pro.
Każdy proces obsługiwał jednego klienta, jedno pytanie na żądanie,
jedną kolejność odpowiedzi. Długość N obejmuje szablon i odpowiedzi.

- Osiem wcześniejszych polskich pytań dotyczyło biblioteki.
  Sześć nowych dotyczyło pokazu map. Każdy zestaw rozwija wspólny tekst.
- W 11 kontrolach pytamy o pierwszy kolor w ciągu zaczynającym się
  od czerwonego. Cztery nowe długości 767, 769, 1535 i 1537 sprawdzają
  sąsiedztwo progów podziału. To powtórzenia jednego zadania.
- W głównej serii uruchomiliśmy kolejno Edge, Join i Adaptive rosnąco
  po długości, następnie Adaptive, Join i Edge malejąco. Paired mierzyliśmy
  później osobno w obu kierunkach, co utrudnia interpretację małych różnic.
  Każdy proces wykonał jedną rozgrzewkę i trzy próby na wejście.
- Mierzymy `Server.decide` z kolejką upstreamu i `Engine::decide` w Rust.
  Pomijamy HTTP, ładowanie modeli i rozgrzewki. Podczas pomiaru czasu
  sonda była wyłączona. Rust zapisuje decyzję i prawdopodobieństwa
  z rozgrzewki, Edge sprawdza każdą odpowiedź. Porównujemy listy tokenów
  z eksportów i rozgrzewek Edge przez SHA-256, w Rust również długości
  i odpowiedzi rozgrzewek z eksportami.

Podajemy mediany sześciu czasów. Przyspieszenie × to mediana Edge
podzielona przez medianę danego wariantu Rust. W podsumowaniach liczymy
medianę tych ilorazów oraz osobno medianę zmian czasu
`100 × (Rust / Edge − 1)`. Każde pytanie ma tę samą wagę.
Znak † przy różnicy oznacza nakładanie się zakresów min–max
Adaptive i Join (**SIGNAL**). To opis rozrzutu, bez przedziałów ufności.

| N | Zestaw | Edge ms | Join ms | Paired ms | Adaptive ms | Join × | Paired × | Adaptive × | Adaptive − Join ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 511 | Kolor | 677,35 | 632,29 | 632,21 | 633,22 | 1,0713 | 1,0714 | 1,0697 | 0,93 † |
| 512 | Kolor | 676,73 | 624,93 | 625,04 | 624,53 | 1,0829 | 1,0827 | 1,0836 | −0,39 † |
| 513 | Kolor | 731,14 | 701,89 | 700,48 | 701,38 | 1,0417 | 1,0438 | 1,0424 | −0,51 † |
| 554 | Mapy | 762,43 | 730,29 | 728,92 | 729,29 | 1,0440 | 1,0460 | 1,0454 | −1,01 † |
| 596 | Biblioteka | 817,17 | 788,25 | 789,39 | 789,92 | 1,0367 | 1,0352 | 1,0345 | 1,66 † |
| 629 | Mapy | 850,67 | 800,23 | 799,16 | 800,40 | 1,0630 | 1,0645 | 1,0628 | 0,17 † |
| 651 | Biblioteka | 903,02 | 863,46 | 864,59 | 865,09 | 1,0458 | 1,0445 | 1,0438 | 1,63 † |
| 697 | Mapy | 942,81 | 883,90 | 883,81 | 883,58 | 1,0667 | 1,0668 | 1,0670 | −0,32 † |
| 712 | Biblioteka | 1000,99 | 934,95 | 935,61 | 936,63 | 1,0706 | 1,0699 | 1,0687 | 1,68 † |
| 762 | Biblioteka | 1046,53 | 951,18 | 951,74 | 950,04 | 1,1002 | 1,0996 | 1,1016 | −1,14 † |
| 765 | Mapy | 1046,04 | 951,52 | 950,74 | 952,06 | 1,0993 | 1,1002 | 1,0987 | 0,54 † |
| 767 | Kolor | 1046,84 | 949,93 | 948,60 | 949,88 | 1,1020 | 1,1036 | 1,1021 | −0,05 † |
| 768 | Kolor | 1045,17 | 922,70 | 923,96 | 922,16 | 1,1327 | 1,1312 | 1,1334 | −0,54 † |
| 769 | Kolor | 1104,91 | 1009,87 | 1010,65 | 1009,03 | 1,0941 | 1,0933 | 1,0950 | −0,84 † |
| 821 | Biblioteka | 1147,05 | 1039,94 | 1040,52 | 1037,94 | 1,1030 | 1,1024 | 1,1051 | −2,00 † |
| 836 | Mapy | 1209,27 | 1099,51 | 1100,51 | 1099,39 | 1,0998 | 1,0988 | 1,0999 | −0,12 † |
| 875 | Biblioteka | 1253,20 | 1104,47 | 1103,89 | 1101,03 | 1,1347 | 1,1353 | 1,1382 | −3,44 † |
| 911 | Mapy | 1307,00 | 1180,09 | 1180,20 | 1180,24 | 1,1075 | 1,1074 | 1,1074 | 0,15 † |
| 945 | Biblioteka | 1326,66 | 1192,41 | 1191,47 | 1191,32 | 1,1126 | 1,1135 | 1,1136 | −1,09 † |
| 1012 | Biblioteka | 1421,75 | 1260,89 | 1262,02 | 1259,25 | 1,1276 | 1,1266 | 1,1290 | −1,64 † |
| 1024 | Kolor | 1421,77 | 1227,09 | 1230,55 | 1228,49 | 1,1586 | 1,1554 | 1,1573 | 1,40 † |
| 1535 | Kolor | 2248,66 | 1879,03 | 1882,02 | 1879,64 | 1,1967 | 1,1948 | 1,1963 | 0,61 † |
| 1536 | Kolor | 2242,73 | 1839,22 | 1840,74 | 1833,90 | 1,2194 | 1,2184 | 1,2229 | −5,32 † |
| 1537 | Kolor | 2352,93 | 1959,06 | 1961,21 | 1954,11 | 1,2010 | 1,1997 | 1,2041 | −4,95 † |
| 2048 | Kolor | 3239,26 | 2456,34 | 2460,40 | 2455,77 | 1,3187 | 1,3166 | 1,3190 | −0,56 † |

Na 24 wejściach z aktywnym podziałem Adaptive miał krótszą medianę
od Join na 16, w tym na 10 w obu kierunkach. Na pięciu był wolniejszy
w obu kierunkach. Mediana różnicy na aktywnych wejściach wyniosła
−0,45 ms. Przy 511 tokenach wykonanie MLP jest takie samo, a różnica
czasu wyniosła +0,93 ms. Największy spadek, o 5,32 ms, przypadł na 1536
tokenów. Na 14 pytaniach PL przyspieszenie względem Edge wyniosło
1,0993× dla Adaptive i 1,0996× dla Join.

Suma 25 median wyniosła 31 822,08 ms dla Edge, 27 983,46 ms dla Join
i 27 968,31 ms dla Adaptive. Spadek sumy względem Edge o 12,11% w Adaptive
silniej uwzględnia długie wejścia niż mediana zmian przedstawiona na początku.
Przy 2048 tokenach czas spadł z 3239,26 do 2455,77 ms.

Wszystkie trzy wersje Rust miały krótsze czasy od Edge na 25/25
wejściach w obu kierunkach, z rozłącznymi zakresami w każdej parze.
Dla samego Paired mediana przyspieszenia względem Edge wyniosła 1,1002×,
a suma median 27 998,43 ms. Paired skrócił czas względem Join na 9/25
wejściach. Mediana różnicy wyniosła +0,58 ms, wszystkie zakresy się
nakładały. Adaptive miał krótszy czas od Paired na 15/25 wejściach,
mediana różnicy wyniosła −0,50 ms. Zakresy były rozłączne tylko
przy 875, 1024 i 1537 tokenach, zawsze na korzyść Adaptive.
Porównanie z Paired obejmuje koszt przekazania wierszy do Core ML
oraz wpływ zmiany wymiarów pozostałej pracy na Metal.

W ośmiu procesach zebraliśmy 600 czasów i 200 odpowiedzi z rozgrzewki.
Wszystkie 150 rozgrzewek Rust zgadzało się z eksportami co do decyzji
i prawdopodobieństw. Edge zwrócił stabilne odpowiedzi we wszystkich
próbach i te same listy tokenów co w referencjach. Wszystkie silniki
zachowały prawdopodobieństwa po odwróceniu kolejności.

## Odpowiedzi i błąd względem FP32

Odpowiedzi wzorcowe liczymy w upstreamie na CPU w FP32 z oryginalnymi
wagami BF16 rozszerzonymi do FP32. Czasy Edge w poprzedniej tabeli
dotyczą inferencji F16. Dla każdej grupy łączymy wektory w jeden,
zachowując obie opcje odpowiedzi. Względne L2 to norma różnicy podzielona
przez normę wektora FP32. Niżej podajemy je w procentach dla
prawdopodobieństw po kalibracji.

| Zestaw | Edge % | Join % | Paired % | Adaptive % |
| --- | ---: | ---: | ---: | ---: |
| Biblioteka (8) | 0,0008495 | 0,0009636 | 0,0013967 | 0,0016940 |
| Mapy (6) | 0,0191164 | 0,1003238 | 0,2453723 | 0,1207756 |
| PL razem (14) | 0,0118861 | 0,0622856 | 0,1523311 | 0,0749893 |
| Kolor (11) | 0,0138326 | 0,0308674 | 0,0296981 | 0,0260344 |
| Razem (25) | 0,0127581 | 0,0512173 | 0,1167162 | 0,0591649 |

Względne L2 logitów i prawdopodobieństw przed kalibracją w procentach.

| Zestaw | Logity Join | Logity Paired | Logity Adaptive | P_avg Join | P_avg Paired | P_avg Adaptive |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Biblioteka (8) | 0,022048 | 0,027495 | 0,027732 | 0,000535 | 0,000821 | 0,000990 |
| Mapy (6) | 0,046823 | 0,151574 | 0,173906 | 0,112092 | 0,274166 | 0,135360 |
| PL razem (14) | 0,035736 | 0,105146 | 0,120133 | 0,069584 | 0,170192 | 0,084030 |
| Kolor (11) | 0,034858 | 0,030785 | 0,029510 | 0,025922 | 0,025118 | 0,021812 |
| Razem (25) | 0,035307 | 0,077958 | 0,088052 | 0,054982 | 0,128865 | 0,064719 |

**25/25 zgodnych decyzji z FP32 i 24/25 poprawnych odpowiedzi**
dla każdego wariantu. W pytaniach PL wszystkie wersje wraz z FP32
uzyskały 13/14. Dla biblioteki prawidłowe odpowiedzi to `baabbaba`,
dla map `abbaba`. Model odpowiedział `abaaba` na pytania o mapy.
Przy 697 tokenach wybrał szesnastu uczniów. Po odjęciu dwóch nauczycieli
od osiemnastu osób, odwołaniu trzech zgłoszeń i dodaniu jednego
ucznia zostaje czternastu. Błędnej odpowiedzi FP32 przypisał 56,230%,
Edge 56,207%, Join 56,077%, Paired 55,851%, a Adaptive 56,204%.

Paired, który najdokładniej liczył pierwszy MLP, miał największy błąd
prawdopodobieństw po kalibracji dla pełnego zestawu. Adaptive zmniejszył
ten błąd względem Paired, ale zwiększył go względem Join. Dla samych
kontroli koloru kolejność trzech wariantów Rust jest inna.
Edge uzyskał najniższe L2 po kalibracji w każdej grupie z tabeli.

Wpływ pojedynczej odpowiedzi jest duży. Na sześciu pytaniach o mapy
98,10% sumy kwadratów błędów Adaptive po kalibracji przypada na pytanie
o liczbę pozostałych informatorów (911 tokenów). Poprawnej odpowiedzi
„trzydzieści” FP32 przypisał 52,373%, Adaptive 52,184%.
W Join 92,89% błędu kwadratowego przypada na pytanie o uczniów (697).
Zachowujemy wszystkie pytania. W `summary.json` pole `sensitivity`
zawiera także zakres L2 po pominięciu kolejno każdego pytania.
To mała próba z dwoma wspólnymi tekstami.

Największa różnica logitu Adaptive w nowych pytaniach PL wyniosła
0,10463 przy 836 tokenach. Oba logity wzrosły w podobnym stopniu,
więc bezwzględna różnica prawdopodobieństwa po kalibracji wyniosła
tylko 0,0000100. Te miary opisują różne aspekty wyniku.

### Dodatkowe kontrole Adaptive

- **46/46** krótkich odczytów zgadza się z FP32 co do decyzji przed
  i po kalibracji, a z Join bitowo. Maksymalne różnice względem FP32
  to 0,017389 dla logitów, 0,003191 dla średnich prawdopodobieństw
  i 0,002949 po kalibracji. Podział był wyłączony przez długość.
  Referencje 44 przykładów bench pochodzą z 3.0.7, dwóch odczytów
  System One z 3.0.5.
- Na 19 długościach 511–8192 z pytaniem o kolor Adaptive zachował
  wszystkie decyzje FP32. Tylko przy 511 tokenach wyniki były bitowo
  identyczne z Join. Zmiany obejmują 4097, 6144 i 8192 ze względu
  na podział dokumentów na fragmenty. Na 18 aktywnych długościach
  L2 po kalibracji wzrosło z 0,03222% w Join do 0,03549% w Adaptive.
  Zestaw częściowo pokrywa się z 11 kontrolami czasu. Różne dobory
  długości dają tu różne kierunki zmiany L2.
- Na czterech nowych długościach wokół progów L2 po kalibracji wyniosło
  0,03678% dla Join i 0,03668% dla Adaptive. Dla tych samych wejść
  przed kalibracją było to 0,03127% i 0,03139%.
- **GAP** — czasy pełnego Adaptive względem Edge obejmują wyłącznie
  wskazane 25 przypadków od 511 do 2048 tokenów. Nie wyciągamy wniosków
  dla wszystkich długości, innych urządzeń ani modeli.

## Sonda w silniku

Użyliśmy rzeczywistych wejść MLP z pytania o kolor. Sonda Adaptive
mierzyła kolejno trzy warianty na tym samym wejściu, obracając
i odwracając ich kolejność. Po sześciu rozgrzewkach zachowaliśmy po 12
prób, razem 216 czasów. Przed każdą próbą i na końcu synchronizowaliśmy
GPU. Zapis tensorów był poza pomiarem. Pełne odpowiedzi z sondą
były identyczne z eksportem Adaptive bez sondy dla 6/6 długości.

Referencją dla **bloku** jest NumPy FP32 z tym samym wejściem FP16
i oryginalnymi wagami BF16 rozszerzonymi do FP32. Używamy GELU-tanh
i liczymy normy w FP64. To lokalny błąd obliczeń pierwszego MLP.

| N | B | Join ms | Paired ms | Adaptive ms | L2 Join % | L2 Paired % | L2 Adaptive % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 64 | 21,382 | 21,296 | 20,472 | 0,033302 | 0,024863 | 0,033071 |
| 513 | 64 | 23,977 | 23,994 | 22,602 | 0,033367 | 0,024893 | 0,033080 |
| 768 | 128 | 31,154 | 31,325 | 28,103 | 0,034822 | 0,024610 | 0,034233 |
| 1024 | 128 | 42,739 | 41,951 | 39,110 | 0,034958 | 0,024532 | 0,031515 |
| 1536 | 256 | 62,173 | 62,164 | 55,174 | 0,035436 | 0,024358 | 0,033270 |
| 2048 | 256 | 84,640 | 83,916 | 77,621 | 0,035745 | 0,024272 | 0,030996 |

Zakresy czasów Join i Adaptive są rozłączne dla wszystkich sześciu
długości. W każdym przypadku Adaptive skrócił czas i zmniejszył
L2 bloku, a najniższe L2 uzyskał Paired. Poza środkowym wycinkiem
wynik Adaptive był bitowo równy Paired w 6/6 przypadkach.
W samym wycinku Core ML miał L2 od 0,07985% do 0,08301%,
a Paired od 0,02529% do 0,02574%. Mniejszy błąd całego bloku
wynika z dokładniejszych obliczeń Metal na pozostałych wierszach.
Różnica czasu bloku sięga 7,02 ms. W pełnym modelu zmienia się też
harmonogram GPU i koszt synchronizacji, więc nie dodajemy tych różnic
do czasów inferencji.

## Jak wybraliśmy podział

W dwóch samodzielnych pomiarach pierwszego MLP użyliśmy zamrożonych
aktywacji z poprzedniego pomiaru Middle. Cztery rozgrzewki, następnie
12 prób w pierwszej serii i 10 w drugiej, z rotacją i odwracaniem
kolejności. Wszystkie 384 i 280 wywołań miały dodatnie czasy i stabilne
wyniki. Pilot korzystał z przygotowanych buforów, kolejki GCD
i `MTLMathModeSafe` także dla oddzielnych projekcji. W pierwszej serii
przy wszystkich długościach wynik oddzielnych projekcji różnił się
bitowo od wcześniejszej sondy Metal w Rust. Źródła różnicy nie ustaliliśmy.
Nie łączymy czasów ani błędów tych pilotów z pomiarem w silniku.

W komórkach podajemy medianę w ms i względne L2 w procentach.
Liczba po znaku + oznacza wiersze Core ML. Znak † oznacza
nakładanie zakresu czasów z pierwszą kolumną wyników.

| N | Oddzielne | 64 × 32 | 32 × 32 | 64 × 16 | Oddzielne + 64 | Oddzielne + 256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 20,33 / 0,03375 | 20,98 / 0,02486 | 21,15 / 0,02486 | 21,39 / 0,02486 | 18,91 / 0,03971 | 12,45 / 0,05533 |
| 768 | 30,41 / 0,03564 | 31,23 / 0,02461 † | 31,69 / 0,02461 † | 31,84 / 0,02461 † | 28,82 / 0,03899 † | 21,16 / 0,04865 |
| 1024 | 40,20 / 0,03600 | 41,72 / 0,02453 | 42,07 / 0,02453 | 42,29 / 0,02453 | 38,68 / 0,03833 | 31,21 / 0,04532 |
| 1536 | 60,72 / 0,03664 | 63,30 / 0,02436 † | 63,58 / 0,02436 † | 63,88 / 0,02436 † | 59,41 / 0,03807 † | 52,12 / 0,04255 |

Druga seria używała kafla 64 × 32 dla wszystkich wariantów Paired.

| N | Oddzielne | Paired | Paired + 64 | Paired + 128 | Paired + 256 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 512 | 19,93 / 0,03375 | 20,59 / 0,02486 | 18,93 / 0,03307 | 16,26 / 0,04013 | 12,35 / 0,05220 |
| 768 | 29,67 / 0,03564 | 30,64 / 0,02461 | 28,92 / 0,02961 | 26,39 / 0,03423 | 21,33 / 0,04252 |
| 1024 | 39,40 / 0,03600 | 40,71 / 0,02453 | 39,09 / 0,02809 † | 36,37 / 0,03151 | 31,50 / 0,03785 |
| 1536 | 58,78 / 0,03664 | 60,74 / 0,02436 | 59,24 / 0,02663 | 56,52 / 0,02890 | 51,70 / 0,03327 |

W pierwszej serii trzy kształty kafli dały identyczne bity.
Wybraliśmy 64 × 32 z najkrótszymi medianami spośród tych trzech.
W drugiej serii przekazanie 256 wierszy do Core ML było najszybsze
przy każdej długości, ale przy 512, 768 i 1024 zwiększało L2
względem oddzielnych projekcji. Na każdej z czterech długości
wybraliśmy najszybszy wariant, który obniżał również L2 bloku.
Ograniczyliśmy liczbę wierszy Core ML do jednej szóstej fragmentu
i maksymalnie 256 wierszy. To hipoteza sprawdzona w silniku na wybranych
długościach. Pomiar odpowiedzi pokazuje ograniczenie takiego kryterium.

## Warunki i ograniczenia

Procesy na M1 Pro działały kolejno pod nadzorem z niezależnym mechanizmem
zatrzymania. Minimalna rezerwa RAM liczona jako pamięć wolna i plikowa
wyniosła 12,985 GiB. Najmniej wolnego miejsca było 33 018 945 536 B.
Szczyt RSS podczas głównej serii wyniósł 17 085 202 432 B dla Edge
i 8 981 626 880 B dla Rust. Nie odnotowaliśmy wzrostu swapu, pogorszenia
termiki ani presji pamięci. Podsumowania pochodzą z nadzoru,
surowe próbki pozostają lokalne.

Obie binarki eksperymentalne przeszły kompilację release i Clippy
na M1 Pro. Pozostało istniejące ostrzeżenie o nieużywanym imporcie
w Candle. Oba warianty są przeznaczone tylko do pomiaru na sprawdzonym
checkpoincie. Wymagają macOS 15 lub nowszego, a Adaptive także
wcześniejszej weryfikacji zgodności zewnętrznych grafów z wagami.
Nie mierzyliśmy osobno pierwszego załadowania grafów, pracy wielu
klientów ani kosztu zastosowania Core ML w kolejnych warstwach.

## Dane i odtworzenie

- URI `hf://buckets/itsoltech/basal-rs/measurements/metal-ane-adaptive-2026-12-26/6c4938adb593506b4e69690d40f0ecd7a8fdf08de46c33661e35d7961c9ba213/measurement-data.tar.gz`
- SHA-256 `6c4938adb593506b4e69690d40f0ecd7a8fdf08de46c33661e35d7961c9ba213`
- Katalog `reports/metal-ane-adaptive-2026-12-26/` zawiera `binaries.json`
  z mapowaniem serii i sumami, `telemetry.json`, `summary.json`, skrypty,
  dwa zestawy zmian względem wskazanych rewizji i źródła w `experiments/`.
- W `measurements/` pliki `timeE3`, `timeA3`, `timeB3`, `timeP3` z rozszerzeniem
  `.json` zawierają odpowiednio Edge, Join, Adaptive i Paired. Przyrostek
  `Back` oznacza odwrotną kolejność. Rust sortuje czasy w obrębie wejścia.
  Pliki `ref-*` zawierają referencje FP32. Pozostałe eksporty zawierają
  logity, średnie prawdopodobieństwa i wartości po kalibracji.
- Pliki `m1adaptive.json` i `m1mix.json` mają kolejno długość, indeks
  wariantu, czasy w ns z rozgrzewkami, względne L2, flagę zgodności
  oraz dla hybryd błędy środka. W drugiej serii indeks 3 to 256 wierszy,
  a 4 to 128. W `bound3.json` po długości, B i fladze zgodności następują
  wyniki trzech wariantów sondy z czasami w ns bez rozgrzewek.
  Archiwum zawiera błędy bloków wyliczone z tensorów. Ponowne obliczenie
  tych błędów wymaga odtworzenia tensorów. Nie załączamy wag, aktywacji
  ani prywatnych logów.

Archiwum ma 108 013 B. Pobrania z autoryzacją i anonimowe potwierdziły
SHA-256 archiwum, 55/55 sum plików oraz identyczność ponownie wyliczonego
podsumowania w Pythonie 3.14.

### Sprawdzenie bez GPU

```sh
set -eu
cd "$(mktemp -d)"
key=metal-ane-adaptive-2026-12-26
sha=6c4938adb593506b4e69690d40f0ecd7a8fdf08de46c33661e35d7961c9ba213
hf buckets cp "hf://buckets/itsoltech/basal-rs/measurements/$key/$sha/measurement-data.tar.gz" data.tar.gz
echo "$sha  data.tar.gz" | shasum -a 256 -c -
tar -xzf data.tar.gz
shasum -a 256 -c SHA256SUMS
data=$PWD/reports/$key
python3 -I "$data/analyse.py" --measurement-artifacts "$data/measurements" > result.json
cmp result.json "$data/summary.json"
```

### Powtórzenie na Macu

Do uruchomienia potrzebne są oryginalne wagi, kalibracje i środowiska
opisane w [porównaniu z Edge](../metal-context-2026-12-21/README.md#odtworzenie-jednej-pary).
Zmienna `OMNI` wskazuje pełny katalog modelu, `GGUF` plik F16.
Skróty wag i binarek zawiera `binaries.json`. Uruchamiaj procesy kolejno
pod nadzorem zasobów. Skrypty nie uruchamiają nadzoru. Użyliśmy Pythona 3.12,
NumPy 2.3.5 i coremltools 9.0. Eksport pakietów można wykonać poza Makiem.

```sh
set -eu
: "${data:?}" "${OMNI:?}"
work=$(mktemp -d)
shard="$OMNI/model.safetensors"
echo "79e5e05f91e6ae539215df474b2e2ad7366b306d9379583abbc4bd47f22b8bff  $shard" | shasum -a 256 -c -
models="$work/models"
python3 "$data/export.py" "$shard" "$models"
screen="$data/experiments/screen"
python3 "$screen/graphs.py" --measurement-artifacts "$screen" \
  "$models/256/MLP.mlpackage/Data/com.apple.CoreML/weights/weight.bin" "$models" 128
xcrun swiftc -parse-as-library -swift-version 5 -O "$data/MLPPlan.swift" -o "$work/MLPPlan"
for n in 64 128 256
do
  nice -n 15 "$work/MLPPlan" compile-plan "$models/$n"
  file="$models/$n/MLP.mlmodelc/weights/weight.bin"
  echo "db62188c98c7f2a92a6712f732bd8354cbe706e192a19ca7be5d6da9c73fc013  $file" | shasum -a 256 -c -
done
```

Sprawdź plany i `two_way` w `basal.json`. W osobnym czystym katalogu
roboczym rewizji `395ede84fb638a089bea3b71284f9810d30a9d93` zbuduj Join
bez `BASAL_BUILD_ANE`. Następnie zastosuj `git apply "$data/v3.patch"`
i zbuduj Adaptive. Na tak zmieniony kod nałóż `git apply "$data/paired.patch"`
i zbuduj Paired. W obu kompilacjach po nałożeniu łatek ustaw
`BASAL_BUILD_ANE=1`. Polecenie dla każdej wersji to
`cargo build --locked --release -p basal-cli --bin basal -j2`.
Zachowaj oddzielne kopie `target/release/basal`. Tylko Adaptive wymaga
`export BASAL_ANE_DIR="$models"` podczas inferencji. Sonda musi być wyłączona
w procesach pomiaru całego modelu.

```sh
set -eu
: "${work:?}" "${data:?}" "${GGUF:?}" "${OMNI:?}"
unset BASAL_ANE_PROBE
python3 -I "$data/requests.py" --measurement-artifacts "$work/inputs"
mkdir "$work/export-input"
cp "$work/inputs/forward.jsonl" "$work/export-input/systemone.jsonl"
: > "$work/export-input/bench.jsonl"
```

Poniżej podajemy pojedyncze wywołania. `bin` to wybrana binarka,
`tag` to unikatowa nazwa przebiegu, a `order` to `forward` lub `back`.
Wywołaj pomiary w kolejności z opisu metody. Dla Edge włącz środowisko
niezmienionego upstreamu 3.0.7. Wiersze z `requests.py` odtwarzają treść
żądań i ich kolejność. Eksporty zbiorów PL i pytań o kolory można też
odtworzyć oddzielnie przez `polish.py`, `new_cases.py` i `cases.py omni`.

```sh
nice -n 15 "$bin" export --upstream --inputs "$work/export-input" --out "$work/export-$tag" \
  --model "$OMNI" --table-offload on --dtype f16 --orders 1 --batching single
nice -n 15 "$bin" bench-requests --requests "$work/inputs/$order.jsonl" --reps 3 \
  --model "$OMNI" --table-offload on --dtype f16 --orders 1 --batching single --out "$work/$tag.json"
nice -n 15 python3 "$data/upstream.py" edge "$OMNI" "$work/inputs/$order.jsonl" \
  "$work/edge-$order.jsonl" --gguf "$GGUF" --gpu-mb 10240 --batch-tokens 8192 --reps 3
```

Do obliczenia FP32 na CPU użyj `python3 "$data/fp32.py" "$OMNI" "$questions" "$out"`
z plikiem pytań w JSONL, nowym katalogiem wyjściowym, `PYTHONPATH`
wskazującym `tools/reference` oraz `BASAL_UPSTREAM` wskazującym checkout
3.0.7. Zestaw 46 odczytów opisuje [raport dla pełnych wag](../metal-mini-full-2026-12-21/README.md#dane-i-odtworzenie).

Aby zmierzyć MLP, wykonaj osobny eksport Adaptive dla
`cases.py omni 512 513 768 1024 1536 2048`. Ustaw `BASAL_ANE_PROBE`
na nowy pusty katalog i przechwyć stderr. Sonda zapisuje bufory
`input`, `metal`, `paired`, `hybrid` przy pierwszym wystąpieniu danej
długości. Użyj `python3 "$data/bound.py" --measurement-artifacts "$probe" "$shard" "$log"`.
Wyłącz zmienną po eksporcie.

Do odtworzenia samodzielnych pomiarów bloku przygotuj w osobnych
katalogach dla `screen` i `mix` podkatalogi 512, 768, 1024 i 1536
z plikami `input` z [sondy Middle](../metal-ane-mlp-2026-12-26/README.md#powtórzenie-eksperymentu-na-macu).
Ustaw `mlx` na `mlx_gemm.metal` z candle-metal-kernels 0.11.0,
`variant` na `screen` lub `mix`. Uruchom w katalogu danej próby.

```sh
set -eu
: "${data:?}" "${screen:?}" "${models:?}" "${mlx:?}" "${variant:?}"
echo "2e01383ace24c5327d2dfd8c543b4a82a05a4e43b9a9e6fba01529f94d7e9b62  $mlx" | shasum -a 256 -c -
src="$data/experiments/$variant"
(cat "$mlx" && printf '\n' && cat "$screen/paired.metal") > combined.metal
cat "$screen/split.metal" "$screen/gelu.metal" > point.metal
ln -s "$models/256/MLP.mlmodelc/weights/weight.bin" weight.bin
xcrun clang -O2 -Wall -Wextra -fobjc-arc -fobjc-arc-exceptions -fblocks \
  -mmacosx-version-min=15.0 -framework CoreML -framework Foundation \
  -framework Metal "$src/pilot.m" "$screen/ane.m" -o pilot
BASAL_ANE_DIR="$models" nice -n 15 ./pilot > timing.log
PYTHONPATH="$data" python3 "$src/reduce.py" --measurement-artifacts . "$shard" m1
```
