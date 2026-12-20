# Omni v3 na RTX 4060 i 6000 Ada. Dokumenty do 32 768 tokenów

20 grudnia 2026 r. Sprawdziliśmy, czy [profil v3](../../docs/EDGE.md#profil-dla-długich-dokumentów) ogranicza wzrost opóźnienia po przejściu z uwagi dwukierunkowej na przyczynową. Dodatkowo porównaliśmy dwa kernele projekcji Mini W8A16. Profil v3 wymaga jawnego wyboru. Nowy kernel projekcji działa też w poprzednich profilach.

**Długie wejścia.** Dla sześciu długości od 4097 do 32 768 tokenów v3 uzyskał krótszy czas od odpowiedniego trybu Basala 3.0.7 Remka Kinasa w 23/23 porównaniach z kompletem odpowiedzi. Mini upstream na RTX 4060 przy 32 768 tokenów zwrócił trzykrotnie HTTP 503 z powodu braku pamięci CUDA. V3 poprawnie obsłużył wszystkie trzy żądania. Tego punktu nie liczymy jako wygranej czasowej. Porównujemy mediany trzech raportów dla każdej kombinacji modelu, długości i karty. Poniżej czasy HTTP w ms. Ostatnia kolumna to skrócenie czasu względem upstreamu dla najdłuższej próby.

| GPU | Model | 4097 v2 | 4097 v3 | 4097 upstream | 32 768 v3 | 32 768 upstream | Krócej przy 32 768 |
|---|---|---:|---:|---:|---:|---:|---:|
| RTX 4060 | Nano BF16 | 1457,2 | 384,3 | 951,2 | 5433,0 | 15891,4 | 65,8% |
| RTX 4060 | Mini W8A16 | 2572,4 | 1054,1 | 2107,9 | 12235,3 | 3 × 503 | — |
| RTX 6000 Ada | Nano BF16 | 604,9 | 207,1 | 350,1 | 2440,1 | 16991,6 | 85,6% |
| RTX 6000 Ada | Mini W8A16 | 897,5 | 368,6 | 721,3 | 4760,1 | 29508,7 | 83,9% |

**Granica 4096 tokenów.** Przy przejściu z 4096 na 4097 tokenów mediana v3 na RTX 4060 zmieniła się z 392 do 384 ms dla Nano (-1,9%) i z 1012 do 1054 ms dla Mini (+4,2%). Na RTX 6000 Ada skok pozostał. Dla Nano czas wzrósł ze 133 do 207 ms (+55,6%), a dla Mini z 302 do 369 ms (+22,0%). Przy 4097 tokenach na obu kartach v3 był szybszy od v2 i upstreamu. Każda długość ma własne trzy raporty. Zestawienie ilustruje przejście między trybami i nie izoluje kosztu jednego tokenu na identycznym tekście.

**Krótkie wejścia.** W [poprzednim pomiarze](../omni-long-v2-2026-12-20/README.md) Mini tracił do upstreamu przy 257 tokenach na Adzie i 512 na RTX 4060. W tej serii przy 257 tokenach na Adzie uzyskaliśmy 30,3 ms wobec 34,2 ms w upstreamie. Przy 512 na RTX 4060 uzyskaliśmy 125,3 ms wobec 137,2 ms. Kontrolne powtórzenie v3 dało odpowiednio 30,9 i 123,9 ms. Przy 256 tokenach na RTX 4060 oba modele wciąż były wolniejsze od upstreamu.

**Odpowiedzi.** Na każdej karcie oba modele poprawnie sklasyfikowały wszystkie 33 raporty. W dziesięciu dodatkowych dokumentach Nano trafił 9 razy, a Mini 10. Dla 28 dokumentów powyżej 4096 tokenów i czterech kombinacji modelu i karty uzyskaliśmy 110/112 trafień według etykiet. Z FP32 zgadzało się 112/112 wyborów i 111/112 kwalifikacji do automatyzacji. Z odpowiadającym trybem upstreamu zgadzało się 108/109 wyborów i 108/109 kwalifikacji. Te liczby obejmują powtórzenia tych samych wejść na obu GPU.

## Czas pojedynczego żądania

Czas od wysłania żądania do odebrania całej odpowiedzi HTTP na już otwartym połączeniu, w milisekundach. Każda mediana obejmuje trzy dokumenty tej samej długości. W kolumnie ze zmianą porównujemy mediany v3 i upstreamu. Ujemna wartość oznacza krótszy czas w v3. Kreska oznacza brak pomiaru. Rozrzut pokazujemy jako minimum i maksimum dla v3. Małe różnice trzeba traktować ostrożnie.

### RTX 4060 · Nano BF16

| Tokeny | v2 | v3 | v3 min–max | Upstream | Zmiana vs upstream |
|---:|---:|---:|---:|---:|---:|
| 256 | 41,1 | 37,9 | 34,0–51,3 | 34,0 | 11,6% |
| 257 | 39,8 | 39,5 | 38,0–66,2 | 51,3 | -23,0% |
| 512 | 50,4 | 50,6 | 50,2–53,0 | 51,0 | -0,8% |
| 513 | 56,3 | 56,2 | 55,4–63,4 | 109,9 | -48,9% |
| 4096 | 392,3 | 391,7 | 390,4–397,3 | 920,6 | -57,5% |
| 4097 | 1457,2 | 384,3 | 381,1–385,7 | 951,2 | -59,6% |
| 6144 | 2255,5 | 583,0 | 580,3–583,2 | 1996,2 | -70,8% |
| 8192 | 3132,7 | 818,2 | 813,6–825,4 | 3653,7 | -77,6% |
| 8193 | — | 833,4 | 826,0–835,5 | 3705,3 | -77,5% |
| 16384 | — | 2005,9 | 2004,0–2009,8 | 4461,9 | -55,0% |
| 32768 | — | 5433,0 | 5415,7–5453,1 | 15891,4 | -65,8% |

### RTX 4060 · Mini W8A16

| Tokeny | v2 | v3 | v3 min–max | Upstream | Zmiana vs upstream |
|---:|---:|---:|---:|---:|---:|
| 256 | 86,6 | 86,8 | 81,0–98,0 | 77,3 | 12,3% |
| 257 | 100,1 | 85,2 | 83,9–129,0 | 137,7 | -38,1% |
| 512 | 143,0 | 125,3 | 123,1–128,6 | 137,2 | -8,7% |
| 513 | 151,5 | 137,0 | 131,1–140,8 | 294,3 | -53,5% |
| 4096 | 1179,9 | 1011,7 | 1010,5–1013,9 | 2052,7 | -50,7% |
| 4097 | 2572,4 | 1054,1 | 1047,6–1082,8 | 2107,9 | -50,0% |
| 6144 | 3931,1 | 1601,1 | 1597,2–1633,4 | 4124,3 | -61,2% |
| 8192 | 5392,1 | 2205,0 | 2200,6–2209,1 | 7256,6 | -69,6% |
| 8193 | — | 2225,4 | 2225,3–2232,1 | 7672,5 | -71,0% |
| 16384 | — | 4946,6 | 4927,3–4948,3 | 10127,5 | -51,2% |
| 32768 | — | 12235,3 | 12202,7–12241,1 | 3 × 503 | — |

### RTX 6000 Ada · Nano BF16

| Tokeny | v2 | v3 | v3 min–max | Upstream | Zmiana vs upstream |
|---:|---:|---:|---:|---:|---:|
| 256 | 16,8 | 15,9 | 15,7–16,0 | 19,0 | -15,9% |
| 257 | 18,7 | 18,2 | 17,6–38,3 | 19,6 | -7,2% |
| 512 | 23,0 | 22,8 | 22,6–22,8 | 23,8 | -4,3% |
| 513 | 23,6 | 23,6 | 23,4–27,3 | 25,6 | -7,9% |
| 4096 | 142,5 | 133,1 | 131,9–139,0 | 236,6 | -43,7% |
| 4097 | 604,9 | 207,1 | 205,6–216,5 | 350,1 | -40,8% |
| 6144 | 884,5 | 317,2 | 308,2–318,2 | 494,5 | -35,9% |
| 8192 | 1258,1 | 431,8 | 428,5–442,7 | 794,2 | -45,6% |
| 8193 | — | 439,7 | 435,4–446,0 | 812,9 | -45,9% |
| 16384 | — | 994,9 | 992,2–995,9 | 3277,4 | -69,6% |
| 32768 | — | 2440,1 | 2229,5–2498,1 | 16991,6 | -85,6% |

### RTX 6000 Ada · Mini W8A16

| Tokeny | v2 | v3 | v3 min–max | Upstream | Zmiana vs upstream |
|---:|---:|---:|---:|---:|---:|
| 256 | 32,9 | 30,8 | 30,4–30,8 | 32,8 | -6,2% |
| 257 | 36,6 | 30,3 | 28,3–50,0 | 34,2 | -11,4% |
| 512 | 47,5 | 37,6 | 37,1–37,7 | 44,3 | -15,1% |
| 513 | 51,4 | 40,8 | 40,1–42,2 | 52,0 | -21,6% |
| 4096 | 401,1 | 302,1 | 295,5–307,6 | 505,9 | -40,3% |
| 4097 | 897,5 | 368,6 | 368,3–389,0 | 721,3 | -48,9% |
| 6144 | 1300,3 | 551,6 | 545,9–553,0 | 991,0 | -44,3% |
| 8192 | 1793,2 | 772,6 | 766,4–785,6 | 1590,5 | -51,4% |
| 8193 | — | 780,8 | 775,7–792,8 | 1634,5 | -52,2% |
| 16384 | — | 1768,9 | 1754,7–1784,8 | 6071,1 | -70,9% |
| 32768 | — | 4760,1 | 4746,1–4778,1 | 29508,7 | -83,9% |

## Zgodność z FP32

W tabeli podajemy kolejno liczbę odpowiedzi poprawnych według etykiety, kwalifikujących się do automatyzacji i błędnych wśród automatycznych. Symulujemy próg `confidence ≥ 0,90`. Przy porównaniu z FP32 pierwsza liczba oznacza różnice wyboru klasy, druga zmianę kwalifikacji przy tym progu. Δp to średnia i maksymalna bezwzględna różnica prawdopodobieństwa klasy `calendar` w punktach procentowych.

| GPU | Model | Próba | v3 i etykiety | v3 vs FP32 | Δp vs FP32 [p.p.] | Upstream vs FP32 |
|---|---|---|---:|---:|---:|---:|
| RTX 4060 | Nano BF16 | 192 ogólne | 178 / 148 / 6 | 0 / 2 | 0,1828 / 2,3564 | — |
| RTX 4060 | Nano BF16 | 64 celowe | 46 / 23 / 1 | 3 / 3 | 0,4163 / 2,3306 | — |
| RTX 4060 | Nano BF16 | 33 raporty | 33 / 33 / 0 | 0 / 0 | 0,0352 / 0,3781 | 0 / 0 |
| RTX 4060 | Nano BF16 | w tym 18 od 4097 | 18 / 18 / 0 | 0 / 0 | 0,0527 / 0,3781 | 0 / 0 |
| RTX 4060 | Nano BF16 | 10 długich celowych | 9 / 6 / 0 | 0 / 0 | 0,4807 / 1,7650 | 0 / 1 |
| RTX 4060 | Mini W8A16 | 192 ogólne | 171 / 161 / 7 | 0 / 0 | 0,1616 / 2,4254 | — |
| RTX 4060 | Mini W8A16 | 64 celowe | 49 / 29 / 1 | 1 / 2 | 0,4756 / 1,9602 | — |
| RTX 4060 | Mini W8A16 | 33 raporty | 33 / 33 / 0 | 0 / 0 | 0,0199 / 0,1111 | 0 / 0 na 30 |
| RTX 4060 | Mini W8A16 | w tym 18 od 4097 | 18 / 18 / 0 | 0 / 0 | 0,0338 / 0,1111 | 0 / 0 na 15 |
| RTX 4060 | Mini W8A16 | 10 długich celowych | 10 / 8 / 0 | 0 / 0 | 0,0998 / 0,2997 | 0 / 0 |
| RTX 6000 Ada | Nano BF16 | 192 ogólne | 178 / 148 / 6 | 0 / 0 | 0,1547 / 2,0456 | — |
| RTX 6000 Ada | Nano BF16 | 64 celowe | 48 / 22 / 1 | 1 / 4 | 0,4195 / 2,9964 | — |
| RTX 6000 Ada | Nano BF16 | 33 raporty | 33 / 33 / 0 | 0 / 0 | 0,0500 / 0,6894 | 0 / 0 |
| RTX 6000 Ada | Nano BF16 | w tym 18 od 4097 | 18 / 18 / 0 | 0 / 0 | 0,0764 / 0,6894 | 0 / 0 |
| RTX 6000 Ada | Nano BF16 | 10 długich celowych | 9 / 7 / 0 | 0 / 1 | 0,4414 / 1,6498 | 1 / 1 |
| RTX 6000 Ada | Mini W8A16 | 192 ogólne | 171 / 162 / 7 | 0 / 1 | 0,1744 / 3,1904 | — |
| RTX 6000 Ada | Mini W8A16 | 64 celowe | 48 / 31 / 1 | 2 / 4 | 0,5376 / 2,8646 | — |
| RTX 6000 Ada | Mini W8A16 | 33 raporty | 33 / 33 / 0 | 0 / 0 | 0,0175 / 0,0956 | 0 / 0 |
| RTX 6000 Ada | Mini W8A16 | w tym 18 od 4097 | 18 / 18 / 0 | 0 / 0 | 0,0299 / 0,0956 | 0 / 0 |
| RTX 6000 Ada | Mini W8A16 | 10 długich celowych | 10 / 8 / 0 | 0 / 0 | 0,1278 / 0,4990 | 0 / 0 |

### Kontrola wersji, grupowania i powtórzeń

Porównanie z v2 obejmuje 271 pojedynczych wejść do 4096 tokenów. Liczymy odpowiedzi, w których różni się zapis bitowy prawdopodobieństwa klasy kalendarza lub pewności po odczycie JSON jako binary64. Ta kontrola nie obejmuje wewnętrznych tensorów. Powtórzenie v3 obejmuje 9 wejść w osobnym procesie. Dla 12 równoległych żądań porównujemy wybór i kwalifikację do automatyzacji z pojedynczym odczytem tego samego wejścia. Ostatnie kolumny obejmują 28 pojedynczych wejść powyżej 4096 tokenów.

| GPU | Model | Różnice liczb v3 vs v2 / 271 | Powtórzenie v3 / 9 | Grupy v3 vs osobno | Długie v3 vs upstream | Długie v3 vs FP32 |
|---|---|---:|---:|---:|---:|---:|
| RTX 4060 | Nano BF16 | 0 | 0 | 0 / 0 | 0 / 1 | 0 / 0 |
| RTX 4060 | Mini W8A16 | 0 | 0 | 0 / 0 | 0 / 0 na 25 | 0 / 0 |
| RTX 6000 Ada | Nano BF16 | 0 | 0 | 0 / 0 | 1 / 0 | 0 / 1 |
| RTX 6000 Ada | Mini W8A16 | 0 | 0 | 0 / 0 | 0 / 0 | 0 / 0 |

## Kontrola czasu trybu eager na RTX 6000 Ada

Oddzielnie pokazujemy czas referencji FP32. Przy długich tekstach także sposób dzielenia wejścia może decydować o czasie. Warianty upstreamu nie mają identycznej strategii wykonania. Wynik względem `fast-nocompile` lub `int8` nie opisuje wszystkich trybów serwera.

| Tokeny | Nano v3 | Nano eager FP32 | Mini v3 | Mini eager FP32 |
|---:|---:|---:|---:|---:|
| 4096 | 133,1 | 429,3 | 302,1 | 1200,1 |
| 4097 | 207,1 | 403,9 | 368,6 | 1084,4 |
| 6144 | 317,2 | 578,1 | 551,6 | 1633,0 |
| 8192 | 431,8 | 785,4 | 772,6 | 2228,0 |
| 8193 | 439,7 | 794,7 | 780,8 | 2279,9 |
| 16384 | 994,9 | 1710,4 | 1768,9 | 4769,5 |
| 32768 | 2440,1 | 4037,5 | 4760,1 | 10683,7 |

## Wpływ projekcji Mini W8A16 na RTX 4060

W dwóch pierwszych kolumnach wyników ten sam profil v2 korzysta ze starszych i nowszych projekcji. W dwóch kolejnych pokazujemy eksperyment pośredni oraz końcowy v3. Poniżej 4097 tokenów v3 w końcowej wersji wykonuje te same obliczenia co v2. Wszystkie czasy to mediany HTTP w ms z trzech raportów, poza oznaczonym jednym pomiarem. Różnice przy 256 tokenach pokazują zmienność czasu przy niezmienionym kernelu.

| Tokeny | v2 poprzedni | v2 z nową projekcją | v3 pośredni | v3 końcowy |
|---|---:|---:|---:|---:|
| 256 | 86,6 | 81,7 | 87,0 | 86,8 |
| 257 | 100,1 | 85,4 | 89,9 | 85,2 |
| 512 | 143,0 | 123,8 | 142,6 | 125,3 |
| 513 | 151,5 | 134,5 | 152,8 | 137,0 |
| 4096 | 1179,9 | 1006,6 | 1173,9 | 1011,7 |
| 4097 | 2572,4 | 2289,9 | 1211,6 | 1054,1 |
| 6144 | 3931,1 | 3500,9 | — | 1601,1 |
| 8192 | 5392,1 | 4827,2 | 2516,0 (n=1) | 2205,0 |

## Powtarzalność czasu i pamięć GPU

Poniżej mediana v3 z głównej serii i mediana z drugiego procesu na tych samych trzech raportach w odwrotnej kolejności. Czas w ms. Szczyt zajętości pamięci dotyczy całej karty w głównej serii v3 na wszystkich długościach. Próbkowanie nie wychwytuje każdej chwilowej alokacji.

| GPU | Model | 257 tokenów | 512 tokenów | Szczyt v3 [MiB] |
|---|---|---:|---:|---:|
| RTX 4060 | Nano BF16 | 39,5 / 39,1 | 50,6 / 55,9 | 4710 |
| RTX 4060 | Mini W8A16 | 85,2 / 84,7 | 125,3 / 123,9 | 6118 |
| RTX 6000 Ada | Nano BF16 | 18,2 / 20,3 | 22,8 / 27,3 | 5384 |
| RTX 6000 Ada | Mini W8A16 | 30,3 / 30,9 | 37,6 / 41,0 | 6792 |

## Skąd bierze się różnica

- **Dokument przyczynowy.** W obu profilach model czyta wejście fragmentami do 2048 tokenów. W v3 po ostatniej warstwie tworzącej klucze i wartości pomijamy końcowe warstwy dla pośrednich fragmentów. Dla ostatniego fragmentu liczymy te warstwy tylko na pozycji odczytu. Pozycja RoPE pozostaje bezwzględna. W warstwach z oknem zachowujemy ostatnie 511 kluczy i wartości na następną porcję. Kafel 256 zapytań obejmuje do 768 kluczy, z maską dla każdego wiersza. W warstwach globalnych każdy wiersz widzi całą wcześniejszą historię. Pojedynczy kafel wyników FP32 zajmuje do 128 MiB. Iloczyn QK korzysta z BF16 z akumulacją i zapisem FP32. Softmax i PV pozostają w FP32. Zmienia się kolejność sumowania względem v2.
- **Mini W8A16.** Powyżej 256 wierszy projekcji i przy wyrównaniu wejścia do 16 bajtów cztery warpy współdzielą odczyt aktywacji w kaflu 64 × 64. W osobnym pomiarze 14 kształtów na RTX 4060 wszystkie słowa wyjściowe były bitowo zgodne ze starszym kernelem. Dla wejścia 2048 × 2560 i projekcji na 10 240 kolumn mediana spadła z 4,95 do 3,93 ms. W odwrotnym kierunku spadła z 4,86 do 4,17 ms. Nie mierzyliśmy osobno niewyrównanych wejść, dla których pozostaje poprzedni kernel.
- **Kontrola na modelu.** Na RTX 4060 dla Mini w v2 wszystkie 27 pojedynczych wejść miało identyczne bity obu kontrolowanych liczb przed zmianą projekcji i po niej. Na 19 wspólnych wejściach o tym samym wyrównaniu pośredni i końcowy v3 również dały te same bity. Pozostałe trzy dokumenty o długości 257 tokenów miały inne dopełnienie. W v2 sama zmiana projekcji skróciła czas przy 8192 tokenach z 5392 do 4827 ms. Pełny v3 uzyskał 2205 ms.
- **Zmienność upstreamu.** Dla Nano na RTX 4060 trzy kolejne raporty po 16 384 tokeny trwały 17,41, 4,46 i 4,45 s w serwerze upstream. Zachowujemy wszystkie pomiary. [Kod Basala 3.0.7](https://github.com/rkinas/basal/blob/f871378959c4dbe8c72fdc4af035fcb4ed73fafc/basal/engine.py#L4516-L4536) może przejść na dzielenie wejścia po wyczerpaniu pamięci. Ślady HTTP nie pozwalają rozstrzygnąć, co spowodowało tę zmianę. Dla dużego dokumentu wynik zależy również od kolejności ruchu i dostępnej pamięci.
- **Brak pamięci na RTX 4060.** Z 1767 żądań pomiarowych w tej serii 1764 zakończyły się statusem HTTP 200. Trzy błędy HTTP 503 wystąpiły w trybie `int8` upstreamu przy 32 768 tokenów (indeksy 286–288). Za każdym razem serwer próbował przydzielić 288 MiB przy 209,44 MiB wolnej pamięci GPU. Kolejne 10 krótszych żądań ten sam proces obsłużył poprawnie. Błędy dotyczą tej konfiguracji i dostępnej pamięci w trakcie próby. Wykluczyliśmy je z porównań czasu i zgodności odpowiedzi.

## Decyzje blisko progu

- **Próba celowa.** W dokumencie 293 o długości 6143 tokenów poprawną klasą była `other`. Nano v3 wybrał `calendar` na obu kartach, z pewnością 52,45% i 52,33%. Nano FP32 miał 50,68% dla tej samej błędnej klasy. Na Adzie tryb `fast-nocompile` wskazał poprawnie `other` przy 50,27%. Żadna z tych odpowiedzi nie osiągnęła progu automatyzacji.
- **Próg.** Dla indeksu 294 o długości 6145 tokenów Nano v3 prawidłowo wybrał `other` na obu kartach. Na RTX 4060 uzyskał 89,92%, a na RTX 6000 Ada 90,38%. Ta sama odpowiedź przekracza próg tylko na jednej karcie. FP32 osiągnął 89,74%. Mini v3 zgadzał się z Mini FP32 dla wszystkich 28 długich wejść zarówno co do wyboru, jak i progu na obu GPU.
- **Powtórzenia.** W każdej kombinacji modelu i karty odtworzyliśmy obie liczby dla wszystkich dziewięciu pojedynczych wejść. W grupach równoległych nie zaobserwowaliśmy zmian wyboru ani progu względem pojedynczego odczytu. Próba grupowania obejmuje tylko 12 odpowiedzi na wariant, w tym powtórzenie jednego indeksu. Czasy przy krótkich wejściach są mniej stabilne. Przykładowo Nano na Adzie przy 512 tokenach w drugim pomiarze wypadł wolniej od pojedynczej serii upstreamu.


## Modele i sprzęt

Użyliśmy [tego samego środowiska i modeli co w porównaniu przepustowości](../omni-tiles-2026-12-20/README.md#co-i-jak-mierzymy). Obie karty to SM89 na Linuksie x86_64. RTX 4060 ma 8 GB VRAM, sterownik 615.78.08 i PyTorch 2.11.0+cu128. RTX 6000 Ada ma 48 GB VRAM, sterownik 580.159.03 i PyTorch 2.11.0+cu130.

[Basal 3.0.7 Remka Kinasa](https://github.com/rkinas/basal/tree/f871378959c4dbe8c72fdc4af035fcb4ed73fafc) dostarcza tryby serwera odniesienia, mechanizm przeniesienia tabel na host, wariant W8A16 i referencję FP32. Modele pochodzą z rewizji [Nano](https://huggingface.co/Remek/basal-omni-2.0-nano/tree/bac6fe4106361459088a42e6038106f6993b9802) i [Mini](https://huggingface.co/Remek/basal-omni-2.0-mini/tree/b536a8ad60f8dde12560378b4f36042197387012). Badamy natywny backend CUDA basal-rs. Wariant GGUF Edge ma osobne [wcześniejsze pomiary](../omni-long-2026-12-20/README.md).

Użyliśmy identycznych binarek Rust na obu kartach. Kompilacja release z CUDA 12.9.1 dla SM89. Ścieżka v2 w bieżącym kodzie jest dostępna do bezpośredniego porównania.

| Wariant | Commit | SHA-256 po `strip` |
|---|---|---|
| Poprzedni v2 | [ec337c21](https://github.com/itsoltech/basal-rs/tree/ec337c21cf2eeb0cecd916bae7d6f0f4ca1e307f) | `d16c16bfb7f1d2aa4d1441e06cfbbb879fffda9f2fab3da317bc89f58ae6432b` |
| Próba Mini na RTX 4060 | [6df336de](https://github.com/itsoltech/basal-rs/tree/6df336de2dc9baf8a8a14d94908aa5d7a4844078) | `0aca37959d7d79dc61cae337a23f501812b6293ad1b0fb7fff499c99b8c0a3a3` |
| Końcowy v3 oraz kontrolny v2 | [49c4201b](https://github.com/itsoltech/basal-rs/tree/49c4201bfaec87ec94bc3e82987023d7de4719f5) | `85923c97b2495fc6943dbf798d6de30dab940941780fac7e95f3f6c4e8c35599` |

Wariant pośredni miał starsze projekcje W8A16 i wyrównywał Mini powyżej 256 tokenów w krótkich partiach do 32 wierszy, choć opis backendu wskazywał 64. Zostawiliśmy go tylko do analizy wpływu zmian. W końcowym v3 wyrównanie w tych partiach wynosi 64, tak jak w v2. Oba warianty eksperymentu miały tę samą nazwę profilu v3. Rozróżnia je commit i suma binarki. Nie przenoś reguł z pośredniego eksperymentu.

Serwery korzystały z jednego porządku opcji, tabel na hoście, odmowy po przekroczeniu kontekstu i wyłączonego cache odpowiedzi. Nie włączaliśmy `recheck`. Punkty odniesienia to `fast-nocompile` dla Nano BF16 i `int8` dla Mini W8A16 oraz osobny deterministyczny `eager` FP32 z wyłączonym TF32 dla każdego modelu na RTX 6000 Ada. Każdy wariant korzystał z własnej kalibracji. Temperatura wyboru spośród dwóch opcji wynosiła 1,090508 dla Nano i 1,122462 dla Mini.

Każdy proces obsłużył trzy żądania rozgrzewki. Dokumenty wysyłaliśmy kolejno, od krótszych do dłuższych, a po nich dziesięć trudniejszych przykładów. Przebieg v3 poprzedziliśmy 256 krótkimi żądaniami w tym samym procesie. Kontrolne powtórzenie używało nowego procesu. W grupach równoległych klient otwiera osobne połączenia i wysyła żądania na wspólny sygnał. Pole `batch` to nagłówek z rozmiarem partii serwera Rust. Zero oznacza brak nagłówka. Próbkowanie całej karty co 100 ms obejmuje ruch po uruchomieniu, bez ładowania wag. Pomiary służą ocenie czasu pojedynczej odpowiedzi. Nie szacujemy p99 ani maksymalnej przepustowości. W trakcie części lokalnych przebiegów Rust działały również kompilator i kontrole kodu na CPU.

## Dane i ograniczenia

Pierwsze 256 żądań z [poprzedniej serii](../omni-long-v2-2026-12-20/README.md#dane-i-ograniczenia) obejmuje 192 polecenia z próby ogólnej i 64 celowo dobrane, bliskie progom decyzji. Używamy wcześniejszych pojedynczych odpowiedzi v2 i FP32 dla tych samych wejść. Nowe referencje obejmują wszystkie 43 dokumenty. To znane dane używane w pracach nad silnikiem.

Każda z 11 długości ma trzy raporty syntetyczne. Polecenie przełożenia spotkania albo wysłania e-maila znajduje się na początku, w środku lub pod koniec, pośród wpisów z kontroli. Pytanie i opcje wchodzą do liczby tokenów. W kolejnych dziesięciu dokumentach umieściliśmy pierwsze dziesięć poleceń z próby celowej za powtarzającymi się wpisami z kontroli. Wszystkie dziesięć ma etykietę `other`, więc w tej grupie nie mierzymy wykrywalności klasy `calendar`. Badamy odczyt jednego polecenia przy różnym położeniu i na granicach fragmentów. To nie wystarcza do przewidywania trafności na umowach, fakturach, danych wielojęzycznych ani dokumentach ze sprzecznymi instrukcjami.

Źródło krótkich poleceń to [MASSIVE 1.1](https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz) © Amazon.com Inc. or its affiliates, [FitzGerald i in.](https://arxiv.org/abs/2204.08582), oparte na [SLURP, Bastianelli i in.](https://aclanthology.org/2020.emnlp-main.588/). Dobór próby i mapowanie na dwie klasy pochodzą z basal-rs. Dane i ich adaptacja na licencji [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Zobacz [NOTICE](../../examples/optimize-massive-pl/NOTICE.md).

## Archiwum i odtwarzanie

- URI `hf://buckets/itsoltech/basal-rs/measurements/omni-documents-2026-12-20/15b1c41903d94e8b91373e18a43d94b603f37cd69d548703176840cd3ac4af7d/measurement-data.tar.gz`
- SHA-256 `15b1c41903d94e8b91373e18a43d94b603f37cd69d548703176840cd3ac4af7d`

W katalogu `reports/omni-documents-2026-12-20` są generator `build.py`, lista `indices.json`, mapowanie indeksów na etykiety `mapping.json`, klient HTTP `extended.py`, audyt `audit.py` i wyniki `summary.json`. Katalogi `4060` i `ada` zawierają warianty z przedrostkami `nano-` i `mini-`. Pliki `trace.jsonl` zawierają indeksy od zera, etykiety odpowiedzi, prawdopodobieństwa, pewność i pomiary. Treści żądań pozostają poza archiwum. W `identity.json` zapisaliśmy wybrane pola odpowiedzi serwera. W `samples.gpu` są kolejno zajętość pamięci w MiB, wykorzystanie GPU w procentach, zegary SM i pamięci w MHz, temperatura w °C i limit mocy w W.

| Końcówka | Zakres |
|---|---|
| `old` | Poprzedni v2, 27 wejść pojedynczych i 12 równoległych |
| `base` | Końcowa binarka z v2, ten sam ruch dla Mini na RTX 4060 |
| `trial` | Wariant pośredni Mini na RTX 4060, 22 wejścia pojedyncze i 12 równoległych |
| `full` | Końcowy v3, 299 wejść pojedynczych i 12 równoległych |
| `repeat` | Końcowy v3, po trzy dokumenty o długościach 512 i 257 w odwrotnej kolejności, następnie po jednym dla 4097, 8192 i 16 384 |
| `up` | Odpowiedni tryb upstreamu dla 43 dokumentów |
| `fp` | Referencja FP32 dla tych 43 dokumentów na Adzie |
| `prior`, `ref` | Pierwsze 256 pojedynczych odpowiedzi v2 i FP32 z [wcześniejszej serii](../omni-long-v2-2026-12-20/README.md#archiwum-i-odtwarzanie), bez próbek GPU |

Plik `4060/mini-up/failures.json` zawiera statusy HTTP i wielkości pamięci z logów CUDA dla trzech nieudanych żądań. Zachowaliśmy je także w `trace.jsonl` bez pól odpowiedzi modelu.

Pobrania z logowaniem i anonimowe potwierdziły SHA-256 archiwum i 81/81 sum plików. Powtórzenie audytu dało identyczny wynik. Odtworzyliśmy także plik wejściowy z generatora.

### Sprawdzenie danych i przygotowanie wejść

W katalogu głównym repozytorium z Pythonem 3.11+, `tokenizers==0.23.3` i narzędziem `hf` ustaw `NANO` i `MINI` na katalogi modeli z podanych rewizji.

```sh
set -eu
name=omni-documents-2026-12-20
sha=15b1c41903d94e8b91373e18a43d94b603f37cd69d548703176840cd3ac4af7d
mkdir -p .cache/measurement-artifacts
work=$(mktemp -d "$PWD/.cache/measurement-artifacts/$name-XXXXXX")
hf buckets cp "hf://buckets/itsoltech/basal-rs/measurements/$name/$sha/measurement-data.tar.gz" "$work/data.tar.gz"
echo "$sha  $work/data.tar.gz" | sha256sum -c -
tar -xzf "$work/data.tar.gz" -C "$work"
(cd "$work" && sha256sum -c SHA256SUMS)
d="$work/reports/$name"
python3 "$d/audit.py" "$d" > "$work/summary.json"
cmp "$work/summary.json" "$d/summary.json"
(cd examples/optimize-massive-pl && sha256sum -c SHA256SUMS)
python3 "$d/build.py" "$NANO/tokenizer.json" "$work/extended.jsonl"
echo "63414863652f5e58fa0d05f32f9529b2a70d09889bcf76300dc3b15456345a98  $work/extended.jsonl" | sha256sum -c -
```

### Ruch HTTP

Dla każdej rewizji Rust w odpowiednim checkoutcie z CUDA 12.9.1 i SM89 użyj `cargo build --locked --release --features basal-cli/cuda -p basal-cli`. Ustaw `BASAL_GIT_SHA` na pełny SHA commita przy kompilacji. Uruchom odpowiednią binarkę z katalogu `target/release` jako `basal`. Dla `old` i `base` zastąp `--omni-document` przez `--omni-long-token`. W poleceniu FP32 zmień model i nazwę na Mini przy drugim pomiarze. Użyj [ustawień środowiska i wątków](../omni-307-rtx4060-2026-12-20/README.md#powtórzenie-ruchu). W pierwszej powłoce wybierz jedno z poniższych poleceń, z osobnym procesem dla każdego przebiegu.

```sh
basal serve --model "$NANO" --orders 1 --dtype bf16 --table-offload on \
  --omni-document --strict-calibration --addr 127.0.0.1:19647
basal serve --model "$MINI" --orders 1 --mode int8 --table-offload on \
  --omni-document --strict-calibration --addr 127.0.0.1:19647
python3 -m basal.server --model "$NANO" --name "${NANO##*/}" --orders 1 --device cuda \
  --mode fast-nocompile --dtype bfloat16 --table-offload on \
  --context-overflow refuse --host 127.0.0.1 --port 19647
python3 -m basal.server --model "$MINI" --name "${MINI##*/}" --orders 1 --mode int8 \
  --table-offload on --context-overflow refuse --host 127.0.0.1 --port 19647
python3 -m basal.server --model "$NANO" --name "${NANO##*/}" --orders 1 --device cuda --mode eager \
  --dtype float32 --eager-forward basal --table-offload on --deterministic \
  --context-overflow refuse --host 127.0.0.1 --port 19647
```

W drugiej powłoce z ustawionymi `d` i `work` uruchom klienta, zmieniając `run` na nazwę wariantu. W pomiarach `base` korzystaliśmy z tej samej kolejności żądań co w `old`. Skrypt zawiera obie nazwy. Wcześniejsze `prior` i `ref` odtwarza się według poprzedniego raportu.

```sh
run=nano-full
client=extended.py
export PORT=19647 LOOPBACK=127.0.0.1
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

### Porównanie projekcji W8A16

Plik `projection.cu` pozwala porównać obie funkcje CUDA bez serwera. W `projection.csv` kolumny oznaczają M, N, K, liczbę różnych 32-bitowych słów, czas poprzedniego i nowego kernela w ms. Użyliśmy zdarzeń CUDA. Po rozgrzewce każda mediana obejmuje pięć pomiarów po pięć wywołań, podzielonych przez pięć. Syntetyczne aktywacje i wagi BF16 powstają z ustalonym ziarnem. Wyniki czasowe dotyczą tylko tej próby na RTX 4060. Przygotuj checkout końcowej rewizji i ustaw `CUDA_HOME` na katalog toolkitu.

```sh
nvcc -c -arch=sm_89 -O3 -std=c++17 -Icrates/basal-gpu/src "$d/projection.cu" -o "$work/projection.o"
g++ "$work/projection.o" -L"$CUDA_HOME/lib" -Wl,-rpath,"$CUDA_HOME/lib" -lcudart -o "$work/projection"
"$work/projection" > "$work/projection.csv"
```
