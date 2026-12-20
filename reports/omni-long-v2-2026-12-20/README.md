# Omni v2 na RTX 4060 i 6000 Ada. Czas odpowiedzi i stabilność decyzji

20 grudnia 2026 r. Porównaliśmy dwie zmiany w obliczeniach Nano BF16 i Mini W8A16 oraz osobną opcję ponawiania decyzji blisko progu. Wszystkie są [włączane jawnie](../../docs/EDGE.md#profil-dla-tekstów-do-4096-tokenów). Domyślne ustawienia pozostają bez zmian.

**Czas.** W zakresie 257–4096 tokenów v2 miał krótszy czas od odpowiedniego trybu Basala 3.0.7 Remka Kinasa w 22 z 24 porównań długości, modeli i kart. Przy 4096 tokenach na RTX 4060 czas spadł względem upstreamu o 57,3% dla Nano i 42,5% dla Mini. Na RTX 6000 Ada było to odpowiednio 47,1% i 21,6%. Na każdej karcie obie zmiany pomagały przy 4096 tokenach. Na przykład na RTX 4060 Nano przeszedł z 1570 do 659 ms po zmianie odczytu, a po zmianie obliczeń uwagi do około 394 ms.

**Gdzie upstream wygrywa.** W zmienionym zakresie Mini potrzebował o 4,9% więcej czasu przy 512 tokenach na RTX 4060 i o 4,2% więcej przy 257 na RTX 6000 Ada. Powyżej 4096 tokenów oba modele wracają do wcześniejszej ścieżki. Przy 4097 tokenach każdy z czterech wyników jest gorszy od wcześniejszego pomiaru upstreamu. Mierzymy opóźnienie pojedynczego żądania. Dane nie rozstrzygają o maksymalnej przepustowości ani o innych architekturach GPU.

**Odpowiedzi.** Na obu kartach oba modele v2 prawidłowo rozpoznały polecenie w 36/36 syntetycznych raportów do 8192 tokenów. W próbie 20 trudniejszych dokumentów Mini miał 19, a Nano 17 poprawnych wyborów. Zmiana profilu potrafi zmienić klasę lub kwalifikację do automatyzacji. Przed przełączeniem produkcji trzeba sprawdzić progi na własnych danych.

**Powtórzenia.** W próbie Mini opcja `recheck` usunęła obserwowane zmiany kwalifikacji przy progu 90% względem pojedynczego wykonania. Nie zmniejszyła liczby błędnych automatycznych decyzji, a p95 wzrosło na obu GPU. To opcja dla zastosowań, w których liczy się stabilność względem grupowania. Nie zastępuje walidacji jakości.

## Czas pojedynczego żądania

Czasy klienta HTTP w ms. Każda komórka z czasem podaje medianę dla trzech raportów tej samej długości. Dwa pomiary v2 wykonaliśmy po osobnych uruchomieniach. W ostatniej kolumnie porównujemy średnią obu median z medianą upstreamu. Wartość ujemna oznacza krótszy czas w Rust. To małe próby, szczególnie przy różnicach rzędu pojedynczych milisekund.

### RTX 4060 · Nano BF16

| Tokeny | Poprzedni Rust v1 | Tylko zmiana odczytu | v2 rosnąco | v2 malejąco | Upstream | Zmiana vs upstream |
|---:|---:|---:|---:|---:|---:|---:|
| 192 | 40,2 | 34,9 | 32,7 | 29,7 | 37,0 | -15,5% |
| 255 | 36,6 | 33,2 | 37,1 | 33,6 | 33,5 | 5,7% |
| 256 | 35,6 | 33,3 | 35,0 | 33,5 | 33,3 | 2,9% |
| 257 | 71,4 | 40,5 | 40,1 | 38,3 | 51,5 | -23,9% |
| 512 | 106,1 | 54,7 | 52,6 | 50,9 | 52,5 | -1,3% |
| 1024 | 235,7 | 108,0 | 91,9 | 92,4 | 111,5 | -17,4% |
| 2048 | 575,0 | 246,4 | 181,3 | 179,1 | 288,3 | -37,5% |
| 4095 | 1575,8 | 664,6 | 404,7 | 402,6 | 924,2 | -56,3% |
| 4096 | 1569,6 | 658,8 | 394,3 | 392,8 | 921,9 | -57,3% |

### RTX 4060 · Mini W8A16

| Tokeny | Poprzedni Rust v1 | Tylko zmiana odczytu | v2 rosnąco | v2 malejąco | Upstream | Zmiana vs upstream |
|---:|---:|---:|---:|---:|---:|---:|
| 192 | 77,6 | 72,1 | 71,5 | 65,2 | 76,9 | -11,1% |
| 255 | 83,2 | 81,6 | 82,4 | 80,1 | 76,9 | 5,7% |
| 256 | 83,9 | 81,7 | 81,1 | 79,6 | 75,8 | 5,9% |
| 257 | 149,5 | 100,9 | 98,3 | 96,3 | 136,9 | -28,9% |
| 512 | 234,0 | 150,7 | 142,6 | 144,3 | 136,7 | 4,9% |
| 1024 | 498,5 | 303,6 | 281,9 | 278,1 | 294,8 | -5,0% |
| 2048 | 1121,9 | 670,3 | 563,9 | 561,0 | 742,1 | -24,2% |
| 4095 | 2737,8 | 1608,3 | 1208,6 | 1210,2 | 2055,2 | -41,2% |
| 4096 | 2729,5 | 1602,4 | 1179,5 | 1180,8 | 2053,2 | -42,5% |

### RTX 6000 Ada · Nano BF16

| Tokeny | Poprzedni Rust v1 | Tylko zmiana odczytu | v2 rosnąco | v2 malejąco | Upstream | Zmiana vs upstream |
|---:|---:|---:|---:|---:|---:|---:|
| 192 | 14,4 | 16,2 | 14,1 | 13,8 | 17,9 | -22,3% |
| 255 | 16,2 | 17,8 | 16,1 | 16,1 | 18,8 | -14,5% |
| 256 | 15,4 | 17,7 | 15,5 | 16,0 | 19,0 | -17,1% |
| 257 | 23,4 | 20,1 | 17,9 | 17,5 | 19,0 | -6,8% |
| 512 | 31,2 | 25,7 | 21,6 | 22,6 | 23,5 | -6,2% |
| 1024 | 66,7 | 39,9 | 36,0 | 35,6 | 37,9 | -5,6% |
| 2048 | 157,5 | 79,2 | 64,9 | 64,6 | 88,2 | -26,6% |
| 4095 | 460,7 | 215,1 | 128,8 | 130,2 | 245,6 | -47,3% |
| 4096 | 455,8 | 215,4 | 127,9 | 132,0 | 245,6 | -47,1% |

### RTX 6000 Ada · Mini W8A16

| Tokeny | Poprzedni Rust v1 | Tylko zmiana odczytu | v2 rosnąco | v2 malejąco | Upstream | Zmiana vs upstream |
|---:|---:|---:|---:|---:|---:|---:|
| 192 | 27,9 | 29,1 | 27,4 | 27,3 | 30,1 | -9,0% |
| 255 | 30,8 | 32,1 | 30,4 | 30,9 | 32,5 | -5,5% |
| 256 | 30,3 | 31,2 | 30,2 | 30,9 | 31,6 | -3,4% |
| 257 | 46,1 | 35,0 | 34,3 | 34,6 | 33,1 | 4,2% |
| 512 | 68,6 | 48,0 | 46,7 | 47,5 | 48,1 | -2,2% |
| 1024 | 144,4 | 94,2 | 86,4 | 87,2 | 89,1 | -2,6% |
| 2048 | 328,4 | 210,9 | 171,5 | 178,0 | 188,3 | -7,2% |
| 4095 | 858,2 | 522,0 | 384,6 | 391,6 | 493,3 | -21,3% |
| 4096 | 848,5 | 520,1 | 377,3 | 396,0 | 493,4 | -21,6% |

## Zgodność odpowiedzi

W porównaniach par podajemy liczbę zmienionych wyborów i liczbę zmian kwalifikacji do automatyzacji. Próg 90% zastosowaliśmy do pola `confidence` po pomiarze. Δp to średnia i maksymalna bezwzględna różnica prawdopodobieństwa klasy `calendar` w punktach procentowych. W kolumnie z etykietami podajemy liczbę poprawnych odpowiedzi, wszystkich automatycznych i błędnych wśród automatycznych. FP32 jest punktem odniesienia dla numeryki. O poprawności rozstrzyga etykieta.

| GPU | Model | Próba | v2 i etykiety | v2 vs FP32 | Δp v2 vs FP32 [p.p.] |
|---|---|---|---:|---:|---:|
| RTX 4060 | Nano BF16 | 192 ogólne | 178 / 148 / 6 | 0 / 2 | 0,1828 / 2,3564 |
| RTX 4060 | Nano BF16 | 64 celowe | 46 / 23 / 1 | 3 / 3 | 0,4163 / 2,3306 |
| RTX 4060 | Nano BF16 | 36 raportów | 36 / 36 / 0 | 0 / 0 | 0,0429 / 1,0444 |
| RTX 4060 | Nano BF16 | 20 dodatkowych | 17 / 10 / 0 | 1 / 0 | 0,6391 / 5,3387 |
| RTX 4060 | Mini W8A16 | 192 ogólne | 171 / 161 / 7 | 0 / 0 | 0,1616 / 2,4254 |
| RTX 4060 | Mini W8A16 | 64 celowe | 49 / 29 / 1 | 1 / 2 | 0,4756 / 1,9602 |
| RTX 4060 | Mini W8A16 | 36 raportów | 36 / 36 / 0 | 0 / 0 | 0,0088 / 0,0802 |
| RTX 4060 | Mini W8A16 | 20 dodatkowych | 19 / 16 / 0 | 0 / 0 | 0,2310 / 1,6124 |
| RTX 6000 Ada | Nano BF16 | 192 ogólne | 178 / 148 / 6 | 0 / 0 | 0,1547 / 2,0456 |
| RTX 6000 Ada | Nano BF16 | 64 celowe | 48 / 22 / 1 | 1 / 4 | 0,4195 / 2,9964 |
| RTX 6000 Ada | Nano BF16 | 36 raportów | 36 / 36 / 0 | 0 / 0 | 0,0335 / 0,5019 |
| RTX 6000 Ada | Nano BF16 | 20 dodatkowych | 17 / 10 / 0 | 1 / 0 | 0,4370 / 2,5436 |
| RTX 6000 Ada | Mini W8A16 | 192 ogólne | 171 / 162 / 7 | 0 / 1 | 0,1744 / 3,1904 |
| RTX 6000 Ada | Mini W8A16 | 64 celowe | 48 / 31 / 1 | 2 / 4 | 0,5376 / 2,8646 |
| RTX 6000 Ada | Mini W8A16 | 36 raportów | 36 / 36 / 0 | 0 / 0 | 0,0106 / 0,1071 |
| RTX 6000 Ada | Mini W8A16 | 20 dodatkowych | 19 / 15 / 0 | 0 / 1 | 0,2729 / 1,4175 |

### Kontrola wersji i długości

Wspólne 32 pojedyncze wejścia dla poprzedniej i obecnej wersji v1 obejmują cztery krótkie polecenia, 27 raportów do 4096 tokenów i pierwszy raport o 4097 tokenach. W kolumnach liczbowych podajemy liczbę odpowiedzi z różnicą w co najmniej jednej z dwóch liczb po odczycie JSON jako binary64. Kontrolujemy prawdopodobieństwo klasy kalendarza i pewność. Wewnętrzne tensory i pozostałe pola odpowiedzi są poza tym porównaniem.

| GPU | Model | v1 vs poprzednia v1, liczby / 32 | v2 vs v1, wybór / próg na 52 | v2 vs upstream, wybór / próg na 27 | v2 powtórzenie, liczby / 27 |
|---|---|---:|---:|---:|---:|
| RTX 4060 | Nano BF16 | 0 | 1 / 0 | 0 / 0 | 0 |
| RTX 4060 | Mini W8A16 | 0 | 0 / 1 | 0 / 0 | 0 |
| RTX 6000 Ada | Nano BF16 | 0 | 2 / 0 | 0 / 0 | 0 |
| RTX 6000 Ada | Mini W8A16 | 0 | 0 / 1 | 0 / 0 | 0 |

## Powtórzenie przy progu

Na każdym GPU jedna instancja Mini v2 pracowała bez ponowień, a druga z `recheck` przy progu 0,90 i marginesie 0,005. Każda obsłużyła te same 64 celowo dobrane polecenia osobno i potem trzykrotnie w grupach po cztery równoległe żądania. Dla każdej z 192 odpowiedzi odniesieniem jest jej pojedynczy wynik z tego samego procesu. Porównujemy końcowe odpowiedzi. Serwer po powtórzeniu zwraca tylko drugi wynik.

| GPU | Ponowienia | Powtórzone / 192 | Zmiany wyboru / progu | Błędne automatyczne | Mediana / p95 [ms] |
|---|---|---:|---:|---:|---:|
| RTX 4060 | wyłączone | 0 | 0 / 3 | 3 | 144,2 / 148,2 |
| RTX 4060 | włączone | 14 | 0 / 0 | 3 | 144,5 / 200,1 |
| RTX 6000 Ada | wyłączone | 0 | 5 / 5 | 3 | 49,3 / 50,7 |
| RTX 6000 Ada | włączone | 14 | 5 / 0 | 3 | 47,8 / 73,0 |

## Nierówne długości i granica okna

Poniżej wyniki dla 20 dodatkowych przykładów z poleceniami z próby celowej. W kolumnach dla v1 i v2 podajemy liczbę poprawnych odpowiedzi, automatycznych i błędnych automatycznych. W kolumnach porównawczych liczymy różnice wyboru i kwalifikacji do automatyzacji. Ostatnie kolumny dotyczą wszystkich 36 żądań w grupach równoległych względem pojedynczego wykonania w tym samym profilu. Dla dwóch krótkich poleceń spoza pojedynczej próby v1 używamy wcześniejszej referencji v1.

| GPU | Model | v1 | v2 | v1 vs FP32 | v2 vs FP32 | Grupy v1 | Grupy v2 |
|---|---|---:|---:|---:|---:|---:|---:|
| RTX 4060 | Nano BF16 | 16 / 10 / 0 | 17 / 10 / 0 | 0 / 0 | 1 / 0 | 1 / 1 | 0 / 1 |
| RTX 4060 | Mini W8A16 | 19 / 15 / 0 | 19 / 16 / 0 | 0 / 1 | 0 / 0 | 0 / 3 | 0 / 1 |
| RTX 6000 Ada | Nano BF16 | 17 / 10 / 0 | 17 / 10 / 0 | 1 / 0 | 1 / 0 | 1 / 0 | 0 / 0 |
| RTX 6000 Ada | Mini W8A16 | 19 / 16 / 0 | 19 / 15 / 0 | 0 / 0 | 0 / 1 | 0 / 1 | 0 / 1 |

## Powyżej 4096 tokenów

Mediana trzech czasów HTTP w ms dla pełnego v2 i dla upstreamu z **wcześniejszej** serii. Tym razem ponowiliśmy pomiar upstreamu tylko do 4096 tokenów. Dłuższe wejścia przechodzą na obliczenia przyczynowe. Wartości historyczne pokazują skalę różnicy, a warunki obciążenia mogły się różnić.

| GPU | Model | 4097, Rust / upstream | 6144, Rust / upstream | 8192, Rust / upstream |
|---|---|---:|---:|---:|
| RTX 4060 | Nano BF16 | 1459,2 / 949,6 | 2256,0 / 1997,7 | 3142,7 / 3650,4 |
| RTX 4060 | Mini W8A16 | 2599,3 / 2110,7 | 3938,5 / 4130,2 | 5394,9 / 7087,3 |
| RTX 6000 Ada | Nano BF16 | 577,3 / 365,6 | 865,3 / 521,8 | 1239,6 / 833,9 |
| RTX 6000 Ada | Mini W8A16 | 896,7 / 724,0 | 1343,4 / 997,6 | 1792,6 / 1605,4 |

## Jak interpretować różnice

- **Zakres zmiany.** Na każdej karcie i dla każdego modelu 274/274 pojedyncze wejścia do 256 lub powyżej 4096 tokenów miały bitowo takie same dwie liczby w odpowiedzi v2 jak we wcześniejszej serii v1. Dla pozostałych 18 raportów z tej serii wartości zmieniły się we wszystkich przypadkach. Maksymalna różnica prawdopodobieństwa klasy kalendarza względem v1 wyniosła 0,1111 p.p. dla Nano i 0,0125 p.p. dla Mini. W tej grupie nie zmienił się wybór ani kwalifikacja przy 90%. Wariant pośredni na 27 raportach też zgadzał się z FP32 w wyborze i kwalifikacji. Obie świeże referencje FP32 odtworzyły obie liczby dla wszystkich 27 wspólnych raportów.
- **Próba celowa.** Na RTX 6000 Ada pozostały dwa znane przypadki Mini z innym wyborem niż serwer upstream, indeksy 192 i 229. Na 192 poleceniach ogólnych wybór obu modeli zgadzał się z wcześniejszym upstreamem na obu kartach. Różnice względem FP32 w tabeli dotyczą innej referencji.
- **Nano.** Dla indeksu 308 (1025 tokenów) v2 prawidłowo wybrał `other` na obu kartach. FP32 i v1 błędnie wskazały `calendar`. Na RTX 4060 prawdopodobieństwo tej klasy spadło z 51,57% w v1 do 45,76% w v2, przy 51,10% w FP32. Przy indeksie 297 (449 tokenów) na RTX 6000 Ada nastąpiła regresja. Wybór zmienił się z poprawnego `other` na błędny `calendar`, zgodny z FP32. Łączna trafność na tej karcie nie pokazuje wymiany błędów.
- **Mini.** Przy indeksie 293 (257 tokenów) oba profile poprawnie wybrały `other`. Na RTX 4060 pewność wzrosła z 89,67% do 90,26%, a na RTX 6000 Ada spadła z 90,29% do 89,74%. Przy grupowaniu ośmiu dodatkowych przykładów z nierównymi długościami v2 zachował wybór w każdym przypadku. Mini na Adzie raz zmienił kwalifikację przy progu, właśnie dla indeksu 293.
- **Koszt powtórzeń.** W każdym z czterech przebiegów równoległych Mini nagłówki wskazały 188 odpowiedzi z partii po cztery, trzy z partii po trzy i jedną pojedynczą. Na każdej karcie ponowiono 14/192 żądań. Wszystkie 14 odtworzyło obie liczby z pojedynczego wykonania. Mediana dodatkowego czasu obliczeń wyniosła 51,5 ms na RTX 4060 i 24,0 ms na RTX 6000 Ada. Na Adzie zostało pięć zmian wyboru przy indeksach 192 i 229. Względem FP32 liczba różnic przy progu spadła na RTX 4060 z 9 do 6, lecz na Adzie wzrosła z 7 do 12. Powtórzenie przywraca wynik pojedynczego obliczenia także wtedy, gdy jest on mniej zgodny z FP32. Trzy błędne automatyczne odpowiedzi w każdym przebiegu obejmują powtórzenia tych samych wejść.
- **Kompletność.** Wszystkie 3442 zapisane odpowiedzi z nowych przebiegów miały status HTTP 200. W tej liczbie nie ma rozgrzewki ani śladów z pierwszej serii. Ślady `old` dla ośmiu dodatkowych żądań równoległych na Adzie porównujemy z pojedynczym wykonaniem obecnego v1, bo poprzednia binarka nie dostała ich pojedynczo.

## Modele i sprzęt

Użyliśmy [tego samego środowiska i modeli co w porównaniu przepustowości](../omni-tiles-2026-12-20/README.md#co-i-jak-mierzymy). Obie karty to SM89 na Linuksie x86_64. RTX 4060 ma 8 GB VRAM, sterownik 615.78.08 i PyTorch 2.11.0+cu128. RTX 6000 Ada ma 48 GB VRAM, sterownik 580.159.03 i PyTorch 2.11.0+cu130.

[Basal 3.0.7 Remka Kinasa](https://github.com/rkinas/basal/tree/f871378959c4dbe8c72fdc4af035fcb4ed73fafc) dostarcza tryby serwera odniesienia, mechanizm przeniesienia tabel na host, wariant W8A16 i referencję FP32. Modele pochodzą z rewizji [Nano](https://huggingface.co/Remek/basal-omni-2.0-nano/tree/bac6fe4106361459088a42e6038106f6993b9802) i [Mini](https://huggingface.co/Remek/basal-omni-2.0-mini/tree/b536a8ad60f8dde12560378b4f36042197387012). Badamy natywny backend CUDA basal-rs. Wariant GGUF Edge ma osobne [wcześniejsze pomiary](../omni-long-2026-12-20/README.md).

Użyliśmy tych samych trzech binarek Rust na obu kartach. Kompilacja release dla SM89 z CUDA 12.9.1, polecenie `cargo build --locked --release --features basal-cli/cuda -p basal-cli`.

| Wariant | Commit | SHA-256 binarki |
|---|---|---|
| Poprzedni v1 | [1351808d](https://github.com/itsoltech/basal-rs/tree/1351808d9f832deded8b941ee46937a6a0b9509e) | `1fdf1aa04366b89855536c3595806f638713e6bf6d5f8d2ceed011f77be8cc68` |
| Tylko zmiana odczytu | [50804cc9](https://github.com/itsoltech/basal-rs/tree/50804cc9b5b6fa2c5e92bafcdb820e939fd0bec4) | `e28f718ce46d0d89ae01a60f1c8b9d3772be6721057fbbae57397b36ac92a81d` |
| Obecny v1 i pełny v2 | [ec337c21](https://github.com/itsoltech/basal-rs/tree/ec337c21cf2eeb0cecd916bae7d6f0f4ca1e307f) | `d16c16bfb7f1d2aa4d1441e06cfbbb879fffda9f2fab3da317bc89f58ae6432b` |

Wariant pośredni izoluje ograniczenie obliczeń do ostatniego tokenu po ostatnim producencie K/V. Pełny v2 dodatkowo dzieli uwagę na kafle, ogranicza zakres kluczy w oknie i współdzieli K/V między głowami zapytań. QK korzysta z BF16 z akumulacją i zapisem FP32. Softmax i PV pozostają w FP32. Kolejność sumowania może się zmienić. Eksperymentalna wersja pośrednia i końcowa mają ten sam identyfikator v2. Odróżnia je commit i suma binarki. Do wdrożenia służy wyłącznie pełny v2. Nie przenoś reguł z eksperymentu.

W każdym wariancie włączyliśmy tabele na hoście, jeden porządek opcji i odmowę po przekroczeniu kontekstu. Cache odpowiedzi był wyłączony. Serwer upstream pracował w trybie `fast-nocompile` dla Nano BF16 i `int8` dla Mini W8A16. Jako referencji numerycznej użyliśmy serwera upstream w trybie deterministycznym `eager` FP32 bez TF32 na RTX 6000 Ada. Każdy wariant korzystał z własnej kalibracji. Temperatura wyboru spośród dwóch opcji wynosiła 1,090508 dla Nano i 1,122462 dla Mini.

Każdy proces obsłużył trzy żądania rozgrzewki, następnie ruch zapisany w śladzie. Klient mierzył czas od wysłania żądania do odebrania całej odpowiedzi na już otwartym połączeniu. Grupy równoległe startowały po zakończeniu poprzedniej grupy, z osobnych połączeń po wspólnym sygnale. Nagłówek Rust podaje liczbę żądań w partii serwera. Zero w śladzie upstreamu oznacza brak nagłówka. Wspólny start nie gwarantuje wspólnej partii ani jednego wywołania GPU. Dla p95 bierzemy element na pozycji ⌈0,95 × n⌉ od jedynki po sortowaniu. Próbki GPU co 100 ms obejmują całą kartę podczas ruchu, z pominięciem ładowania. Przerwaną podczas ładowania próbę Mini upstream na RTX 4060 wykluczyliśmy. Pomiar powtórzyliśmy od początku w nowym procesie.

## Dane i ograniczenia

Pierwsze 192 polecenia wybraliśmy w poprzednim pomiarze przez sortowanie 1263 indeksów [MASSIVE PL](../../examples/optimize-massive-pl/README.md) według SHA-256 tekstu `omni-long-pl-{indeks}`. Zestaw źródłowy był już wykorzystywany we wcześniejszych pracach. W kolejnej, rozłącznej próbie uwzględniliśmy indeksy 377, 313, 405, 446, 143 i 546, o ile nie weszły do pierwszej próby. Dopełniliśmy ją do 64 pozycji, wybierając na podstawie [poprzednich wyników C4a](../omni-tiles-2026-12-20/README.md) polecenia bliskie 90% albo 50% pewności. Archiwum zawiera dokładne listy. Próba celowa służy wykrywaniu rozbieżności, więc jej częstości nie przenosimy na ruch produkcyjny.

Raporty syntetyczne mają sekcje z zapisami kontroli i jedno jawne polecenie na początku, w środku lub pod koniec. Polecenia dotyczą przełożenia spotkania albo wysłania e-maila. Zmieniają się też wpisy tła i wypełnienie, aby osiągnąć dokładną długość po dodaniu pytania i opcji. Etykieta wynika z polecenia. Każda długość ma trzy przykłady, lecz cały zestaw opiera się na dwóch poleceniach. Ten pomiar sprawdza odczyt wyraźnej informacji na tle długiego tekstu. Nie pozwala przewidzieć trafności na umowach, fakturach ani tekstach z wieloma sprzecznymi instrukcjami.

Źródło krótkich poleceń to [MASSIVE 1.1](https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz) © Amazon.com Inc. or its affiliates, [FitzGerald i in.](https://arxiv.org/abs/2204.08582), oparte na [SLURP, Bastianelli i in.](https://aclanthology.org/2020.emnlp-main.588/). Dobór próby i mapowanie na dwie klasy pochodzą z basal-rs. Dane i ich adaptacja na licencji [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Zobacz [NOTICE](../../examples/optimize-massive-pl/NOTICE.md).

Do poprzedniego pliku dodaliśmy 20 przypadków. Pierwsze 20 poleceń z próby celowej umieściliśmy za powtarzającymi się wpisami z kontroli. Długości od 257 do 4093 obejmują 512, trzy przykłady po 513 i jeden o długości 514 tokenów. Etykieta pochodzi z pierwotnego polecenia. To próba wrażliwości na długość i kontekst. Używa znanych danych i nie jest niezależnym sprawdzianem jakości.


## Archiwum i odtwarzanie

- URI `hf://buckets/itsoltech/basal-rs/measurements/omni-long-v2-2026-12-20/4073d58734b60d224f4acb6043130194350f812770fd342881c040ef847dc2c9/measurement-data.tar.gz`
- SHA-256 `4073d58734b60d224f4acb6043130194350f812770fd342881c040ef847dc2c9`

W katalogu `reports/omni-long-v2-2026-12-20` są listy indeksów, mapowanie kolejności na etykiety, generatory, klienci HTTP, audyt oraz `summary.json`. Katalogi `4060` i `ada` zawierają po jednym podkatalogu na wariant. Przedrostki `nano` i `mini` wskazują model. Końcówki mają następujące znaczenie.

| Nazwa | Proces i zakres |
|---|---|
| `old`, `v1` | Poprzedni i obecny Rust z v1, 32 wspólne wejścia i grupy równoległe. Obecny v1 ma też 20 dodatkowych pojedynczych wejść. |
| `collapse` | Pośredni wariant v2, 27 raportów do 4096 tokenów |
| `full` | Pełny v2, 312 pojedynczych wejść i 36 żądań w grupach |
| `repeat` | Pełny v2, 27 raportów w odwrotnej kolejności |
| `up` | Odpowiadający tryb upstreamu, 27 raportów |
| `fp` | Upstream FP32 na Adzie, 27 raportów i 20 dodatkowych wejść |
| `bare`, `recheck` | Mini v2 bez ponowień i z ponowieniami |
| `ref`, `priorrs`, `priorup` | Wcześniejsza referencja FP32 oraz pojedyncze odpowiedzi v1 i upstreamu z [pierwszej serii](../omni-long-2026-12-20/README.md#archiwum-i-odtwarzanie) |

Każdy wariant ma `identity.json` i `trace.jsonl`. Świeże przebiegi zawierają także `samples.gpu`. Kolejne kolumny próbek to zajętość pamięci w MiB, wykorzystanie GPU w procentach, zegary SM i pamięci w MHz, temperatura w °C oraz limit mocy w W. W porównaniu z FP32 pierwszeństwo ma nowy pomiar, a pozostałe indeksy pochodzą z wcześniejszej referencji.

W śladach i audycie `index` oznacza pozycję w `mapping.json` od zera. Dla krótkich poleceń pole `i` wskazuje indeks w `holdout.jsonl`. W przypadku powtórzeń te same indeksy mogą wystąpić wielokrotnie. Archiwum nie zawiera treści żądań. Oba pobrania, z logowaniem i anonimowe, miały prawidłowy SHA-256, 118/118 sum plików i identyczny wynik ponownego audytu.

### Sprawdzenie danych

W katalogu głównym repozytorium z Pythonem 3.11+ i narzędziem `hf` wykonaj poniższe polecenia.

```sh
set -eu
name=omni-long-v2-2026-12-20
sha=4073d58734b60d224f4acb6043130194350f812770fd342881c040ef847dc2c9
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
python3 "$d/extend.py" "$NANO/tokenizer.json" "$work/requests.jsonl" "$work/extended.jsonl"
echo "04aa32c4c84ecc9055a6a2870d2c6bb8bada59ad80dfd48df6a0a5de94f9356b  $work/extended.jsonl" | sha256sum -c -
```

Użyj [ustawień środowiska i wątków](../omni-307-rtx4060-2026-12-20/README.md#powtórzenie-ruchu). Ustaw `MINI` na katalog Mini. W pierwszej powłoce wybierz jedno z poniższych poleceń, z osobnym procesem dla każdego przebiegu. Dla `old` i `v1` zastąp `--omni-long-token` przez `--omni-last-token`. W poleceniu FP32 zmień model na Mini przy drugim pomiarze.

```sh
basal serve --model "$NANO" --orders 1 --dtype bf16 --table-offload on \
  --omni-long-token --strict-calibration --addr 127.0.0.1:19647
basal serve --model "$MINI" --orders 1 --mode int8 --table-offload on \
  --omni-long-token --strict-calibration --addr 127.0.0.1:19647
python3 -m basal.server --model "$NANO" --name "${NANO##*/}" --orders 1 --device cuda \
  --mode fast-nocompile --dtype bfloat16 --table-offload on \
  --context-overflow refuse --host 127.0.0.1 --port 19647
python3 -m basal.server --model "$MINI" --name "${MINI##*/}" --orders 1 --mode int8 \
  --table-offload on --context-overflow refuse --host 127.0.0.1 --port 19647
python3 -m basal.server --model "$NANO" --name "${NANO##*/}" --orders 1 --device cuda --mode eager \
  --dtype float32 --eager-forward basal --table-offload on --deterministic \
  --context-overflow refuse --host 127.0.0.1 --port 19647
```

Dla `mini-recheck` użyj [konfiguracji YAML](../../docs/EDGE.md#powtórzenie-przy-progu) z `strict_calibration: true` przy modelu i uruchom `basal serve --config mini.yml --addr 127.0.0.1:19647`. W pomiarze użyliśmy `path` z lokalnym katalogiem tej samej rewizji zamiast `repo` i `revision`. Dla `mini-bare` pomiń pole `recheck`.

W powłoce z ustawionymi `work` i `d` ustaw nazwę przebiegu i uruchom klienta. Na RTX 4060 dla `old`, `collapse` i `up` wybierz `traffic.py`. Ten klient w `old` pomija osiem żądań równoległych z dodatkowymi wejściami. W pozostałych pomiarach użyj `extended.py`. Indeks 292 odpowiada kontroli limitu Edge i nie bierze udziału w tym pomiarze.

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
