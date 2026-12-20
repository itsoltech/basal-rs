# Omni v5 na RTX 4060 i RTX 6000 Ada

20 grudnia 2026 r. Porównaliśmy automatyczny profil tekstowy Nano i Mini z v4 i [Basalem 3.0.7 Remka Kinasa](https://github.com/rkinas/basal/tree/f871378959c4dbe8c72fdc4af035fcb4ed73fafc). **Przy 131 072 tokenach v5 skrócił medianę czasu odpowiedzi względem v4 we wszystkich czterech konfiguracjach.** Przy 65 536 na RTX 6000 Ada szybszy pozostał upstream w trybie eager z SDPA efficient.

| GPU i model | v5 przy 65 536 | efficient przy 65 536 | v4 przy 131 072 | v5 przy 131 072 | Zmiana czasu v5 do v4 | efficient przy 131 072 |
|---|---:|---:|---:|---:|---:|---:|
| RTX 4060 Nano | 10,81 s | 15,98 s | 41,57 s | 35,21 s | -15,3% | 88,31 s |
| RTX 4060 Mini | 24,05 s | — | 83,44 s | 69,91 s | -16,2% | — |
| RTX 6000 Ada Nano | 5,03 s | 3,78 s | 15,14 s | 14,78 s | -2,3% | 18,86 s |
| RTX 6000 Ada Mini | 8,54 s | 8,19 s | 30,33 s | 23,78 s | -21,6% | 33,76 s |

W każdej wypełnionej komórce czasu jest mediana trzech żądań. **GAP** dla Mini na RTX 4060 wynika z braku obsługi int8 w trybie eager upstreamu. W [poprzednim pomiarze int8](../omni-four-2026-12-20/README.md#czas-długich-dokumentów-i-pamięć) serwer zwracał HTTP 503 od 32 768 tokenów. Nie wyliczamy przewagi czasu dla tych przypadków.

## Wnioski

### Długi kontekst i pamięć

Na RTX 6000 Ada przy 8192–65 536 tokenach upstream efficient wyprzedził v5 w obu modelach. Przy 131 072 krótszym czasom v5 towarzyszyła niższa średnia energia całej karty. Nano zużył 3,38 wobec 4,45 kJ na żądanie, Mini 6,11 wobec 7,82 kJ. Na RTX 4060 w Nano v5 wyprzedził efficient we wszystkich pięciu długościach od 8192 tokenów.

Przy 4097 tokenach na RTX 6000 Ada mediana Nano wzrosła względem v4 z 203,76 do 206,44 ms. Dla tej długości mamy tylko trzy teksty. Wyższe limity pamięci kafli na tej karcie oznaczają też większe zapotrzebowanie na VRAM. Poniżej najwyższe obserwacje z całych serii. Ich różnica zależy również od kolejności żądań i zachowania alokatora.

| GPU i model | v4 w MiB | v5 w MiB | Różnica w MiB |
|---|---:|---:|---:|
| RTX 4060 Nano | 5158 | 5638 | +480 |
| RTX 4060 Mini | 7526 | 7206 | -320 |
| RTX 6000 Ada Nano | 6888 | 9224 | +2336 |
| RTX 6000 Ada Mini | 11944 | 13672 | +1728 |

### Krótkie żądania i ruch równoległy

Przy 256 tokenach na RTX 4060 mediana Nano spadła z 32,59 do 31,76 ms, a Mini z 79,18 do 79,05 ms. Na RTX 6000 Ada w Nano wyniosła 15,29 wobec 15,30 ms, a w Mini wzrosła z 27,01 do 27,91 ms. Największe względne zmiany to spadek o 2,5% dla Nano na RTX 4060 i wzrost o 3,3% dla Mini na RTX 6000 Ada. Nie traktujemy połączenia konwersji i zmiany układu jako ogólnego przyspieszenia.

Dla porównania w [poprzedniej serii](../omni-four-2026-12-20/README.md#granica-256-tokenów) najlepsze zmierzone czasy upstreamu przy 256 tokenach na RTX 4060 wynosiły 31,13 ms dla Nano i 74,33 ms dla Mini, a na RTX 6000 Ada odpowiednio 17,04 i 24,70 ms. Wtedy mierzyliśmy także tryby fast i int8 z automatycznym scalaniem projekcji oraz z wymuszonym scalaniem. Tych liczb nie włączamy do median z obecnej sesji.

Zachowujemy domyślne okno 3 ms. Dla Nano v4 na RTX 6000 Ada przy 16 klientach okno 1 ms dawało 255,2 wobec 238,9 żądania/s z oknem domyślnym, ale przy czterech klientach przepustowość spadała ze 157,0 do 127,4 żądania/s, a p95 rosło z 25,33 do 32,29 ms. Nie sprawdzaliśmy zmiany okna na innych kartach ani w innych modelach.

W obecnej serii przy 16 klientach przepustowość v5 względem v4 wzrosła w trzech konfiguracjach. Wyjątkiem jest Mini na RTX 6000 Ada, gdzie spadła ze 114,7 do 113,3 żądania/s, a p95 wzrosło ze 143,0 do 156,2 ms. Przy 16 klientach na RTX 4060 Nano w trybie efficient obsłużył 110,2 żądania/s, a w v5 104,8.

Na RTX 6000 Ada dla obu modeli przy 1, 4 i 8 klientach średnia energia na krótką odpowiedź była wyższa w v5 niż w v4. Największy względny wzrost wystąpił w Nano przy czterech klientach, z 1,195 do 1,357 J. Przy 16 klientach oba modele zużyły nieco mniej energii na odpowiedź.

### Jakość i pasmo powtórzeń

- **1320/1320** pojedynczych odpowiedzi v5 zachowało klasę i kwalifikację przy 90% względem v4. Na wszystkich 48 długich wejściach zmieniły się bity co najmniej jednej z porównywanych liczb. Największa różnica prawdopodobieństwa pierwszej kategorii między wersjami wyniosła 0,297 punktu procentowego.
- **48/48** porównań przyczynowych v5 z FP32 zachowało klasę i kwalifikację przy 90%. Wszystkie trafiły w etykiety. To 12 różnych wejść ocenionych w czterech konfiguracjach. Największa różnica prawdopodobieństwa wyniosła 0,495 punktu procentowego.
- **7 różnic klas i 13 różnic przy progu** względem FP32 w 1320 porównaniach sekwencyjnych v5. Wszystkie dotyczą MASSIVE PL. Klasa zmieniła się na indeksach 192, 213, 227 i 229 w różnych konfiguracjach. Na próbie ogólnej przy 90% Nano na RTX 4060 różni się od FP32 w dwóch przypadkach, 119 i 191.
- Oba modele w v5 i FP32 pomyliły fragment dokumentacji klienta (294) z opisem Batch API. Nano pomylił też opis zadań wsadowych w SDK (302). Oba modele poprawnie rozpoznały wszystkie sześć jednoznacznych poleceń biznesowych. Na niejednoznacznych Nano trafił 5/6 etykiet, a Mini 4/6, tak samo jak FP32.
- W trudnej próbie C16 po włączeniu `recheck` liczba różnic względem kwalifikacji pojedynczego żądania v5 przy 90% spadła z 49 do zera na 1536 odpowiedzi. Pozostało 29 różnic klasy. Ponowienie używa tego samego modelu. Na RTX 6000 Ada po włączeniu powtórzeń liczba różnic przy progu względem FP32 wzrosła z 17 do 24 w Nano i z 8 do 12 w Mini. W Mini wzrosła też liczba zmian klasy względem FP32 z 1 do 7, a liczba trafień spadła z 287 do 285 na 384 odpowiedzi. Przepustowość spadła na obu kartach i dla obu modeli. Zachowujemy opcję wyłączoną domyślnie. Wynik dotyczy natywnego HTTP z pojedynczym pytaniem `choice`.

## Co się zmieniło

Automatyczny [profil tekstowy Omni](../../docs/EDGE.md#profil-dla-długich-dokumentów) w obu wersjach przechowuje tabele na hoście. Nano ma wagi BF16. Mini na RTX 4060 używa W8A16 z osobną kalibracją, a na RTX 6000 Ada gęstych wag BF16. Użytkownik nie wybiera wersji kerneli. Zmiana sygnatury planu wymaga ponownego dopasowania reguł i sprawdzenia progów aplikacji.

- Do 4096 tokenów włącznie obowiązuje uwaga dwukierunkowa. Dla pełnych kafli o długości 64, 128, 192 lub 256 po dopełnieniu v5 łączy zmianę układu głów i konwersję wyniku z FP32 na BF16. Nie zmienialiśmy kolejności redukcji. CUDA Graphs nie wdrożyliśmy. Odczyt tabel z hosta synchronizuje urządzenie, a odtwarzanie grafu wymaga stabilnych adresów buforów dla poszczególnych kształtów. Nie mierzyliśmy zysku z grafów w Rust.
- Powyżej 4096 tokenów v5 czyta K/V bezpośrednio w przyczynowych kaflach globalnych i przesuwnych oraz przy globalnym odczycie jednej pozycji. W v4 ta ścieżka dotyczyła tylko uwagi globalnej powyżej 32 768 kluczy. Softmax jest liczony w FP32, prawdopodobieństwa przed mnożeniem przez V są zaokrąglane do BF16, a akumulacja pozostaje w FP32. Pojedynczy odczyt przesuwny zachowuje FP32.
- Dla urządzenia o nazwie `NVIDIA RTX 6000 Ada Generation` v5 ustala przy tworzeniu planu fragmenty po 4096 tokenów i do 512 MiB wyników QK. Na pozostałych kartach, w tym RTX 4060, pozostają 2048 i 128 MiB. Kafel globalny mieści do 512 zapytań i jest zaokrąglany w dół co 32. Przy 131 072 kluczach ma odpowiednio 128 lub 32 wiersze. Na większej karcie zmiana obejmuje naraz arytmetykę, kopiowanie i wielkość fragmentów. Czasy HTTP nie pozwalają rozdzielić ich wpływu.

## Metoda

Na każdej karcie działał jeden serwer pomiarowy naraz. Każdy wariant startował w osobnym procesie. Użyliśmy natywnego HTTP, `orders=1`, kalibracji modelu, bez skracania kontekstu i bez pamięci podręcznej odpowiedzi. Każda seria zaczynała się siedmioma żądaniami rozgrzewki. Czas HTTP liczymy od rozpoczęcia wysyłania po nawiązaniu połączenia do odczytu całej odpowiedzi, przed dekodowaniem JSON.

| Seria w archiwum | Konfiguracja |
|---|---|
| `base`, `again` | Rust v4 przed pomiarem v5 oraz po nim. Pierwsza seria zawiera jedno przejście po pięciu długościach, druga dwa przejścia i kontrolę granicy bufora oraz ustaw |
| `trial` | Rust v5 z ustawieniami domyślnymi |
| `replay` | Rust v5 z opcją `recheck` dla pasma 89–91% |
| `w0`, `w1`, `w6` | Rust v4 Nano na RTX 6000 Ada z jawnym oknem zbierania partii w ms |
| `efficient` | Basal 3.0.7, eager BF16 z SDPA efficient w obu typach warstw i tabelami na hoście |
| `fp` | Referencja na RTX 6000 Ada, deterministyczny eager FP32 Basala 3.0.7 z tabelami na hoście |

Każde przejście obejmuje te same pięć raportów od 8192 do 131 072 tokenów w kolejności rosnącej. Trzy przejścia v5 i trzy `efficient` wykonaliśmy bez restartu wewnątrz serii. FP32 ma jedno przejście. Pomiar ogranicza wpływ pojedynczego odchylenia, lecz nie zapewnia niezależnych prób na nowych dokumentach. Nie porównujemy czasu ładowania modeli. Próbki VRAM z całej karty co 100 ms mogą ominąć chwilowy szczyt. Na RTX 6000 Ada energia to zmiana licznika NVML całej karty bez odejmowania poboru w spoczynku. RTX 4060 nie udostępniła tego licznika.


### Wejścia i jakość

- Indeksy 0–255 pochodzą z [MASSIVE PL](../../examples/optimize-massive-pl/README.md). Użyliśmy [znanej już próby](../omni-long-v2-2026-12-20/README.md#dane-i-ograniczenia) z pytaniem o kalendarz, w tym 64 wypowiedzi celowo wybranych blisko progów. Nie należy przenosić częstości błędów w tej grupie na typowy ruch.
- Indeksy 256–258 oraz 311–313 to krótkie angielskie polecenia. Indeksy 259–290 to polskie raporty syntetyczne. Do 4097 tokenów zmienialiśmy położenie polecenia między początkiem, środkiem a końcem raportu. Przy 65 536 tokenach polecenie zmiany terminu jest w środku, a przy 131 072 polecenie wysłania wiadomości na końcu. Długość obejmuje całe pytanie z opcjami.
- Indeksy 291–310 to 20 fragmentów o długości od 361 do 3279 tokenów z 14 publicznych plików dokumentacji basal-rs z rewizji `6dd4b90f`. Dla dziesięciu głównym tematem są zadania wsadowe w tle. Pozostałe obejmują m.in. grupowanie zapytań online. Etykiety i zakresy wierszy ustaliliśmy przed pomiarem. To mała próba jednego rodzaju dokumentów.
- Indeksy 314–325 to 12 ręcznie ułożonych poleceń biznesowych o kalendarzu, fakturach i zamówieniach. Pierwsze sześć jest jasnych, w pozostałych oznaczenie klasy jest dyskusyjne. Dwie wersje raportu z indeksu 288 mają po usunięciu lub dodaniu znaku wypełnienia 32 767 i 32 769 tokenów (326–327).
- Indeksy 328–329 to pełne działy aktów prawnych z API Sejmu, bez przypisów redakcyjnych. [Dział II Prawa zamówień publicznych](https://api.sejm.gov.pl/eli/acts/DU/2024/1320/text.html) liczy po dodaniu pytania 51 399 tokenów, a [dział XI ustawy o VAT](https://api.sejm.gov.pl/eli/acts/DU/2024/361/text.html) liczy 41 913. Pytamy o główny temat. Techniczny klucz `calendar` oznacza tu „Zamówienia publiczne”, a `other` oznacza „Inny temat”. Dwa teksty z jednego źródła nie wystarczają do oceny jakości analizy prawnej.
- Przyjmujemy, że automatyzacja akceptuje odpowiedź z `confidence >= 0.90`. FP32 pozwala sprawdzić, czy inna konfiguracja zmienia decyzję lub przekroczenie progu. Trafność oceniamy niezależnie według etykiet.

Źródłem polskich poleceń jest [MASSIVE 1.1](https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz) © Amazon.com Inc. or its affiliates, [FitzGerald i in.](https://arxiv.org/abs/2204.08582), oparte na [SLURP, Bastianelli i in.](https://aclanthology.org/2020.emnlp-main.588/). Dobór próby i przypisanie do dwóch klas pochodzą z basal-rs. Dane i adaptacja na licencji [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Zobacz [NOTICE](../../examples/optimize-massive-pl/NOTICE.md).

## Długie dokumenty

Mediana czasu HTTP w sekundach. Ostatnie kolumny pokazują zakres trzech obserwacji przy 131 072 tokenach i najwyższą próbkę zajętości karty w MiB w całej serii, włącznie z krótkimi żądaniami. Dla v4 bierzemy wyższą wartość z obu procesów. Wiersze FP32 podają pojedyncze czasy.

| Karta i seria | 8192 | 16 384 | 32 768 | 65 536 | 131 072 | Min–maks. | MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4060 nano v4 | 0,829 | 2,012 | 5,481 | 13,202 | 41,573 | 41,496–41,659 | 5158 |
| 4060 nano v5 | 0,708 | 1,559 | 3,746 | 10,811 | 35,206 | 35,163–35,335 | 5638 |
| 4060 nano-efficient | 0,793 | 1,807 | 4,521 | 15,979 | 88,307 | 88,265–88,328 | 7866 |
| 4060 mini v4 | 2,181 | 4,954 | 12,179 | 28,344 | 83,445 | 83,247–83,449 | 7526 |
| 4060 mini v5 | 1,953 | 4,179 | 9,406 | 24,052 | 69,905 | 69,890–69,924 | 7206 |
| 6000 nano v4 | 0,393 | 0,892 | 2,273 | 5,103 | 15,135 | 15,097–15,383 | 6888 |
| 6000 nano v5 | 0,367 | 0,750 | 1,805 | 5,027 | 14,782 | 14,754–15,070 | 9224 |
| 6000 nano-efficient | 0,250 | 0,465 | 1,185 | 3,778 | 18,860 | 18,815–18,903 | 17772 |
| 6000 nano-fp | 0,775 | 1,719 | 3,997 | 10,553 | 32,912 | — | 17762 |
| 6000 mini v4 | 0,784 | 1,803 | 4,774 | 10,222 | 30,333 | 30,033–30,478 | 11944 |
| 6000 mini v5 | 0,756 | 1,534 | 3,433 | 8,537 | 23,784 | 23,719–23,814 | 13672 |
| 6000 mini-efficient | 0,603 | 1,202 | 2,900 | 8,190 | 33,760 | 33,632–33,940 | 29930 |
| 6000 mini-fp | 2,348 | 4,963 | 10,827 | 25,662 | 69,482 | — | 47816 |

Na RTX 6000 Ada średnia energia w kJ na żądanie pochodzi z trzech przejść. Przy krótkim pomiarze licznik może mieć zbyt małą rozdzielczość czasową.

| Seria | 32 768 | 65 536 | 131 072 |
| --- | ---: | ---: | ---: |
| 6000 nano v4 | 0,525 | 1,207 | 3,860 |
| 6000 nano v5 | 0,371 | 1,063 | 3,380 |
| 6000 nano-efficient | 0,315 | 1,000 | 4,454 |
| 6000 mini v4 | 1,190 | 2,658 | 8,203 |
| 6000 mini v5 | 0,813 | 2,081 | 6,107 |
| 6000 mini-efficient | 0,796 | 2,086 | 7,815 |

## Krótki tekst i granica uwagi

Mediany HTTP w ms. Przy 64 tokenach wykonaliśmy pięć przejść po trzech różnych tekstach. Dla 255, 256 i 257 w Rust wykorzystaliśmy dziesięć przejść po dziewięciu raportach, po trzy na długość. Pozostałe wartości mają trzy obserwacje. Dla pierwszych trzech poleceń angielskich serwer policzył 68 zamiast oczekiwanych 64 tokenów. Tabela rozróżnia oba zestawy.

| Karta i seria | 64 | 68 | 128 | 255 | 256 | 257 | 512 | 1024 | 4096 | 4097 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4060 nano v4 | 22,17 | 25,16 | 24,55 | 32,63 | 32,59 | 37,87 | 50,36 | 90,53 | 393,45 | 385,46 |
| 4060 nano v5 | 22,13 | 24,50 | 24,24 | 31,96 | 31,76 | 37,58 | 50,92 | 90,31 | 390,30 | 344,25 |
| 4060 nano-efficient | 37,95 | 40,68 | 38,16 | 39,00 | 41,10 | 42,59 | 48,28 | 90,77 | 601,67 | 381,89 |
| 4060 mini v4 | 36,99 | 51,25 | 50,43 | 79,92 | 79,18 | 83,48 | 122,58 | 239,59 | 1014,12 | 1042,37 |
| 4060 mini v5 | 36,85 | 50,99 | 50,31 | 79,47 | 79,05 | 83,85 | 123,76 | 240,23 | 1014,01 | 974,23 |
| 6000 nano v4 | 11,64 | 13,79 | 13,74 | 15,52 | 15,30 | 16,67 | 24,58 | 42,37 | 145,96 | 203,76 |
| 6000 nano v5 | 11,89 | 12,77 | 12,56 | 15,45 | 15,29 | 16,66 | 21,43 | 34,93 | 132,38 | 206,44 |
| 6000 nano-efficient | 34,21 | 37,57 | 34,25 | 34,34 | 34,45 | 33,13 | 34,37 | 39,30 | 155,65 | 127,92 |
| 6000 mini v4 | 20,36 | 21,93 | 22,55 | 27,26 | 27,01 | 30,85 | 41,25 | 74,78 | 305,54 | 387,22 |
| 6000 mini v5 | 20,39 | 22,03 | 21,94 | 28,05 | 27,91 | 32,10 | 41,26 | 73,47 | 305,32 | 381,68 |
| 6000 mini-efficient | 56,85 | 58,44 | 57,19 | 59,42 | 58,45 | 59,46 | 61,52 | 74,39 | 345,42 | 304,50 |

## Ruch równoległy

Każda liczba klientów C ma trzy serie po 128 tych samych krótkich poleceń, po równo na klienta. Klienci startują razem, wysyłają kolejne żądanie po uzyskaniu odpowiedzi i za każdym razem otwierają połączenie. Przepustowość to 384 podzielone przez łączny czas serii z połączeniami i dekodowaniem. P50 oznacza medianę, p95 i p99 liczymy z pozycji ⌈p × 384⌉. Czasy w ms, energia w J na odpowiedź. Kolumna Δ FP32 podaje liczbę zmienionych klas i zmian kwalifikacji przy progu 90% względem pojedynczego żądania FP32 tego samego modelu. Żądania powtórzone są liczone osobno.

| Karta i seria | C | Żąd./s | p50 | p95 | p99 | J/odp. | Δ FP32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4060 nano v4 | 1 | 40,2 | 24,6 | 25,1 | 25,6 | — | 0 / 3 |
| 4060 nano v4 | 4 | 74,7 | 52,6 | 53,6 | 66,6 | — | 0 / 0 |
| 4060 nano v4 | 8 | 92,8 | 85,3 | 86,4 | 86,8 | — | 3 / 0 |
| 4060 nano v4 | 16 | 102,1 | 155,0 | 156,9 | 157,6 | — | 0 / 0 |
| 4060 nano v5 | 1 | 40,7 | 24,3 | 24,9 | 25,4 | — | 0 / 3 |
| 4060 nano v5 | 4 | 76,3 | 51,4 | 52,8 | 65,9 | — | 0 / 0 |
| 4060 nano v5 | 8 | 95,3 | 83,0 | 84,5 | 85,4 | — | 3 / 0 |
| 4060 nano v5 | 16 | 104,8 | 150,8 | 153,8 | 154,8 | — | 0 / 0 |
| 4060 nano-efficient | 1 | 24,9 | 40,1 | 43,0 | 45,0 | — | 0 / 3 |
| 4060 nano-efficient | 4 | 53,7 | 80,0 | 86,7 | 96,2 | — | 0 / 3 |
| 4060 nano-efficient | 8 | 92,8 | 85,8 | 95,4 | 103,3 | — | 3 / 0 |
| 4060 nano-efficient | 16 | 110,2 | 142,6 | 161,1 | 163,7 | — | 1 / 0 |
| 4060 mini v4 | 1 | 19,6 | 50,7 | 51,2 | 51,4 | — | 0 / 0 |
| 4060 mini v4 | 4 | 32,2 | 123,0 | 126,8 | 146,6 | — | 0 / 3 |
| 4060 mini v4 | 8 | 35,0 | 227,8 | 231,5 | 232,3 | — | 0 / 0 |
| 4060 mini v4 | 16 | 36,0 | 442,2 | 446,4 | 453,2 | — | 0 / 3 |
| 4060 mini v5 | 1 | 19,7 | 50,4 | 51,0 | 51,3 | — | 0 / 0 |
| 4060 mini v5 | 4 | 32,4 | 121,6 | 125,2 | 201,7 | — | 0 / 3 |
| 4060 mini v5 | 8 | 35,4 | 225,1 | 227,9 | 228,5 | — | 0 / 0 |
| 4060 mini v5 | 16 | 36,4 | 437,2 | 442,9 | 445,5 | — | 0 / 3 |
| 6000 nano v4 | 1 | 76,6 | 12,5 | 13,7 | 13,8 | 2,607 | 0 / 0 |
| 6000 nano v4 | 4 | 157,0 | 23,9 | 25,3 | 38,4 | 1,195 | 0 / 3 |
| 6000 nano v4 | 8 | 213,0 | 34,6 | 37,5 | 51,1 | 0,943 | 3 / 0 |
| 6000 nano v4 | 16 | 238,9 | 61,5 | 69,4 | 75,7 | 0,857 | 2 / 2 |
| 6000 nano v5 | 1 | 76,7 | 12,5 | 13,7 | 13,8 | 2,808 | 0 / 0 |
| 6000 nano v5 | 4 | 156,4 | 24,1 | 25,8 | 35,1 | 1,357 | 0 / 3 |
| 6000 nano v5 | 8 | 216,3 | 34,2 | 36,8 | 37,9 | 0,976 | 3 / 0 |
| 6000 nano v5 | 16 | 242,5 | 60,7 | 67,4 | 71,9 | 0,815 | 1 / 1 |
| 6000 nano-efficient | 1 | 26,1 | 32,6 | 50,2 | 50,7 | 5,118 | 0 / 3 |
| 6000 nano-efficient | 4 | 47,9 | 74,7 | 105,5 | 109,0 | 2,723 | 0 / 4 |
| 6000 nano-efficient | 8 | 77,3 | 91,9 | 127,5 | 130,5 | 1,614 | 0 / 2 |
| 6000 nano-efficient | 16 | 122,8 | 122,5 | 149,9 | 155,7 | 1,089 | 1 / 0 |
| 6000 mini v4 | 1 | 45,1 | 21,8 | 22,6 | 23,1 | 5,853 | 0 / 0 |
| 6000 mini v4 | 4 | 91,8 | 41,7 | 43,6 | 68,0 | 2,608 | 0 / 0 |
| 6000 mini v4 | 8 | 111,4 | 67,6 | 71,8 | 108,8 | 2,195 | 0 / 0 |
| 6000 mini v4 | 16 | 114,7 | 134,7 | 143,0 | 166,2 | 2,209 | 0 / 1 |
| 6000 mini v5 | 1 | 45,4 | 21,7 | 22,2 | 23,3 | 5,963 | 0 / 0 |
| 6000 mini v5 | 4 | 90,1 | 42,6 | 45,2 | 59,6 | 2,611 | 0 / 0 |
| 6000 mini v5 | 8 | 110,3 | 69,0 | 72,1 | 83,6 | 2,304 | 0 / 0 |
| 6000 mini v5 | 16 | 113,3 | 135,9 | 156,2 | 162,4 | 2,207 | 0 / 2 |
| 6000 mini-efficient | 1 | 20,4 | 56,9 | 59,1 | 62,1 | 7,875 | 0 / 0 |
| 6000 mini-efficient | 4 | 40,3 | 86,1 | 127,0 | 132,1 | 4,603 | 0 / 0 |
| 6000 mini-efficient | 8 | 69,3 | 101,7 | 141,8 | 160,2 | 2,801 | 0 / 0 |
| 6000 mini-efficient | 16 | 96,7 | 164,8 | 183,2 | 192,5 | 2,199 | 0 / 0 |

## Okno zbierania partii

Nano v4 na RTX 6000 Ada. Porównujemy jawne okna 0, 1 i 6 ms z domyślnymi 3 ms dla planu z batched cuBLAS. Zero wyłącza oczekiwanie. Poniżej są mediany z nagłówków kolejki i obliczeń oraz p95 całego żądania w ms. Pełna partia oznacza liczbę odpowiedzi z nagłówkiem rozmiaru partii równym C. Mediany kolejki i obliczeń wyznaczamy niezależnie.

| Okno w ms | C | Żąd./s | Kolejka | Obliczenia | p95 | Pełna /384 | Δ FP32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 4 | 133,5 | 10,83 | 17,33 | 29,88 | 0 | 0 / 0 |
| 1 | 4 | 127,4 | 11,97 | 17,38 | 32,29 | 0 | 0 / 0 |
| 3 | 4 | 157,0 | 3,23 | 19,67 | 25,33 | 372 | 0 / 3 |
| 6 | 4 | 142,5 | 6,10 | 19,60 | 27,77 | 372 | 0 / 3 |
| 0 | 8 | 200,8 | 9,15 | 25,95 | 41,12 | 0 | 0 / 1 |
| 1 | 8 | 192,4 | 14,53 | 24,29 | 41,88 | 0 | 0 / 2 |
| 3 | 8 | 213,0 | 2,83 | 29,99 | 37,46 | 376 | 3 / 0 |
| 6 | 8 | 200,3 | 5,60 | 29,32 | 39,67 | 384 | 3 / 0 |
| 0 | 16 | 254,6 | 4,71 | 46,36 | 65,99 | 0 | 0 / 2 |
| 1 | 16 | 255,2 | 17,28 | 37,55 | 63,96 | 0 | 1 / 1 |
| 3 | 16 | 238,9 | 16,15 | 41,86 | 69,41 | 64 | 2 / 2 |
| 6 | 16 | 239,5 | 5,36 | 48,66 | 71,63 | 240 | 0 / 1 |

## Jakość pojedynczych decyzji

Trafienia według ręcznych etykiet. Ogólne i trudne to dwie części MASSIVE PL. Dwie kolejne kolumny dotyczą jasnych i niejednoznacznych poleceń biznesowych. Błędne ≥90% oraz różnice względem FP32 dotyczą wyłącznie 256 poleceń MASSIVE PL. Δp to średnia i maksymalna różnica bezwzględna prawdopodobieństwa klasy kalendarza w punktach procentowych.

| Karta i seria | Ogólne /192 | Trudne /64 | Jasne /6 | Niejedn. /6 | Dokumentacja /20 | Błędne ≥90% | Δ FP32 | Δp śr. / maks. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4060 nano v5 | 178 | 46 | 6 | 5 | 18 | 7 | 3 / 5 | 0,24 / 2,36 |
| 4060 nano-efficient | 178 | 46 | 6 | 5 | 18 | 7 | 3 / 4 | 0,22 / 2,15 |
| 4060 mini v5 | 171 | 49 | 6 | 4 | 19 | 8 | 1 / 2 | 0,24 / 2,43 |
| 6000 nano v5 | 178 | 48 | 6 | 5 | 18 | 7 | 1 / 4 | 0,22 / 3,00 |
| 6000 nano-efficient | 178 | 48 | 6 | 5 | 18 | 7 | 1 / 4 | 0,21 / 2,58 |
| 6000 nano-fp | 178 | 49 | 6 | 5 | 18 | 7 | 0 / 0 | 0,00 / 0,00 |
| 6000 mini v5 | 171 | 48 | 6 | 4 | 19 | 7 | 2 / 2 | 0,18 / 2,49 |
| 6000 mini-efficient | 171 | 48 | 6 | 4 | 19 | 7 | 2 / 2 | 0,17 / 2,01 |
| 6000 mini-fp | 171 | 48 | 6 | 4 | 19 | 7 | 0 / 0 | 0,00 / 0,00 |

Wejścia przyczynowe to trzy raporty po 4097 tokenów, pięć dłuższych raportów, dwa dodatkowe przypadki wokół 32 768 i dwa akty prawne. Każdy indeks liczymy raz. Dla powtórzeń wybieramy ostatnią odpowiedź. Δ oznacza kolejno różnice klas i kwalifikacji przy 90%. W Mini na RTX 4060 porównanie do gęstego FP32 obejmuje też wpływ kwantyzacji i odrębnej kalibracji.

| Karta i seria | Trafienia /12 | Δ FP32 /12 | Δp śr. / maks. | Δ v4 /12 | Trafienia /330 | Δ FP32 /330 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4060 nano v4 | 12 | 0 / 0 | 0,071 / 0,366 | — | 293 | 3 / 5 |
| 4060 nano v5 | 12 | 0 / 0 | 0,079 / 0,495 | 0 / 0 | 293 | 3 / 5 |
| 4060 mini v4 | 12 | 0 / 0 | 0,054 / 0,270 | — | 288 | 1 / 2 |
| 4060 mini v5 | 12 | 0 / 0 | 0,036 / 0,195 | 0 / 0 | 288 | 1 / 2 |
| 6000 nano v4 | 12 | 0 / 0 | 0,059 / 0,466 | — | 295 | 1 / 4 |
| 6000 nano v5 | 12 | 0 / 0 | 0,065 / 0,344 | 0 / 0 | 295 | 1 / 4 |
| 6000 nano-fp | 12 | 0 / 0 | 0,000 / 0,000 | — | 296 | 0 / 0 |
| 6000 mini v4 | 12 | 0 / 0 | 0,020 / 0,055 | — | 287 | 2 / 2 |
| 6000 mini v5 | 12 | 0 / 0 | 0,020 / 0,083 | 0 / 0 | 287 | 2 / 2 |
| 6000 mini-fp | 12 | 0 / 0 | 0,000 / 0,000 | — | 287 | 0 / 0 |

Na aktach prawnych podajemy prawdopodobieństwo tematu „Zamówienia publiczne” w procentach oraz czas pojedynczego żądania w sekundach. Oczekujemy wysokiego prawdopodobieństwa dla PZP i niskiego dla VAT.

| Karta i seria | PZP % | PZP s | VAT % | VAT s |
| --- | ---: | ---: | ---: | ---: |
| 4060 nano v4 | 98,916 | 10,290 | 0,314 | 7,387 |
| 4060 nano v5 | 99,027 | 7,504 | 0,293 | 5,409 |
| 4060 mini v4 | 97,988 | 21,855 | 0,094 | 16,321 |
| 4060 mini v5 | 97,913 | 17,434 | 0,100 | 12,931 |
| 6000 nano v4 | 98,994 | 3,889 | 0,286 | 3,041 |
| 6000 nano v5 | 98,972 | 3,524 | 0,284 | 2,673 |
| 6000 nano-fp | 98,973 | 7,267 | 0,280 | 5,489 |
| 6000 mini v4 | 97,678 | 7,814 | 0,084 | 6,112 |
| 6000 mini v5 | 97,729 | 6,323 | 0,089 | 4,832 |
| 6000 mini-fp | 97,718 | 18,505 | 0,089 | 14,493 |

## Stabilność w partii i powtórzenie przy progu

16 klientów, 64 przypadki progowe z MASSIVE PL powtórzone po sześć razy. Trzy serie po 128 odpowiedzi. Porównanie do C1 dotyczy pojedynczej odpowiedzi v5 z tej samej karty. Δ podaje liczbę zmienionych klas i kwalifikacji przy 90%. Pasmo 89–91% wyzwala powtórne obliczenie w izolacji. Liczbę powtórzeń odczytujemy z pola `usage.rechecked`. Skład partii może zmieniać się pomiędzy procesami, więc różnicy liczników nie można przypisać wyłącznie powtórzeniom.

| Karta i seria | Ponowienia /384 | Δ C1 | Δ FP32 | Trafienia /384 | Błędne ≥90% | Żąd./s | p50 ms | p95 ms | p99 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4060 nano v5 | 0 | 19 / 23 | 13 / 19 | 281 | 6 | 103,2 | 150,9 | 170,8 | 219,8 |
| 4060 nano v5 + recheck | 102 | 18 / 0 | 12 / 18 | 282 | 6 | 62,5 | 223,6 | 344,3 | 371,0 |
| 4060 mini v5 | 0 | 0 / 7 | 6 / 19 | 294 | 6 | 36,2 | 436,1 | 483,9 | 634,2 |
| 4060 mini v5 + recheck | 43 | 0 / 0 | 6 / 12 | 294 | 6 | 30,3 | 483,5 | 737,1 | 784,0 |
| 6000 nano v5 | 0 | 14 / 7 | 20 / 17 | 274 | 6 | 232,0 | 59,9 | 75,7 | 84,5 |
| 6000 nano v5 + recheck | 99 | 6 / 0 | 12 / 24 | 282 | 6 | 141,0 | 95,2 | 147,4 | 157,4 |
| 6000 mini v5 | 0 | 11 / 12 | 1 / 8 | 287 | 1 | 114,1 | 133,7 | 144,3 | 158,0 |
| 6000 mini v5 + recheck | 42 | 5 / 0 | 7 / 12 | 285 | 0 | 91,7 | 154,7 | 286,3 | 365,6 |

## Kontrola identyczności wyników do 4096 tokenów

Porównujemy klasę oraz bity prawdopodobieństwa pierwszej kategorii i pewności po odczytaniu liczb z JSON. To kontrola widocznego wyniku, bez wglądu w tensory pośrednie. Każda konfiguracja ma 804 pary sekwencyjne obejmujące też powtórzenia i C1. Osobno dołączyliśmy trzy raporty po 192 tokeny oraz po pięć partii czterech żądań dla czterech długości. Klient wysyła po jednej czwórce naraz. Zachowujemy parę, gdy każde żądanie po obu stronach potwierdza pełną partię i żadnego nie ponowiono. Kolumny partii zawierają liczbę porównanych odpowiedzi na 20 możliwych. Ostatnia kolumna sumuje niezgodności z v4 we wszystkich porównanych parach.

| Karta i model | C1 | C1 przy 192 | C4 do 64 | C4 do 128 | C4 do 192 | C4 do 256 | Niezgodne |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4060 nano | 804 | 3 | 16 | 20 | 20 | 20 | 0 |
| 4060 mini | 804 | 3 | 0 | 20 | 20 | 20 | 0 |
| 6000 nano | 804 | 3 | 16 | 20 | 20 | 20 | 0 |
| 6000 mini | 804 | 3 | 0 | 20 | 20 | 20 | 0 |

Łącznie 3500 porównanych par dało identyczne bity. W obu seriach Mini z opcją `recheck` przy 64 tokenach w każdej czwórce doszło do powtórzenia co najmniej jednej odpowiedzi. **GAP** dotyczy więc pełnej partii Mini tej długości. Pojedyncze żądania o 64 tokenach są ujęte w C1. W Nano w jednej z pięciu prób na każdej karcie nie udało się zestawić pełnej pary czwórek przy 64 tokenach.

## Osobny pomiar FlashAttention

Jedna syntetyczna globalna warstwa przyczynowa. Ostatnie 2048 zapytań, osiem głów Q o wymiarze 512, jedna lub dwie głowy K/V. Czasy w ms to mediany czterech wywołań mierzonych zdarzeniami CUDA po rozgrzewce, ze zmianą kolejności. Wariant bezpośredni korzysta z cuBLAS i limitu 128 MiB na wyniki QK na obu kartach. Na RTX 6000 Ada to węższy kafel niż w docelowym planie v5 dla długich wejść. Porównujemy czas dwóch implementacji jednej operacji. Względny błąd L2 jest liczony względem wyniku bezpośredniego w BF16.

| Karta | Głowy KV | Klucze | cuBLAS | Flash | cuBLAS / Flash | L2 % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4060 | 1 | 2048 | 2,42 | 2,26 | 1,07 | 0,274 |
| 4060 | 1 | 8192 | 11,88 | 14,09 | 0,84 | 0,278 |
| 4060 | 1 | 32768 | 50,10 | 56,10 | 0,89 | 0,278 |
| 4060 | 1 | 65536 | 128,28 | 113,29 | 1,13 | 0,278 |
| 4060 | 1 | 131072 | 261,74 | 228,52 | 1,15 | 0,279 |
| 4060 | 2 | 2048 | 2,16 | 2,02 | 1,07 | 0,275 |
| 4060 | 2 | 8192 | 11,43 | 12,72 | 0,90 | 0,277 |
| 4060 | 2 | 32768 | 58,34 | 56,19 | 1,04 | 0,278 |
| 4060 | 2 | 65536 | 155,92 | 114,78 | 1,36 | 0,278 |
| 4060 | 2 | 131072 | 317,06 | 232,17 | 1,37 | 0,280 |
| 6000 | 1 | 2048 | 0,39 | 0,44 | 0,88 | 0,274 |
| 6000 | 1 | 8192 | 2,58 | 2,18 | 1,18 | 0,278 |
| 6000 | 1 | 32768 | 14,37 | 11,23 | 1,28 | 0,278 |
| 6000 | 1 | 65536 | 32,01 | 24,28 | 1,32 | 0,278 |
| 6000 | 1 | 131072 | 76,78 | 44,96 | 1,71 | 0,279 |
| 6000 | 2 | 2048 | 0,38 | 0,45 | 0,83 | 0,275 |
| 6000 | 2 | 8192 | 2,59 | 2,18 | 1,19 | 0,277 |
| 6000 | 2 | 32768 | 14,14 | 11,61 | 1,22 | 0,278 |
| 6000 | 2 | 65536 | 35,02 | 22,45 | 1,56 | 0,278 |
| 6000 | 2 | 131072 | 100,05 | 42,42 | 2,36 | 0,280 |

Prototyp FlashAttention pozostaje poza serwerem. W kaflu 64 × 32 liczy softmax przyrostowo i zaokrągla wagi do BF16 przed końcową normalizacją. Dla 131 072 kluczy w geometrii Mini na RTX 4060 skrócił czas z 317,06 do 232,17 ms, a na RTX 6000 Ada ze 100,05 do 42,42 ms. Przy 8192 kluczach na RTX 4060 był wolniejszy dla obu geometrii. Używa 80 KiB pamięci współdzielonej na blok i 255 rejestrów na wątek, z jednym aktywnym blokiem na multiprocesor. Różne kolejności sumowania i zaokrąglenia dały różne bity. Nie ocenialiśmy jakości modelu z tym prototypem względem FP32.

## Środowisko i odtworzenie

Linux x86_64, obie karty SM89. RTX 4060 8 GB ze sterownikiem 615.78.08 i PyTorch 2.11.0+cu128. RTX 6000 Ada 48 GB ze sterownikiem 580.159.03 i PyTorch 2.11.0+cu130. Użyliśmy [Basala 3.0.7 Remka Kinasa](https://github.com/rkinas/basal/tree/f871378959c4dbe8c72fdc4af035fcb4ed73fafc) i modeli [Nano](https://huggingface.co/Remek/basal-omni-2.0-nano/tree/bac6fe4106361459088a42e6038106f6993b9802) oraz [Mini](https://huggingface.co/Remek/basal-omni-2.0-mini/tree/b536a8ad60f8dde12560378b4f36042197387012). Identyfikatory modeli to odpowiednio `18f97d9eafc3a988` i `8b4095db2abedf10`.

| Wersja Rust | Commit | SHA-256 po `strip` |
|---|---|---|
| base, again, w0, w1, w6 | [9099f2ad](https://github.com/itsoltech/basal-rs/tree/9099f2adda84b4ce0944dcbc92f76c5d607ac4d3) | `91ed2dc759a2e6a4443fef7a08ae2fa4532f33a37c56291c65f0e64f80e96e40` |
| trial, replay | [4526322e](https://github.com/itsoltech/basal-rs/tree/4526322e78c1c59f6dbb76da4978dcd1cf25ac48) | `2992c284687adee99a05e3ac408026427df2c482457413707b634b86c6a18971` |

### Dane i sprawdzenie wyników

Archiwum zawiera wybrane pola odpowiedzi, bez surowych żądań w śladach. Katalog `reports/omni-five-2026-12-20/` zawiera generator, indeksy źródłowe, `mapping.json` w kolejności wejść, klientów, `audit.py` i `summary.json`. Pod `4060/` i `ada/` są pliki `flash.csv` i `flashstats.log` oraz katalogi serii z `identity.json`, `trace.jsonl` i `samples.gpu`. Dla `again` i `replay` dołączamy `shapes.jsonl`. Katalog `flash/` zawiera samodzielny kod eksperymentu. Kolejne kolumny próbek to zajętość w MiB, wykorzystanie GPU w procentach, zegary SM i pamięci w MHz, temperatura w °C i limit mocy w W.

- URI `hf://buckets/itsoltech/basal-rs/measurements/omni-five-2026-12-20/224bf5b4f1e5ef75dff17839656c968f94b0130d48c77ddd75689e336683b83e/measurement-data.tar.gz`
- SHA-256 `224bf5b4f1e5ef75dff17839656c968f94b0130d48c77ddd75689e336683b83e`

Po pobraniu z kontem i anonimowo sprawdziliśmy sumę archiwum, wszystkie 99 wpisów `SHA256SUMS` i zgodność odtworzonego podsumowania. Generator z anonimowego pobrania odtworzył także plik 311 wejść o SHA-256 `27e07b3fbd512ba9c2ad48fdb04564423991ab66fb58aea9b5b26c7d2e1aa09a`. Sprawdziliśmy też zgodność plików `biz.jsonl` i `official.jsonl` oraz mapowania 330 głównych przypadków. Skrypt `official.py` weryfikuje sumy źródeł z API Sejmu.

Uruchom w katalogu repozytorium z historią Git zawierającą `6dd4b90f`, Pythonem 3.11+, `tokenizers==0.23.3` i narzędziem `hf`. Ustaw `NANO` i `MINI` na katalogi modeli.

```bash
set -eu
key=omni-five-2026-12-20
sha=224bf5b4f1e5ef75dff17839656c968f94b0130d48c77ddd75689e336683b83e
dir=$(mktemp -d)
uri="hf://buckets/itsoltech/basal-rs/measurements/$key/$sha/measurement-data.tar.gz"
hf buckets cp "$uri" "$dir/data.tar.gz"
(
  cd "$dir"
  echo "$sha  data.tar.gz" | sha256sum -c -
  tar -xzf data.tar.gz
  sha256sum -c SHA256SUMS
)
data="$dir/reports/$key"
python3 -I "$data/audit.py" "$data" > "$dir/check.json"
cmp "$data/summary.json" "$dir/check.json"
python3 "$data/generate.py" "$NANO/tokenizer.json" "$dir/cases.jsonl"
python3 "$data/business.py" > "$dir/biz.jsonl"
python3 "$data/official.py" > "$dir/official.jsonl"
(
  cd "$dir"
  sha256sum -c - <<'SUMS'
27e07b3fbd512ba9c2ad48fdb04564423991ab66fb58aea9b5b26c7d2e1aa09a  cases.jsonl
ffa9d67cad2cb2cab501dc438f0544bb7666926b40b12aa816e18fab67b08329  biz.jsonl
a966de5eaf07fa816fca7cce4c97e48c36dc6c7a8ed5f7a2fc7cdb33324f3ab8  official.jsonl
SUMS
)
```

### Ponowienie pomiarów

Dla każdej rewizji Rust w odpowiednim drzewie źródeł z CUDA 12.9.1 wykonaj poniższe polecenia. Na obu GPU użyliśmy tych samych binarek. Ustaw `MODEL` na `$NANO` albo `$MINI`, `LOOPBACK` na lokalny adres pętli zwrotnej i `PORT` na wolny port. Udostępnij jedną kartę o indeksie NVML 0.

```bash
BASAL_GIT_SHA="$(git rev-parse HEAD)"
export BASAL_GIT_SHA
export CUDA_COMPUTE_CAP=89 CUDA_COMPUTE_CAPS=89 CARGO_BUILD_JOBS=1
cargo build --locked --release --features basal-cli/cuda -p basal-cli
strip -o "$dir/basal" target/release/basal
"$dir/basal" serve --model "$MODEL" --addr "$LOOPBACK:$PORT" --orders 1 --strict-calibration
```

Seria `base` i kontrola `again` używają powyższego polecenia z v4, a `trial` z v5. Dla `replay` użyj v5 i konfiguracji YAML poniżej. Warianty z YAML uruchom przez `"$dir/basal" serve --addr "$LOOPBACK:$PORT" --config model.yml`. W przypadku serii `w0`, `w1` i `w6` wybierz v4 i zastąp linię `recheck` polem `batch_window_ms` o wartości odpowiednio 0, 1 lub 6. Wstaw ścieżkę do właściwego modelu.

```yaml
models:
  - path: KATALOG_MODELU
    orders: "1"
    strict_calibration: true
    recheck: {threshold: 0.90, margin: 0.01}
```

Dla Basala 3.0.7 ustaw `variant` na `efficient` lub `fp`.

```bash
case "${variant:?}" in
  efficient) opts=(--mode eager --dtype bfloat16 --table-offload on --eager-forward basal
                   --eager-attn "sliding=efficient,full=efficient") ;;
  fp) opts=(--mode eager --dtype float32 --table-offload on --eager-forward basal --deterministic) ;;
esac
python3 -m basal.server --model "$MODEL" --name "${MODEL##*/}" --device cuda \
  --host "$LOOPBACK" --port "$PORT" --orders 1 --context-overflow refuse "${opts[@]}"
```

W osobnej powłoce ustaw te same wartości `dir`, `data`, `LOOPBACK` i `PORT` oraz `label` zgodnie z nazwą katalogu serii, np. `nano-trial`. Dla `efficient` na RTX 4060 użyj `client4.py`. Klient wypisuje różnice długości dla indeksów 256–258 zgodnie z opisem wejść. Plik wynikowy musi być nowy. Do próbkowania użyliśmy `nvidia-smi --query-gpu=memory.used,utilization.gpu,clocks.sm,clocks.mem,temperature.gpu,power.limit --format=csv,noheader,nounits -i 0 -lms 100`.

```bash
export LOOPBACK PORT
cd "$dir"
case "${label:?}" in
  *-again) client=control.py ;;
  *-base|*-w[016]) client=client2.py ;;
  *-efficient) client=client2.py
    if [ "${card:?4060 or ada}" = 4060 ]; then client=client4.py; fi ;;
  *) client=client4.py ;;
esac
python3 "$data/$client" "$label" "$label.jsonl"
case "$label" in
  *-again|*-replay) python3 "$data/shapes.py" "$label" "$label.shapes" ;;
esac
```

Do pomiaru samej uwagi użyj osobnego procesu na wolnej karcie SM89 z CUDA 12.9.1 i biblioteką cuBLAS. Każde wywołanie wypisuje nagłówek CSV.

```bash
nvcc -arch=sm_89 -O3 -std=c++17 -Xptxas=-v "$data/flash/bench.cu" -lcublas -o "$dir/flashbench"
for h in 1 2; do
  for k in 2048 8192 32768 65536 131072; do
    "$dir/flashbench" "$h" "$k" 4
  done
done > "$dir/flash.csv" 2> "$dir/flashstats.log"
```
