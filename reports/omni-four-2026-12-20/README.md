# Omni v4 na dwóch kartach Ada od 64 do 131 072 tokenów

20 grudnia 2026 r. Porównaliśmy automatyczną konfigurację tekstowego Nano i Mini z szybkimi trybami [Basala 3.0.7 Remka Kinasa](https://github.com/rkinas/basal/tree/f871378959c4dbe8c72fdc4af035fcb4ed73fafc). **Przy 131 072 tokenach Rust miał najkrótszy czas we wszystkich czterech porównaniach.** Przy 65 536 na RTX 6000 Ada prowadził upstream z SDPA efficient. Dla każdej długiej sekwencji mamy jeden pomiar na wariant.

| Model i GPU | Rust 65 536 | Najlepszy upstream 65 536 | Rust 131 072 | Najlepszy upstream 131 072 |
|---|---:|---:|---:|---:|
| Nano, RTX 4060 | 13,22 s | 16,06 s | 41,64 s | 88,33 s |
| Mini, RTX 4060 | 28,38 s | HTTP 503 | 83,32 s | HTTP 503 |
| Nano, RTX 6000 Ada | 5,02 s | 3,76 s | 15,27 s | 18,84 s |
| Mini, RTX 6000 Ada | 10,35 s | 8,04 s | 30,03 s | 33,70 s |

W tabeli porównujemy Rust po zmianach z najszybszym zmierzonym wariantem upstreamu na tej samej karcie. Wszystkie udane czasy upstreamu w tej tabeli pochodzą z `efficient`. Na RTX 4060 dla Mini sprawdziliśmy długie wejścia w trybie int8. Upstream nie obsługuje tego formatu wag w trybie eager. Na RTX 6000 Ada dla Mini przy 131 072 tokenach krótszemu czasowi w Rust towarzyszył większy pobór energii, 8,19 zamiast 7,75 kJ na żądanie.

## Wpływ dwóch zmian w Rust

| GPU i model | 256 wcześniej | 256 teraz | Najlepszy upstream | VRAM wcześniej | VRAM teraz | Zmiana |
|---|---:|---:|---:|---:|---:|---:|
| 4060 Nano | 33,43 ms | 32,27 ms | 31,13 ms | 5190 MiB | 5158 MiB | −32 MiB |
| 4060 Mini | 80,88 ms | 79,74 ms | 74,33 ms | 7494 MiB | 7398 MiB | −96 MiB |
| 6000 Nano | 15,24 ms | 15,25 ms | 17,04 ms | 6824 MiB | 6858 MiB | +34 MiB |
| 6000 Mini | 27,02 ms | 27,21 ms | 24,70 ms | 11 624 MiB | 11 528 MiB | −96 MiB |

Przy 256 tokenach na RTX 4060 zmniejszyliśmy różnicę do upstreamu, lecz nadal wynosi ona 1,14 ms dla Nano i 5,41 ms dla Mini. Przy 257 tokenach Mini na tej karcie potrzebuje 83,84 ms wobec 135,99 ms w szybszej z dwóch prób int8 upstreamu. Na RTX 6000 Ada przy 256 tokenach obie mediany Rust nieznacznie wzrosły. Pamięć w tabeli to maksymalna próbka **całego przebiegu**, łącznie z długimi wejściami. W Mini spadła o 96 MiB na obu GPU. W Nano na większej karcie wzrosła o 34 MiB.

Przy 16 klientach na RTX 4060 Mini obsłużył 36,08 żądania/s wobec 14,94 w najlepszym zmierzonym trybie upstreamu. Dla Nano było to 102,20 wobec 105,48. Na RTX 6000 Ada Nano osiągnął 238,49 wobec 270,90, a Mini 113,31 wobec 108,92. W porównaniu z wersją bazową przepustowość Rust przy 16 klientach wzrosła dla obu modeli na RTX 4060 i spadła dla obu na RTX 6000 Ada.

W pomiarze samego pakowania kluczy wszystkie 48 układów na każdej karcie dały identyczne bity. Stosunek czasu starego kernela do nowego wyniósł od 2,84 do 9,11 na RTX 4060 (mediana 6,74) i od 1,47 do 6,11 na RTX 6000 Ada (mediana 4,48). Wyniki pojedynczej operacji nie przekładają się proporcjonalnie na czas HTTP.

W `pack.csv` zapisaliśmy rozmiar partii (1, 4, 16), długość (64, 128, 192, 256), wymiar głowy (256, 512), liczbę głów K/V (1, 2), liczbę różnych 32-bitowych słów i oba czasy w µs. Dla ośmiu głów zapytań i syntetycznych danych BF16 mierzyliśmy zdarzeniami CUDA po rozgrzewce medianę siedmiu serii po 20 wywołań, przeliczoną na jedno wywołanie.

### Co zmieniło się w obliczeniach i pamięci

- Dla krótkich wejść nowy kernel przepisuje klucze z BF16 do FP32 kaflami 32 × 32. Sąsiednie wątki odczytują sąsiednie cechy i zapisują sąsiednie pozycje. Zmiana dotyczy dopełnionych długości 64, 128, 192 i 256. Powyżej 256 obowiązuje poprzedni wybór kernela.
- Globalny bufor K/V rezerwuje początkowo miejsce na najwyżej 32 768 tokenów. Dopiero po przekroczeniu tej granicy silnik powiększa kolejno K i V do długości dokumentu. Dla dłuższych dokumentów kopiuje też końcówkę okna przesuwnego, aby zwolnić pamięć pozostałych pozycji. Końcowy rozmiar globalnych K/V i arytmetyka uwagi pozostają takie same. Szacunek planera nadal jest zachowawczy.
- Zachowujemy [profil v4](../omni-auto-2026-12-20/README.md). Obie zmiany są w tej samej binarce. Dla krótkich żądań nie zachodzi wzrost bufora, a samo pakowanie mierzymy również osobno. Wynik całej serii obejmuje wpływ obu zmian i zachowanie alokatora.

### Ograniczenia i nieudane próby

- **FAIL.** W upstreamie na RTX 4060 Nano fast zwrócił HTTP 503 przy 65 536 i 131 072 tokenach. Mini int8 zwrócił ten sam status przy 32 768, 65 536 i 131 072 tokenach. W logach CUDA dla Nano nie powiodły się alokacje 576 i 448 MiB, dla Mini 288, 64 i 256 MiB. Kolejne długości rosły w tym samym procesie. Błędy są w śladach i w pliku `failures.json`. Pomijamy je w statystykach udanych odpowiedzi.
- **GAP.** Na RTX 4060 NVML zwracał `NOT_SUPPORTED` dla energii. Nie zastępujemy pomiaru iloczynem limitu mocy i czasu. Licznik RTX 6000 Ada obejmuje całą kartę. Na czas sesji zatrzymywaliśmy bezczynną usługę. W dwóch próbkach po zakończeniu pomiarów procesu obserwator widział jeszcze Pythona, ale nie potwierdził już jego katalogu roboczego. Sprawdzaliśmy procesy GPU, z przerwą w obserwacji podczas restartu lokalnego środowiska. Po obu sesjach zweryfikowaliśmy stan pierwotnej usługi i pustą kolejkę.
- **Przerwana seria.** Pierwszy proces upstream Mini int8 na RTX 4060 działał równocześnie z kompilacją. Pod presją pamięci zrestartowało się lokalne środowisko robocze. W archiwum zachowujemy ukończone fazy jako `4060/mini-i8`, w tym jedną odpowiedź dla 8192 tokenów. Wszystkie tabele pomijają tę serię. Po restarcie nie łączyliśmy kompilacji z lokalnymi pomiarami. Krótkie i długie wejścia Mini zmierzyliśmy w oddzielnych procesach. Pierwsza sesja na RTX 6000 Ada trwała dalej.
- **SIGNAL.** Dla obu modeli na RTX 6000 Ada w trybie fast z tabelami na GPU czas przy 65 536 tokenach był wyższy niż przy 131 072. [Kod upstreamu](https://github.com/rkinas/basal/blob/f871378959c4dbe8c72fdc4af035fcb4ed73fafc/basal/engine.py#L4513-L4537) może po błędzie alokacji ponowić obliczenia we fragmentach i obniżyć próg dla następnych żądań. Logi nie pozwalają stwierdzić, czy to wyjaśnia te konkretne czasy.
- Jedna obserwacja na długi dokument nie wystarcza do ustalenia stabilnej przewagi. W każdej z czterech par przy 131 072 tokenach czas wersji po zmianach był nieco wyższy. Nawet przy 30 obserwacjach dla krótkich wejść próba obejmuje tylko trzy teksty. Próbki VRAM mogą ominąć chwilowy szczyt. Nie mierzą pamięci zarezerwowanej przez pojedynczą operację.

## Co porównujemy

Na każdej karcie uruchamialiśmy po jednym modelu naraz. Porównujemy czas uzyskania decyzji od rozgrzanego serwera przy `orders=1`, bez `recheck` i bez skracania kontekstu. Każdy wariant działał w osobnym procesie. Dwa serwery mogły inaczej grupować te same żądania. Nazwy serii w tabelach odpowiadają katalogom w archiwum.

| Seria | Implementacja i ustawienia |
|---|---|
| `base` | basal-rs przed zmianami, automatyczny profil Omni v4 |
| `trial` | basal-rs po zmianach, ten sam profil i ustawienia |
| `fast` | RTX 4060, Nano, upstream fast BF16, tabele na hoście, `--merge on` |
| `again`, `resume` | RTX 4060, Mini, upstream int8 W8A16, tabele na hoście, `--merge on`. Osobne procesy dla krótkich i długich żądań |
| `off` | RTX 6000 Ada, upstream fast BF16, tabele na GPU, `--merge on` |
| `auto`, `regular` | Kontrola dla krótkich wejść z `--merge auto`. Te same wagi i położenie tabel co w fast, off lub int8. `regular` oznacza int8 |
| `efficient` | Obie karty dla Nano, RTX 6000 Ada dla Mini, upstream eager BF16, tabele na hoście, SDPA efficient dla obu typów warstw |
| `fp` | RTX 6000 Ada, upstream eager FP32, tabele na hoście, tryb deterministyczny. Odniesienie do porównania decyzji |

Na obu kartach basal-rs umieszcza tabele na hoście. Nano ma wagi BF16. Mini na RTX 4060 używa W8A16 z osobną kalibracją, a na RTX 6000 Ada gęstych wag BF16. Wybór wynika z [ustawień domyślnych](../../docs/EDGE.md#profil-dla-długich-dokumentów). W upstreamie `--merge on` łączy projekcje QKV i gate/up. Dla fast na SM89 automatyczny wybór uwagi Gemmy prowadzi do wariantu math. Porównanie dotyczy całych konfiguracji serwera. Nie wyczerpuje kombinacji parametrów i wersji bibliotek.

### Wejścia i jakość

- Indeksy 0–255 pochodzą z [MASSIVE PL](../../examples/optimize-massive-pl/README.md). Użyliśmy [znanej już próby](../omni-long-v2-2026-12-20/README.md#dane-i-ograniczenia) z pytaniem o kalendarz, w tym 64 wypowiedzi celowo wybranych blisko progów. Nie należy przenosić częstości błędów w tej grupie na typowy ruch.
- Indeksy 256–258 oraz 311–313 to krótkie angielskie polecenia. Indeksy 259–290 to polskie raporty syntetyczne. Do 4097 tokenów zmienialiśmy położenie polecenia między początkiem, środkiem a końcem raportu. Przy 65 536 tokenach polecenie zmiany terminu jest w środku, a przy 131 072 polecenie wysłania wiadomości na końcu. Długość obejmuje całe pytanie z opcjami.
- Indeksy 291–310 to 20 fragmentów o długości od 361 do 3279 tokenów z 14 publicznych plików dokumentacji basal-rs z rewizji `6dd4b90f`. Dla dziesięciu głównym tematem są zadania wsadowe w tle. Pozostałe obejmują m.in. grupowanie zapytań online. Etykiety i zakresy wierszy ustaliliśmy przed pomiarem. To mała próba jednego rodzaju dokumentów. Najdłuższe wejścia są syntetyczne.
- Przyjmujemy, że automatyzacja akceptuje odpowiedź z `confidence >= 0.90`. FP32 pozwala sprawdzić, czy inna konfiguracja zmienia decyzję lub przekroczenie progu. Trafność oceniamy niezależnie według etykiet.

Źródłem polskich poleceń jest [MASSIVE 1.1](https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz) © Amazon.com Inc. or its affiliates, [FitzGerald i in.](https://arxiv.org/abs/2204.08582), oparte na [SLURP, Bastianelli i in.](https://aclanthology.org/2020.emnlp-main.588/). Dobór próby i przypisanie do dwóch klas pochodzą z basal-rs. Dane i adaptacja na licencji [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Zobacz [NOTICE](../../examples/optimize-massive-pl/NOTICE.md).

## Czas długich dokumentów i pamięć

Sekundy od wysłania żądania do odebrania całej odpowiedzi HTTP. Jedno żądanie na długość i wariant. Kolumna VRAM pokazuje najwyższą próbkę całej karty w danej serii w MiB. Zawiera też rozgrzewkę i ruch z krótkimi tekstami. Kreska oznacza brak pomiaru, a 503 to kod błędu HTTP.

| Karta i seria | 8192 | 16 384 | 32 768 | 65 536 | 131 072 | VRAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4060 nano-base | 0,839 | 2,017 | 5,455 | 13,200 | 41,363 | 5190 |
| 4060 nano-trial | 0,826 | 2,010 | 5,492 | 13,223 | 41,642 | 5158 |
| 4060 nano-fast | 3,772 | 15,860 | 15,889 | 503 | 503 | 7886 |
| 4060 nano-efficient | 0,812 | 1,811 | 4,535 | 16,059 | 88,328 | 7866 |
| 4060 mini-base | 2,189 | 4,943 | 12,242 | 28,454 | 83,115 | 7494 |
| 4060 mini-trial | 2,187 | 4,939 | 12,187 | 28,379 | 83,324 | 7398 |
| 4060 mini-resume | 7,236 | 9,215 | 503 | 503 | 503 | 7874 |
| 6000 nano-base | 0,422 | 0,976 | 2,450 | 4,930 | 14,765 | 6824 |
| 6000 nano-trial | 0,420 | 0,994 | 2,453 | 5,021 | 15,275 | 6858 |
| 6000 nano-off | 0,804 | 3,290 | 16,839 | 102,696 | 62,922 | 48354 |
| 6000 nano-efficient | 0,230 | 0,470 | 1,197 | 3,760 | 18,838 | 17772 |
| 6000 nano-fp | 0,774 | 1,698 | 3,962 | 10,412 | 32,750 | 18068 |
| 6000 mini-base | 0,803 | 1,798 | 4,671 | 10,002 | 29,644 | 11624 |
| 6000 mini-trial | 0,807 | 1,756 | 4,677 | 10,347 | 30,033 | 11528 |
| 6000 mini-off | 1,602 | 6,092 | 29,335 | 173,889 | 99,078 | 48446 |
| 6000 mini-efficient | 0,547 | 1,173 | 2,832 | 8,041 | 33,696 | 29890 |
| 6000 mini-fp | 2,251 | 4,743 | 10,474 | 25,276 | 68,998 | 47816 |

## Granica 256 tokenów

Mediany czasu HTTP w ms. W kolumnie 64 brakuje pierwszej serii na RTX 6000 Ada, w kolumnach 255–257 pomijamy referencję FP32 bez powtórzeń. Dla 255, 256 i 257 tokenów wykonaliśmy po 30 żądań w przeplatanej kolejności, z trzema tekstami na długość. Dla 64 tokenów było 15 żądań z trzema tekstami. Pozostałe kolumny obejmują po trzy żądania. W pierwszej próbie uzyskaliśmy 68 zamiast 64 tokenów. Dodatkowe 4 tokeny wynikały z różnicy między szablonem tokenizera a promptem serwera. We wszystkich kolumnach podajemy długości potwierdzone przez serwer.

| Karta i seria | 64 | 68 | 128 | 255 | 256 | 257 | 512 | 513 | 1024 | 4096 | 4097 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4060 nano-base | 22,41 | 26,04 | 24,99 | 33,90 | 33,43 | 37,88 | 50,04 | 55,63 | 90,53 | 394,63 | 385,26 |
| 4060 nano-trial | 22,13 | 25,12 | 24,62 | 32,58 | 32,27 | 37,82 | 51,14 | 55,72 | 90,35 | 392,59 | 383,50 |
| 4060 nano-fast | 31,47 | 31,04 | 30,98 | 31,33 | 31,13 | 49,78 | 50,06 | 110,55 | 111,18 | 921,57 | 952,25 |
| 4060 nano-auto | 31,71 | 30,98 | 30,86 | 31,43 | 31,17 | 50,35 | 49,68 | 110,25 | 111,01 | 920,94 | 949,36 |
| 4060 nano-efficient | 37,82 | 38,42 | 38,69 | 38,94 | 37,53 | 37,94 | 47,88 | 52,96 | 90,24 | 601,53 | 382,58 |
| 4060 mini-base | 37,34 | 52,74 | 51,02 | 80,76 | 80,88 | 83,54 | 123,40 | 133,58 | 237,29 | 1015,77 | 1042,59 |
| 4060 mini-trial | 37,02 | 51,38 | 51,04 | 80,27 | 79,74 | 83,84 | 123,68 | 133,03 | 239,04 | 1014,93 | 1044,31 |
| 4060 mini-again | 73,95 | 73,66 | 74,90 | 74,23 | 74,33 | 135,99 | 136,37 | 294,20 | 294,27 | 2058,31 | 2113,81 |
| 4060 mini-resume | 74,44 | — | — | — | — | — | — | — | — | — | — |
| 4060 mini-regular | 75,95 | 76,47 | 75,91 | 76,71 | 76,36 | 137,13 | 136,52 | 295,59 | 295,04 | 2058,40 | 2111,81 |
| 6000 nano-base | — | 13,24 | 12,61 | 15,45 | 15,24 | 16,51 | 21,36 | 23,23 | 35,48 | 129,83 | 207,48 |
| 6000 nano-trial | 11,31 | 13,45 | 12,62 | 15,52 | 15,25 | 16,60 | 21,56 | 23,40 | 34,97 | 132,43 | 211,38 |
| 6000 nano-off | — | 16,42 | 15,50 | 17,27 | 17,23 | 18,06 | 21,26 | 23,27 | 32,76 | 230,88 | 347,77 |
| 6000 nano-auto | 15,83 | 16,26 | 15,49 | 17,03 | 17,04 | 17,69 | 21,37 | 23,35 | 32,39 | 229,68 | 346,91 |
| 6000 nano-efficient | 48,22 | 33,21 | 32,87 | 32,77 | 32,32 | 32,94 | 33,96 | 35,12 | 39,30 | 154,24 | 124,28 |
| 6000 nano-fp | — | 39,20 | 39,68 | — | — | — | 48,40 | 57,63 | 90,07 | 436,23 | 393,49 |
| 6000 mini-base | — | 22,71 | 22,01 | 27,36 | 27,02 | 30,60 | 39,39 | 45,29 | 70,74 | 288,83 | 352,57 |
| 6000 mini-trial | 20,41 | 23,12 | 22,04 | 27,41 | 27,21 | 31,04 | 39,52 | 45,65 | 73,78 | 299,41 | 386,24 |
| 6000 mini-off | — | 22,09 | 20,82 | 25,06 | 24,70 | 27,33 | 36,72 | 47,98 | 78,45 | 494,59 | 702,35 |
| 6000 mini-auto | 23,37 | 25,09 | 23,77 | 28,08 | 27,95 | 30,83 | 40,54 | 49,30 | 78,23 | 493,21 | 710,84 |
| 6000 mini-efficient | 37,29 | 45,00 | 42,79 | 40,07 | 39,17 | 39,71 | 42,91 | 47,20 | 71,64 | 343,89 | 289,89 |
| 6000 mini-fp | — | 54,09 | 57,08 | — | — | — | 143,39 | 153,80 | 269,39 | 1234,71 | 1123,63 |

## Krótki ruch równoległy

Każda seria obejmuje te same 128 poleceń, po równo na klienta. Klienci startują razem, następne żądanie wysyłają po odpowiedzi. Każde żądanie korzysta z osobnego połączenia. Opóźnienia HTTP w ms liczymy po jego nawiązaniu, przepustowość z całego czasu fazy. P50 jest medianą, p95 i p99 to wartości z pozycji ⌈p × N⌉. Przy 128 odpowiedziach p99 to druga najwolniejsza obserwacja. W kolumnach zgodności podajemy liczbę różnych klas i różnic przy progu 90% względem pojedynczych odpowiedzi FP32 tego samego modelu. Energia w J na odpowiedź pochodzi z licznika całej karty, bez odejmowania poboru w spoczynku.

| Karta i seria | Klienci | Żąd./s | p50 | p95 | p99 | J/odp. | Klasa Δ | Próg Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4060 nano-base | 1 | 39,60 | 25,0 | 25,5 | 25,8 | — | 0 | 1 |
| 4060 nano-base | 4 | 72,12 | 54,5 | 55,5 | 68,3 | — | 0 | 0 |
| 4060 nano-base | 8 | 89,13 | 88,7 | 90,0 | 90,5 | — | 1 | 0 |
| 4060 nano-base | 16 | 97,54 | 162,4 | 164,0 | 164,5 | — | 0 | 0 |
| 4060 nano-trial | 1 | 40,07 | 24,7 | 25,3 | 25,5 | — | 0 | 1 |
| 4060 nano-trial | 4 | 74,60 | 52,5 | 53,4 | 88,1 | — | 0 | 0 |
| 4060 nano-trial | 8 | 93,40 | 84,7 | 86,2 | 86,6 | — | 1 | 0 |
| 4060 nano-trial | 16 | 102,20 | 154,6 | 158,0 | 158,5 | — | 0 | 0 |
| 4060 nano-fast | 1 | 32,07 | 30,9 | 31,8 | 31,9 | — | 1 | 0 |
| 4060 nano-fast | 4 | 42,56 | 92,9 | 93,6 | 117,1 | — | 0 | 0 |
| 4060 nano-fast | 8 | 47,86 | 166,2 | 167,9 | 172,7 | — | 0 | 0 |
| 4060 nano-fast | 16 | 43,27 | 333,2 | 446,2 | 500,1 | — | 0 | 0 |
| 4060 nano-auto | 1 | 31,92 | 31,0 | 32,0 | 32,5 | — | 0 | 1 |
| 4060 nano-auto | 4 | 42,46 | 93,2 | 93,7 | 116,8 | — | 0 | 0 |
| 4060 nano-auto | 8 | 36,19 | 248,6 | 250,2 | 256,7 | — | 1 | 0 |
| 4060 nano-auto | 16 | 45,74 | 333,3 | 425,5 | 446,7 | — | 1 | 0 |
| 4060 nano-efficient | 1 | 25,11 | 39,0 | 46,4 | 49,0 | — | 0 | 1 |
| 4060 nano-efficient | 4 | 54,29 | 76,6 | 83,2 | 86,6 | — | 1 | 1 |
| 4060 nano-efficient | 8 | 94,91 | 85,4 | 94,9 | 95,6 | — | 1 | 0 |
| 4060 nano-efficient | 16 | 105,48 | 150,1 | 157,3 | 158,2 | — | 0 | 0 |
| 4060 mini-base | 1 | 19,44 | 51,2 | 51,7 | 51,9 | — | 0 | 0 |
| 4060 mini-base | 4 | 31,57 | 124,7 | 128,1 | 213,4 | — | 0 | 1 |
| 4060 mini-base | 8 | 34,25 | 232,5 | 235,8 | 236,3 | — | 0 | 0 |
| 4060 mini-base | 16 | 35,31 | 451,8 | 454,8 | 455,2 | — | 0 | 1 |
| 4060 mini-trial | 1 | 19,65 | 50,6 | 51,2 | 51,4 | — | 0 | 0 |
| 4060 mini-trial | 4 | 32,17 | 123,2 | 126,4 | 145,3 | — | 0 | 1 |
| 4060 mini-trial | 8 | 35,06 | 228,2 | 229,7 | 230,2 | — | 0 | 0 |
| 4060 mini-trial | 16 | 36,08 | 441,6 | 445,1 | 445,5 | — | 0 | 1 |
| 4060 mini-again | 1 | 13,49 | 73,8 | 74,9 | 75,0 | — | 0 | 1 |
| 4060 mini-again | 4 | 15,44 | 258,4 | 260,0 | 269,3 | — | 0 | 1 |
| 4060 mini-again | 8 | 12,06 | 750,5 | 752,8 | 755,9 | — | 0 | 1 |
| 4060 mini-again | 16 | 14,33 | 1003,6 | 1502,5 | 1504,3 | — | 0 | 1 |
| 4060 mini-regular | 1 | 13,11 | 76,0 | 76,9 | 77,0 | — | 0 | 0 |
| 4060 mini-regular | 4 | 15,30 | 260,6 | 261,6 | 276,1 | — | 0 | 0 |
| 4060 mini-regular | 8 | 15,55 | 503,7 | 578,3 | 713,7 | — | 0 | 1 |
| 4060 mini-regular | 16 | 14,94 | 1008,8 | 1390,4 | 1514,5 | — | 0 | 1 |
| 6000 nano-base | 1 | 79,30 | 12,4 | 12,7 | 12,8 | 2,758 | 0 | 0 |
| 6000 nano-base | 4 | 157,32 | 23,9 | 25,1 | 32,1 | 1,235 | 0 | 1 |
| 6000 nano-base | 8 | 215,73 | 34,2 | 36,5 | 38,0 | 0,948 | 1 | 0 |
| 6000 nano-base | 16 | 239,62 | 63,8 | 73,8 | 76,6 | 0,760 | 0 | 1 |
| 6000 nano-trial | 1 | 78,13 | 12,6 | 12,9 | 12,9 | 2,727 | 0 | 0 |
| 6000 nano-trial | 4 | 159,65 | 23,6 | 25,1 | 32,3 | 1,332 | 0 | 1 |
| 6000 nano-trial | 8 | 219,58 | 33,5 | 35,5 | 36,1 | 0,981 | 1 | 0 |
| 6000 nano-trial | 16 | 238,49 | 62,8 | 68,0 | 71,7 | 0,956 | 1 | 0 |
| 6000 nano-off | 1 | 64,25 | 15,3 | 15,8 | 15,9 | 3,313 | 0 | 1 |
| 6000 nano-off | 4 | 159,00 | 24,1 | 25,9 | 38,4 | 1,625 | 0 | 0 |
| 6000 nano-off | 8 | 202,16 | 39,1 | 42,4 | 51,5 | 1,407 | 0 | 1 |
| 6000 nano-off | 16 | 262,03 | 54,6 | 82,5 | 85,4 | 0,957 | 1 | 0 |
| 6000 nano-auto | 1 | 64,31 | 15,3 | 15,8 | 16,2 | 3,298 | 0 | 0 |
| 6000 nano-auto | 4 | 157,58 | 24,1 | 25,6 | 40,3 | 1,630 | 0 | 0 |
| 6000 nano-auto | 8 | 195,78 | 40,7 | 42,9 | 57,8 | 1,384 | 1 | 0 |
| 6000 nano-auto | 16 | 270,90 | 52,2 | 71,0 | 92,8 | 0,969 | 0 | 0 |
| 6000 nano-efficient | 1 | 30,46 | 31,9 | 37,0 | 38,0 | 5,075 | 0 | 1 |
| 6000 nano-efficient | 4 | 54,30 | 72,2 | 77,6 | 92,5 | 2,783 | 0 | 2 |
| 6000 nano-efficient | 8 | 86,70 | 89,5 | 97,0 | 112,9 | 1,860 | 0 | 0 |
| 6000 nano-efficient | 16 | 131,78 | 114,9 | 120,9 | 157,9 | 1,118 | 0 | 0 |
| 6000 mini-base | 1 | 45,13 | 21,9 | 22,1 | 22,2 | 5,662 | 0 | 0 |
| 6000 mini-base | 4 | 92,19 | 41,7 | 43,3 | 56,2 | 2,583 | 0 | 0 |
| 6000 mini-base | 8 | 108,03 | 68,1 | 96,4 | 101,3 | 2,264 | 0 | 0 |
| 6000 mini-base | 16 | 116,26 | 133,8 | 153,9 | 160,1 | 2,126 | 0 | 1 |
| 6000 mini-trial | 1 | 45,33 | 21,8 | 22,1 | 22,2 | 5,868 | 0 | 0 |
| 6000 mini-trial | 4 | 90,27 | 42,5 | 44,2 | 57,0 | 2,598 | 0 | 0 |
| 6000 mini-trial | 8 | 110,02 | 68,8 | 85,0 | 99,7 | 2,338 | 0 | 0 |
| 6000 mini-trial | 16 | 113,31 | 137,2 | 144,2 | 146,4 | 2,192 | 0 | 0 |
| 6000 mini-off | 1 | 49,21 | 20,1 | 20,4 | 21,4 | 5,863 | 0 | 0 |
| 6000 mini-off | 4 | 84,13 | 46,4 | 47,2 | 62,3 | 3,174 | 0 | 0 |
| 6000 mini-off | 8 | 104,60 | 74,3 | 77,1 | 97,4 | 2,553 | 0 | 0 |
| 6000 mini-off | 16 | 108,92 | 142,2 | 152,8 | 166,5 | 2,646 | 0 | 0 |
| 6000 mini-auto | 1 | 42,26 | 23,4 | 24,0 | 24,2 | 6,259 | 0 | 0 |
| 6000 mini-auto | 4 | 85,30 | 46,1 | 47,1 | 58,1 | 3,174 | 0 | 0 |
| 6000 mini-auto | 8 | 96,33 | 82,6 | 88,8 | 98,4 | 2,980 | 0 | 0 |
| 6000 mini-auto | 16 | 100,97 | 151,1 | 158,9 | 195,0 | 2,677 | 0 | 1 |
| 6000 mini-efficient | 1 | 25,70 | 37,8 | 44,0 | 45,0 | 7,641 | 0 | 0 |
| 6000 mini-efficient | 4 | 45,10 | 87,0 | 96,8 | 100,0 | 4,675 | 0 | 0 |
| 6000 mini-efficient | 8 | 57,45 | 143,3 | 147,8 | 158,1 | 3,238 | 0 | 0 |
| 6000 mini-efficient | 16 | 88,84 | 175,4 | 182,5 | 185,0 | 2,449 | 0 | 1 |

## Jakość klasyfikacji

Liczba trafień według etykiet w pojedynczych żądaniach. Pierwsze 192 przykłady to próba ogólna MASSIVE PL, następne 64 to trudniejsze przypadki. Dla dokumentacji używamy osobnego pytania o Batch API. Ostatnie kolumny dotyczą wszystkich 256 poleceń MASSIVE PL. Δ oznacza różnicę względem FP32, a błędne ≥90% to błędne klasyfikacje z wysoką pewnością. Średnia i maksymalna różnica bezwzględna dotyczą prawdopodobieństwa klasy kalendarza w punktach procentowych.

| Karta i seria | Ogólne /192 | Trudne /64 | Dokumenty /20 | Błędne ≥90% | Klasa Δ | Próg Δ | Śr. Δp | Maks. Δp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4060 nano-base | 178 | 46 | 18 | 7 | 3 | 5 | 0,241 | 2,356 |
| 4060 nano-trial | 178 | 46 | 18 | 7 | 3 | 5 | 0,241 | 2,356 |
| 4060 nano-fast | 179 | 47 | 18 | 7 | 3 | 4 | 0,237 | 2,613 |
| 4060 nano-auto | 178 | 46 | 18 | 6 | 3 | 4 | 0,214 | 1,862 |
| 4060 nano-efficient | 178 | 46 | 18 | 7 | 3 | 4 | 0,223 | 2,148 |
| 4060 mini-base | 171 | 49 | 19 | 8 | 1 | 2 | 0,240 | 2,425 |
| 4060 mini-trial | 171 | 49 | 19 | 8 | 1 | 2 | 0,240 | 2,425 |
| 4060 mini-again | 171 | 49 | 19 | 8 | 1 | 3 | 0,268 | 2,966 |
| 4060 mini-regular | 171 | 49 | 19 | 8 | 1 | 3 | 0,273 | 2,805 |
| 6000 nano-base | 178 | 48 | 18 | 7 | 1 | 4 | 0,221 | 2,996 |
| 6000 nano-trial | 178 | 48 | 18 | 7 | 1 | 4 | 0,221 | 2,996 |
| 6000 nano-off | 178 | 45 | 18 | 7 | 4 | 1 | 0,247 | 2,208 |
| 6000 nano-auto | 178 | 48 | 18 | 7 | 1 | 5 | 0,209 | 2,808 |
| 6000 nano-efficient | 178 | 48 | 18 | 7 | 1 | 4 | 0,213 | 2,585 |
| 6000 nano-fp | 178 | 49 | 18 | 7 | 0 | 0 | 0,000 | 0,000 |
| 6000 mini-base | 171 | 48 | 19 | 7 | 2 | 2 | 0,183 | 2,489 |
| 6000 mini-trial | 171 | 48 | 19 | 7 | 2 | 2 | 0,183 | 2,489 |
| 6000 mini-off | 171 | 48 | 19 | 7 | 2 | 0 | 0,192 | 3,112 |
| 6000 mini-auto | 171 | 48 | 19 | 8 | 0 | 2 | 0,173 | 2,350 |
| 6000 mini-efficient | 171 | 48 | 19 | 7 | 2 | 2 | 0,171 | 2,013 |
| 6000 mini-fp | 171 | 48 | 19 | 7 | 0 | 0 | 0,000 | 0,000 |

## Zgodność wersji Rust

Porównanie po odczytaniu liczb z JSON. Dla serii pojedynczych liczymy każde żądanie wraz z powtórzeniami, bez rozgrzewki i faz obciążeniowych. Przy równoległości pokazujemy liczbę różnic z 128 odpowiedzi dla każdego poziomu. Skład i kolejność partii mogą się wtedy zmieniać. Nie porównujemy bitów wewnętrznych tensorów.

| Karta i seria | Pojedyncze | Różne bity lub klasa | C1 | C4 | C8 | C16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4060 nano-trial | 416 | 0 | 0 | 6 | 0 | 0 |
| 4060 mini-trial | 416 | 0 | 0 | 6 | 0 | 0 |
| 6000 nano-trial | 401 | 0 | 0 | 2 | 0 | 128 |
| 6000 mini-trial | 401 | 0 | 0 | 0 | 32 | 128 |

## Dokumentacja i długie raporty względem FP32

W każdej części podajemy liczbę poprawnych odpowiedzi według etykiety, różnice klasy i kwalifikacji przy 90% względem FP32 oraz maksymalne odchylenie prawdopodobieństwa pierwszej klasy w punktach procentowych. Raporty obejmują po jednym wejściu od 8192 do 131 072 tokenów.

| Karta i seria | Dokumentacja /20 | Klasa Δ | Próg Δ | Maks. Δp | Raporty /5 | Klasa Δ | Próg Δ | Maks. Δp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4060 nano-trial | 18 | 0 | 0 | 1,055 | 5 | 0 | 0 | 0,366 |
| 4060 mini-trial | 19 | 0 | 0 | 0,880 | 5 | 0 | 0 | 0,161 |
| 6000 nano-trial | 18 | 0 | 0 | 1,933 | 5 | 0 | 0 | 0,466 |
| 6000 nano-fp | 18 | 0 | 0 | 0,000 | 5 | 0 | 0 | 0,000 |
| 6000 mini-trial | 19 | 0 | 0 | 0,510 | 5 | 0 | 0 | 0,047 |
| 6000 mini-fp | 19 | 0 | 0 | 0,000 | 5 | 0 | 0 | 0,000 |

## Kontrola granicy bufora na RTX 4060

W osobnych procesach odwróciliśmy kolejność uruchamiania wersji Rust. Najpierw mierzyliśmy wersję po zmianach (post), potem poprzednią (prior). Powtórzyliśmy po 30 żądań dla 255, 256 i 257 tokenów. Do raportu z 32 768 tokenami dodaliśmy lub usunęliśmy jeden znak wypunktowania, zachowując polecenie na początku. Przy 32 769 tokenach po powiększeniu bufora zostaje do przetworzenia jedna pozycja. W tabeli krótkie czasy są w ms, a długie w sekundach. Ostatnia kolumna to najwyższa zajętość w MiB w tej serii, próbkowana co 20 ms.

| Seria | 255 | 256 | 257 | 32 767 | 32 768 | 32 769 | VRAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| nano-prior | 33,53 | 33,29 | 37,55 | 5,489 | 5,493 | 5,461 | 4902 |
| nano-post | 32,54 | 32,36 | 37,69 | 5,469 | 5,477 | 5,490 | 4870 |
| mini-prior | 80,65 | 80,71 | 83,00 | 12,182 | 12,157 | 12,057 | 6022 |
| mini-post | 79,46 | 79,13 | 83,00 | 12,157 | 12,140 | 12,103 | 5990 |

W obu powtórzeniach przy 256 tokenach na RTX 4060 mediana po zmianach była niższa. Przy 32 769 tokenach czas nieznacznie wzrósł dla obu modeli. W tej krótszej serii najwyższa zaobserwowana zajętość pamięci spadła o 32 MiB w obu przypadkach.

## Energia długich żądań na RTX 6000 Ada

Kilodżule na żądanie z różnicy odczytów NVML dla całej fazy. Każda faza obejmuje jedno żądanie, łącznie z połączeniem i odczytaniem JSON. Na RTX 4060 licznik nie był dostępny.

| Seria | 8192 | 16 384 | 32 768 | 65 536 | 131 072 |
| --- | ---: | ---: | ---: | ---: | ---: |
| nano-base | 0,100 | 0,167 | 0,500 | 1,114 | 3,685 |
| nano-trial | 0,072 | 0,203 | 0,510 | 1,207 | 3,880 |
| nano-off | 0,227 | 0,941 | 4,805 | 29,669 | 17,929 |
| nano-efficient | 0,066 | 0,102 | 0,317 | 1,006 | 4,400 |
| nano-fp | 0,221 | 0,478 | 1,136 | 3,050 | 9,692 |
| mini-base | 0,180 | 0,410 | 1,168 | 2,538 | 8,010 |
| mini-trial | 0,190 | 0,406 | 1,172 | 2,662 | 8,190 |
| mini-off | 0,463 | 1,748 | 8,447 | 50,480 | 28,305 |
| mini-efficient | 0,139 | 0,345 | 0,772 | 2,060 | 7,748 |
| mini-fp | 0,672 | 1,383 | 3,091 | 7,457 | 20,479 |

## Jak czytać różnice jakości

Na dokumentacji i pięciu długich raportach wybór klasy oraz kwalifikacja przy progu pokrywały się z FP32 we wszystkich czterech konfiguracjach Rust po zmianach. To 100 porównań z **25 różnymi wejściami**. Każda konfiguracja trafiła 5/5 etykiet długich raportów. W dokumentacji Nano trafił 18/20, Mini 19/20. Oba modele, także w FP32, błędnie rozpoznały fragment o kliencie (indeks 294) jako Batch API. Nano przypisał tej odpowiedzi ponad 93% pewności. Przy indeksie 302 Nano nie rozpoznał z kolei opisu zadań wsadowych w SDK.

Na próbie ogólnej MASSIVE PL we wszystkich czterech konfiguracjach wybory klas pokrywały się z FP32. W grupie 64 celowo wybranych poleceń różnice klas i progu 90% wyniosły odpowiednio 3 i 3 dla Nano oraz 1 i 2 dla Mini na RTX 4060. Na RTX 6000 Ada było to 1 i 4 dla Nano oraz 2 i 2 dla Mini. Przy indeksie 197 Mini W8A16 wybrał kalendarz z pewnością 90,21%, a FP32 z 89,76%. Obie odpowiedzi są błędne. Tylko pierwsza trafiłaby do automatyzacji. Tę różnicę widać też w wersji bazowej.

Porównanie obu wersji Rust dało **1634/1634** zgodnych odpowiedzi w głównych seriach sekwencyjnych, **186/186** w kontroli granicy bufora i **512/512** przy jednym kliencie w pomiarze przepustowości. Sprawdziliśmy klasę oraz bity prawdopodobieństwa pierwszej klasy i pewności po odczytaniu JSON. Pełnego porównania wyjść wewnętrznych modelu nie wykonywaliśmy.

Przy większej równoległości każda zaobserwowana różnica liczbowa między wersjami Rust dotyczyła żądania z inną liczbą zapytań w partii według nagłówka `x-basal-batch-requests`. Ten nagłówek nie określa pełnego składu partii. Na RTX 6000 Ada przy 16 klientach wystąpiła jedna różnica klasy Nano (indeks 97, z kalendarza na inny temat, partie 16 i 10). Na tej samej karcie zmieniła się też kwalifikacja Nano dla indeksu 119 (90,06% → 89,94%) i Mini dla 122 (90,23% → 89,45%). Powtarzalność progu przy zmiennym ruchu pozostaje ograniczona.

## Środowisko i odtworzenie

Linux x86_64, obie karty SM89. RTX 4060 8 GB ze sterownikiem 615.78.08 i PyTorch 2.11.0+cu128. RTX 6000 Ada 48 GB ze sterownikiem 580.159.03 i PyTorch 2.11.0+cu130. Użyliśmy [Basala 3.0.7 Remka Kinasa](https://github.com/rkinas/basal/tree/f871378959c4dbe8c72fdc4af035fcb4ed73fafc) i modeli [Nano](https://huggingface.co/Remek/basal-omni-2.0-nano/tree/bac6fe4106361459088a42e6038106f6993b9802) oraz [Mini](https://huggingface.co/Remek/basal-omni-2.0-mini/tree/b536a8ad60f8dde12560378b4f36042197387012). Identyfikatory modeli to odpowiednio `18f97d9eafc3a988` i `8b4095db2abedf10`.

| Wersja Rust | Commit | SHA-256 po `strip` |
|---|---|---|
| base | [6dd4b90f](https://github.com/itsoltech/basal-rs/tree/6dd4b90fd7a6ef4d449712753e82305c268f2aaa) | `40e42d2335a50c10b5229bb273a68dd105cfb05c86bf4844d8fbfb8d52480147` |
| trial | [9099f2ad](https://github.com/itsoltech/basal-rs/tree/9099f2adda84b4ce0944dcbc92f76c5d607ac4d3) | `91ed2dc759a2e6a4443fef7a08ae2fa4532f33a37c56291c65f0e64f80e96e40` |

### Dane i sprawdzenie wyników

Archiwum zawiera wybrane pola odpowiedzi, bez treści żądań. Katalog `reports/omni-four-2026-12-20/` zawiera generator, indeksy źródłowe, `mapping.json` w kolejności wejść, klientów, `audit.py` i `summary.json`. Pod `4060/` i `ada/` są pliki `pack.csv` oraz katalogi serii z `identity.json`, `trace.jsonl` i `samples.gpu`. Kolejne kolumny próbek to zajętość w MiB, wykorzystanie GPU w procentach, zegary SM i pamięci w MHz, temperatura w °C i limit mocy w W.

- URI `hf://buckets/itsoltech/basal-rs/measurements/omni-four-2026-12-20/1de90c6ec31cccca9a3a9ba742f0efe2bbf44dac6a83dd2aeffa514b4bcd0336/measurement-data.tar.gz`
- SHA-256 `1de90c6ec31cccca9a3a9ba742f0efe2bbf44dac6a83dd2aeffa514b4bcd0336`

Po pobraniu z kontem i anonimowo sprawdziliśmy sumę archiwum, wszystkie 94 wpisów `SHA256SUMS` i zgodność odtworzonego podsumowania. Generator z anonimowego pobrania odtworzył także plik 311 wejść o SHA-256 `27e07b3fbd512ba9c2ad48fdb04564423991ab66fb58aea9b5b26c7d2e1aa09a`. Dodatkowe przypadki tworzą klienci.

Uruchom w katalogu repozytorium z historią Git zawierającą `6dd4b90f`, Pythonem 3.11+, `tokenizers==0.23.3` i narzędziem `hf`. Ustaw `NANO` i `MINI` na katalogi modeli.

```bash
set -eu
key=omni-four-2026-12-20
sha=1de90c6ec31cccca9a3a9ba742f0efe2bbf44dac6a83dd2aeffa514b4bcd0336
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
python3 "$data/audit.py" "$data" > "$dir/check.json"
cmp "$data/summary.json" "$dir/check.json"
python3 "$data/generate.py" "$NANO/tokenizer.json" "$dir/cases.jsonl"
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

Serwer upstream uruchom w środowisku Basal 3.0.7, ustawiając zmienną `variant` i tablicę Bash `opts` dla wybranego wariantu. Dla kontroli `auto` i `regular` zamień `--merge on` na `--merge auto`.

```bash
case "${variant:?}" in
  fast) opts=(--mode fast --dtype bfloat16 --table-offload on --merge on) ;;
  off) opts=(--mode fast --dtype bfloat16 --table-offload off --merge on) ;;
  int8) opts=(--mode int8 --dtype bfloat16 --table-offload on --merge on --quant-load cpu) ;;
  efficient) opts=(--mode eager --dtype bfloat16 --table-offload on --eager-forward basal
                   --eager-attn "sliding=efficient,full=efficient") ;;
  fp) opts=(--mode eager --dtype float32 --table-offload on --eager-forward basal --deterministic) ;;
esac
python3 -m basal.server --model "$MODEL" --name "${MODEL##*/}" --device cuda \
  --host "$LOOPBACK" --port "$PORT" --orders 1 --context-overflow refuse "${opts[@]}"
```

W osobnej powłoce ustaw te same zmienne oraz `label` zgodnie z tabelami, np. `nano-trial`. Dla pierwszej sesji na RTX 6000 Ada (`base`, `off`, `fp`) użyj `client.py`. Dla kontroli granicy bufora (`prior`, `post`) użyj `boundary.py`. Pozostałe pomiary wykonaj przez `client2.py`. Każdy klient najpierw wysyła siedem żądań rozgrzewki. Czas HTTP mierzy od rozpoczęcia wysyłania do odczytu całej odpowiedzi, przed dekodowaniem JSON. Do próbkowania karty podczas pracy klienta użyliśmy `nvidia-smi --query-gpu=memory.used,utilization.gpu,clocks.sm,clocks.mem,temperature.gpu,power.limit --format=csv,noheader,nounits -i 0 -lms 100`. Dla kontroli granicy bufora zmień interwał na 20 ms.

```bash
export LOOPBACK PORT
cd "$dir"
python3 "$data/client2.py" "${label:?}" "$label.jsonl"
```

Aby zmierzyć samo pakowanie, w drzewie `9099f2ad` skompiluj `pack.cu` z dołączonymi kernelami basal-rs i uruchom na wolnej karcie.

```bash
nvcc -arch=sm_89 -O3 -std=c++17 -Icrates/basal-gpu/src "$data/pack.cu" -o "$dir/pack"
"$dir/pack" > "$dir/pack.csv"
```
