# Kaskada Mini → Edge → Max → człowiek i warianty CUDA

12 grudnia 2026 r. Sprawdziliśmy, ile kosztuje kierowanie trudniejszych
polskich poleceń do kolejnych modeli i czy rzeczywisty serwer odtwarza
takie decyzje. Osobno zmierzyliśmy warianty wykonania Cortex na SM89.

- **SIGNAL dla doboru progów.** Przy celu 5% błędów reguła maksimum
  pomyliła się 14 razy na 1263 odłożone pytania. Jej średni czas
  obliczony z osobnych odczytów wynosił 16,88 ms wobec 64,25 ms
  i 9 błędów dla samego Max. Wszystkie pytania zakończyły się na Mini
  lub Edge. Nie potwierdziliśmy równoważności jakości z Max.
- **PASS dla działania kaskady, GAP dla czasu obsługi.** Serwer
  odtworzył 144/144 decyzji w sześciu profilach. Przy dobranych progach
  mediana wyniosła 7,87 ms, ale p95 aż 1028,81 ms. Oba modele Cortex
  pobierały część wag z pamięci operacyjnej podczas żądania.
- **Progi pozostają eksperymentalne.** Przy celu 1% reguła maksimum
  odroczyła 83 pytania. Na pozostałych 1180 nie popełniła błędu.
  Przy umownej karze jednej sekundy za odroczenie średni koszt wyniósł
  99,72 ms na pytanie. Nie zmieniamy domyślnych ustawień.
- **SIGNAL dla trzystopniowego FP8 na SM89.** Na czterech wejściach
  Max obsłużył o 17,1% więcej żądań na sekundę przy jednym kliencie
  i o 16,3% przy czterech. Wspólny odczyt logitów i graf CUDA nie dały
  podobnego zysku. Zmiany GPU pozostały na lokalnych gałęziach.

## Dane i warunki doświadczenia

Z MASSIVE 1.1 wybraliśmy 2526 nowych polskich poleceń z dziesięciu intencji.
Zachowaliśmy pytanie, opisy i kolejność opcji z
[poprzedniej próby](../cortex-routing-2026-12-12/README.md).
Wykluczyliśmy 300 ID tej próby i 200 ID wcześniejszego pomiaru MTEB.
Każdy przykład miał trzy zgodne oceny intencji. Liczebność klas wynosiła
od 131 do 322. Pytanie jest jedno, bez historii innych decyzji.

Wybór i podział zakończyliśmy przed inferencją. W każdej części znalazły się
1263 polecenia i 450 grup. Osobno w każdej intencji łączyliśmy m.in. pokrewne
parafrazy, identyczne szablony PL lub EN i teksty o podobieństwie
`SequenceMatcher` co najmniej 0,89. Zbalansowaliśmy liczby grup i przykładów
między częściami w obrębie każdej klasy. Przecięcie grup, ID i szablonów
między częściami jest puste. Pozostały podobieństwa treściowe. Zbiór zawiera
1948 wypowiedzi z oryginalnego `train`, 332 z `dev` oraz 246 z `test`.
Odłożenie dotyczy wyboru progów. Nie znamy danych treningowych modeli.

### Odczyty osobnych modeli

Na współdzielonej RTX 6000 Ada Generation 48 GiB było początkowo wolne
14 246 MiB. Sterownik miał wersję 580.159.03, limit mocy wynosił 300 W.
Użyliśmy kompilacji release CUDA SM89, jednego porządku, FIFO,
`context_overflow=refuse`, bez cache prefiksów, stanu i odpowiedzi oraz
bez długiego toru. Rayon, MKL i OMP miały po cztery wątki, OpenBLAS jeden.
Kolejno uruchomiliśmy Mini, Edge i Max. Każdy po pięciu rozgrzewkach
odczytał te same żądania w kolejności pliku. Z żądaniem przekazywaliśmy
tylko `request` i nazwę modelu. Jeden klient na trwałym połączeniu HTTP/1.1
mierzył czas od wysłania `POST /v1/basal` do pełnego odczytu odpowiedzi.

| Model Remek | Rewizja | Wariant Rust |
|---|---|---|
| basal-2.0-mini | `cb81b32ce89b0b87e62fcdad28f0435e25c953f3` | `665ff7f9`, FP16 |
| basal-cortex-1.0-edge | `568140b05c78e3a6af7da278cef1ac6e8c147c1e` | `6abed2c7`, BF16, row FP8, U1 fused |
| basal-cortex-1.0-max | `bfe9c840488f5faba16757440012a66891a6959e` | `8880e472`, BF16, row FP8, tabela osadzeń w RAM |

Mini korzystał z `nvidia-rtx-6000-ada-generation--basal-1.5-mini--f16--cublaslt120901.json`
w `crates/basal-cli/gemm-tables/`. Oba Cortex miały `--gemm-table none`.
Silnik zgłaszał ograniczenia weryfikacji kalibracji dla tych konfiguracji.
Użyliśmy dostępnych temperatur. Nie zakładamy certyfikowanej pewności modeli.

### Reguły i koszt

[Narzędzie porównawcze](../../tools/perf/compare-policies.md) wybiera progi
tylko na `fit`. Każdy model otrzymuje to samo pierwotne pytanie, więc
dla pojedynczego pytania można odtworzyć ścieżkę z trzech osobnych odpowiedzi.
Przyjmujemy decyzję, jeśli miara osiąga próg. Po trzeciej odmowie sprawę
przekazujemy człowiekowi. Badamy maksimum prawdopodobieństwa, różnicę
dwóch największych prawdopodobieństw oraz jeden minus entropia rozkładu
znormalizowana przez logarytm liczby opcji. Natywny profil `review` v1
obsługuje maksimum. Dwie pozostałe reguły oceniliśmy offline.

Główny wariant to maksimum z celem 5% błędów automatycznych i umowną karą
1000 ms na sprawę wymagającą oceny człowieka. Dla każdej miary bierzemy
po dziewięć statystyk pozycyjnych na poziom i dodajemy próg 1, pomijając
powtórzenia. Wśród dopuszczalnych kombinacji wybieramy najmniejszy koszt,
następnie mniej wywołań, a na końcu leksykograficznie mniejsze progi.
Dokładne progi są w `quality/comparison.json`. Nie zmienialiśmy ich po
ocenie na odłożonych grupach.

Czas modeli jest sumą czasów wybranych odczytów, łącznie z transportem
każdego osobno. Koszt dodaje karę za ocenę człowieka. Obie średnie dzielą
sumy przez wszystkie pytania. Błąd dzielimy tylko przez liczbę decyzji
automatycznych. Nie przypisujemy człowiekowi żadnej domyślnej trafności.
Symulacja pomija kolejki, narzut koordynacji i zmianę obciążenia modeli.

## Wyniki na odłożonych grupach

Pierwsze trzy wiersze oznaczają bezwarunkowe użycie jednego modelu.
W kolejnych cel był ograniczeniem podczas doboru na 1263 przykładach
`fit`. Wyniki dotyczą innych 1263 przykładów. Liczby pod nazwami modeli
oznaczają decyzje automatyczne zakończone na danym poziomie.
Czas i koszt podajemy w ms na pytanie.

| Reguła | Cel | Mini | Edge | Max | Człowiek | Błędy automatyczne | Odsetek | Czas modeli | Koszt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Mini | — | 1263 | 0 | 0 | 0 | 65/1263 | 5,15% | 7,62 | 7,62 |
| Edge | — | 0 | 1263 | 0 | 0 | 10/1263 | 0,79% | 75,20 | 75,20 |
| Max | — | 0 | 0 | 1263 | 0 | 9/1263 | 0,71% | 64,25 | 64,25 |
| Maksimum | 5% | 1122 | 141 | 0 | 0 | 14/1263 | 1,11% | 16,88 | 16,88 |
| Margines | 5% | 1117 | 146 | 0 | 0 | 13/1263 | 1,03% | 17,12 | 17,12 |
| Entropia | 5% | 1121 | 141 | 1 | 0 | 40/1263 | 3,17% | 17,50 | 17,50 |
| Maksimum | 1% | 946 | 229 | 5 | 83 | 0/1180 | 0% | 34,01 | 99,72 |
| Margines | 1% | 948 | 225 | 4 | 86 | 0/1177 | 0% | 34,11 | 102,20 |
| Entropia | 1% | 944 | 227 | 5 | 87 | 1/1176 | 0,09% | 34,53 | 103,42 |

Przy celu 10% maksimum i entropia dały wynik identyczny jak zawsze Mini.
Margines przesłał do Edge pięć pytań i miał 61 błędów (4,83%) przy 7,94 ms.
Mediany z 2526 pojedynczych odczytów wyniosły 7,60 ms dla Mini, 74,74 ms
dla Edge i 61,85 ms dla Max. Na tym sprzęcie i przy tej długości pytań
Edge był wolniejszy od Max. Nazwa poziomu nie określa jego kosztu.

### Wybór progów i działanie głównej reguły

| Miara, cel 5% | Próg Mini | Próg Edge | Próg Max | Błędy na fit | Błędy na holdout |
|---|---:|---:|---:|---:|---:|
| Maksimum | 0,680839 | 0,434319 | 0,412203 | 35/1263 | 14/1263 |
| Margines | 0,505526 | 0,021412 | 0,036706 | 30/1263 | 13/1263 |
| Entropia | 0,560720 | 0,528283 | 0,454283 | 45/1263 | 40/1263 |

W tabeli zaokrąglono progi. Dla maksimum na `fit` Mini przyjął 1106 pytań,
Edge pozostałe 157. Na `holdout` Mini popełnił 5 błędów, Edge 9. Max nie
otrzymał żadnego pytania w obu częściach. Próg Max wynika z rozstrzygnięcia
remisów i nie został oceniony w tej ścieżce. Wariant z celem 1% sięgał
do Max 88 razy na `holdout`. Przyjął tam 5 odpowiedzi i odroczył 83.
Łącznie z umowną karą kosztował więcej niż bezwarunkowe użycie Max.

Sprawdziliśmy osobno wybór maksimum dla celu 5% przez
[`fit-cascade.py`](../../tools/perf/fit-cascade.md). Progi, podział na
poziomy, błędy, odroczenia i sumy czasów w obu częściach były takie same.

### Zależność kosztu od liczby błędów i odroczeń

W osobnym przekroju minimalizujemy błąd na `fit` dla ograniczonego
średniego kosztu. Kara nadal wynosi 1000 ms. Widać, ile zyskuje
automatyzacja i kiedy dodatkowe odroczenia przestają obniżać obserwowany
błąd. Ograniczenie na `fit` nie zapewnia dotrzymania budżetu na nowych danych.

| Budżet na fit w ms | Koszt na holdout w ms | Czas modeli w ms | Błędy | Do oceny |
|---:|---:|---:|---:|---:|
| 10 | 7,62 | 7,62 | 65/1263 | 0 |
| 25 | 16,88 | 16,88 | 14/1263 | 0 |
| 50 lub 100 | 44,22 | 44,22 | 10/1263 | 0 |
| 250 | 156,12 | 62,69 | 0/1145 | 118 |
| 500 | 329,51 | 73,77 | 0/940 | 323 |

Dla maksimum i celu 5% zmiana kary między 0, 100, 1000 i 10 000 ms
nie zmieniła wyniku na odłożonych pytaniach. Plik `comparison.json`
zawiera też ograniczenia udziału człowieka i osobne polityki każdego
modelu z możliwością odroczenia.

### Ryzyko i przenoszenie progów

W głównym wariancie błędy wystąpiły w 13 z 450 grup. Po pominięciu jednej
grupy odsetek błędów wynosił od 0,95% do 1,18% (błąd standardowy metodą
jackknife 0,33 pkt proc.). Dodatkowo wykonaliśmy 10 000 losowań ze
zwracaniem po 450 całych grup, z tymi samymi wierszami dla kaskady i Max.
Wybraliśmy percentyle 2,5 i 97,5 rozkładu wyników.

| Miara | Wynik | Zakres opisowy |
|---|---:|---:|
| Błąd kaskady | 1,11% | 0,54–1,85% |
| Błąd Max | 0,71% | 0,25–1,33% |
| Różnica błędu kaskada minus Max | +0,40 pkt proc. | −0,19 do +1,02 pkt proc. |
| Czas modeli względem Max | 26,27% | 21,97–31,70% |

Zakres różnicy obejmuje zero i wzrost błędu o ponad 1 pkt proc.
Nie potwierdza równoważności. Różnica jednej pomyłki między marginesem
i maksimum też nie rozstrzyga o przewadze. Wyniki są warunkowe względem
wybranych progów, ręcznego doboru, grupowania i jednego pomiaru czasu.
Brak błędów wśród 1180 przyjęć nie oznacza zerowego ryzyka.

Dodatkowe porównanie po obejrzeniu wyników (`cross.json`) pokazuje wpływ
doboru danych. Progi 5% ze starszej próby 300 poleceń dały 61/1263 błędów
na nowych grupach i 9/151 na starszych. Nowe progi dały odpowiednio
14/1263 i 5/151. Przykładowe progi 0,92 / 0,90 / 0,90 na nowych danych
dały 1/1213 błędów, 50 odroczeń i średnio 61,26 ms pracy modeli.
Żadne z tych porównań nie certyfikuje ryzyka ruchu produkcyjnego.

## Rzeczywista kaskada w jednym procesie

**Konfiguracja eksperymentalna.** Rewizja `42140c4e` rozwija scalenie
[PR #33](https://github.com/itsoltech/basal-rs/pull/33) (`ee01f8f4`).
Mini, Edge i Max działały jednocześnie na tej samej RTX 6000 Ada.
Wariant włącza row FP8 dla Cortex i U1 fused dla Edge, bez tych opcji
dla Mini. Dla obu Cortex trzyma w RAM tabele osadzeń i gęste MLP
z 48 warstw, w tym kody i skale FP8. Do GPU wysyła potrzebne wiersze
osadzeń i wagi gęstych MLP podczas obliczeń. U1 pozostaje na GPU.
Ustawienia to `BASAL_CORTEX_HOST_EMBED=1`, `BASAL_GEMMA_FP8=row`,
`BASAL_U1_GEMM=fused` oraz `gemma_host_layers: 48` dla każdego Cortex.
Nie są to możliwości wydanej wersji klienta ani standardowej konfiguracji
serwera z PR #33. Nie zmienialiśmy ustawień procesów innych użytkowników.

Wzięliśmy pierwsze 24 pytania z odłożonej części po posortowaniu według
SHA-256 pełnego ID. Wyboru dokonaliśmy przed analizą odpowiedzi.
Jeden klient HTTP wysłał dwa żądania rozgrzewkowe i 24 mierzone na każdą
trasę. Pomiar obejmuje pełną odpowiedź `/v1/basal`. Wyłączyliśmy cache.
Zachowaliśmy jeden porządek, FIFO i odmowę skracania kontekstu.
Serwer miał limit 8 jednoczesnych żądań, w tym najwyżej 4 kaskady.
Termin kaskady wynosił 60 s, każdego poziomu 25 s.
Próg 1 nadal przyjmuje pewność dokładnie 1. Raportujemy faktyczne ścieżki.

| Trasa | Progi Mini / Edge / Max | Koniec Mini / Edge / Max / człowiek | Mediana ms | Średnia ms | p95 ms | Żądania/s |
|---|---|---|---:|---:|---:|---:|
| Mini | — | — | 7,80 | 7,92 | 8,73 | 124,34 |
| Edge | — | — | 1014,82 | 1074,61 | 1733,62 | 0,93 |
| Max | — | — | 1515,51 | 1576,10 | 2241,03 | 0,63 |
| early | 0,001 / 0,001 / 0,001 | 24 / 0 / 0 / 0 | 7,72 | 7,76 | 8,24 | 126,80 |
| mid | 1 / 0,001 / 0,001 | 0 / 24 / 0 / 0 | 1024,53 | 1084,13 | 1746,60 | 0,92 |
| last | 1 / 1 / 0,001 | 0 / 0 / 24 / 0 | 2549,85 | 2669,81 | 3994,90 | 0,37 |
| human | 1 / 1 / 1 | 0 / 0 / 0 / 24 | 2549,33 | 2669,18 | 3996,53 | 0,37 |
| fixed | 0,92 / 0,90 / 0,90 | 9 / 13 / 0 / 2 | 1023,77 | 861,89 | 2543,05 | 1,16 |
| fit | maksimum, cel 5% | 22 / 2 / 0 / 0 | 7,87 | 123,42 | 1028,81 | 8,09 |

Wariant `fit` korzystał z pełnej precyzji progów z `comparison.json`.
Czas kończy się na odpowiedzi serwera, także gdy jest potrzebna decyzja
człowieka. Przy 24 obserwacjach p95 to drugi najdłuższy czas.
Dwa przejścia do Edge wystarczyły, żeby p95 przekroczyło sekundę.

**PASS dla odtworzenia ścieżek.** Rozkłady, wybory i liczby tokenów
72 bezpośrednich odpowiedzi zgadzały się z osobnymi odczytami modeli.
Wszystkie 144 odpowiedzi kaskady zgadzały się też z odtworzeniem poziomu
i decyzji o automatyzacji. Obejmuje to przejście przez wszystkie trzy
modele i odroczenie. To kontrola działania na wybranych pytaniach.
Nie wykorzystaliśmy tych 24 przykładów jako nowej próby jakości.

**GAP dla opóźnień.** Start trwał 59,4 s. Podczas pomiaru największe
próbki co 100 ms wyniosły 12 308 MiB VRAM oraz 19 904 MiB RSS procesu.
Na tych samych 24 wejściach osobne procesy bez przenoszenia MLP do RAM
miały mediany 7,65 ms, 69,91 ms i 59,81 ms odpowiednio dla Mini, Edge
i Max. Zmieszczenie trzech modeli na karcie kosztem transferów wag
znacznie wydłużyło obliczenia Cortex. Nie można stosować sum z symulacji
jako prognozy czasu takiego serwera. Mała próba nie wystarcza do
określenia gwarantowanego p95.

Nie badaliśmy utraty urządzenia ani błędów kopiowania. W prototypie
pozostają wątpliwości dotyczące czasu życia tymczasowej tabeli w RAM
przy asynchronicznym transferze oraz obsługi podwójnego błędu kopiowania
skal FP8 i synchronizacji strumienia. Nie włączamy tej konfiguracji
do standardowego serwera.

## Cortex na CUDA

Porównaliśmy eksperymentalne kompilacje lokalne. Eksporty korzystały
z `--upstream --orders 1 --batching tree --dtype bf16 --gemm-table none`.
Zmiany GPU nie są częścią PR kalibracji. W archiwum pozostawiliśmy
sumy SHA-256 binariów i eksporty. Do samodzielnej odbudowy eksperymentów
potrzebne byłyby również ich lokalne rewizje. Referencje FP32 pochodzą
z [upstream 3.0.5](../upstream-305-2026-12-12/README.md), rewizja
`88d44344`, katalogi `refs/edge-stream` oraz `refs/cortex-wide`.

### Edge i kafel 128 × 128

Dla projekcji gate/up U1 fused na SM89 o N = 15 360 i K = 3840
porównaliśmy `33635f3d` (A, 64 × 128) z `23e90707` (B, 128 × 128
dla M od 65 do 128 i od 193 do 256). B zachowuje dla M od 129 do 192
kafel A. Używa ośmiu warpów i 40 KiB pamięci współdzielonej na blok.
Oba warianty mają włączone row FP8 i U1 fused. Wersja B dała te same bajty
`bench.jsonl` i `systemone.jsonl` co A w poprzednim archiwum. Zgodność
wyboru z FP32 na identycznych tokenach wyniosła 4/4 i 2/2. Największa
różnica logitu w `bench` wyniosła 1,163657, a TV 0,018431.

Uruchomiliśmy `bench-requests --batching tree --reps 32` w kolejności
A1, B1, B2, A2. Każdy z czterech przypadków miał jedną rozgrzewkę
w każdym procesie, co dało 64 mierzone odczyty na wariant. Zapisane
wyniki rozgrzewek i liczby tokenów były zgodne. Wszystkie czasy są w ms.
Mediany i p95 liczymy po połączeniu obu serii, p95 to obserwacja
o numerze zaokrąglonym w górę z 0,95 × N.

| Wejście | Tokeny | Mediana A | Mediana B | p95 A | p95 B |
|---|---:|---:|---:|---:|---:|
| dept | 104 | 38,704 | 38,621 | 38,880 | 38,713 |
| received | 91 | 38,115 | 38,051 | 38,302 | 38,124 |
| multi | 104 + 91 | 76,833 | 76,686 | 77,220 | 76,827 |
| massive-pl-test-9632 | 251 | 59,056 | 58,092 | 61,372 | 59,057 |

Dla 251 tokenów mediana spadła o 1,63%. Serie A miały osobno 58,46
i 60,64 ms, a B 57,70 i 58,47 ms. Zmiana jest mniejsza niż rozstęp
median A. Na krótszych wejściach różnica była mniejsza niż 0,3%.

### Pomiar HTTP wariantów GPU

W każdym procesie najpierw jeden klient (C1), potem czterech (C4).
Każdy klient po dwóch cyklach rozgrzewki wykonał osiem mierzonych cykli
po cztery przypadki z tabeli. Kolejność przesunięto o indeks klienta.
Każdy wariant ma dwie serie, łącznie 64 żądania C1 i 256 C4.
Przepustowość liczymy z sumy żądań podzielonej przez sumę czasów
ściennych. Czas procesora na żądanie obejmuje cały proces.
Próbkowanie NVML co 100 ms podczas pracy nie obejmuje ładowania
i może pominąć krótkie szczyty.

| Edge | Żądania/s | Serie osobno | Mediana | p95 | p95 multi | CPU/żądanie | VRAM MiB |
|---|---:|---|---:|---:|---:|---:|---:|
| A C1 | 18,674 | 18,578 / 18,772 | 47,44 | 78,68 | 78,88 | 52,97 | 12 734 |
| B C1 | 18,756 | 18,709 / 18,804 | 47,24 | 78,76 | 78,90 | 52,81 | 12 734 |
| A C4 | 18,812 | 18,770 / 18,853 | 212,42 | 236,74 | 251,81 | 53,44 | 12 734 |
| B C4 | 18,986 | 18,978 / 18,995 | 209,71 | 249,20 | 250,28 | 53,01 | 12 734 |

Kolejność była taka sama jak w `bench-requests`. Dla wszystkich 640
żądań sprawdziliśmy rozkłady, wybory i tokeny względem pierwszej serii.
Wyniki były zgodne. **SIGNAL** dla przepustowości (+0,4% i +0,9%).
Przy C4 p95 wzrosło o 5,3%. Nie ma podstaw do zmiany domyślnego kafla.

Pierwsza próba eksportu U1 zakończyła się przed pomiarem z powodu
niepełnej kopii wejść. Po ponownym przesłaniu zestawu rozpoczęliśmy
nową serię.

### Max, trzystopniowe FP8, wspólny odczyt i graf CUDA

Kolejność procesów to A, B, C, D, D, C, B, A. W każdym wariancie
`BASAL_GEMMA_FP8=row` i `BASAL_CORTEX_HOST_EMBED=1`. Zmiany B, C i D
ocenialiśmy oddzielnie względem A.

- **A** to `host`, rewizja `8880e472`. Tabela osadzeń znajduje się
  w RAM. Gęste MLP pozostają na GPU.
- **B** to `fp8`, rewizja `2cd88e37`. Trzy bufory pozwalają pobierać
  z wyprzedzeniem dwa kafle K przez `cp.async`. Wybór na SM89 dotyczy
  M od 65 do 256, N lub K równego 3840 i K co najmniej 128 podzielnego
  przez 64. Projekcje gate i up zachowują osobne uruchomienia.
- **C** to `group`, rewizja `f3868a78`, `BASAL_CORTEX_GROUP_READ=1`.
  Dla 2–32 odczytów po najwyżej 255 kodów łączy gotowe logity FP32
  do jednego transferu na CPU. Każdy prompt zachowuje osobne mnożenia
  macierzy i sondę decydującą o drugim przebiegu.
- **D** to `graph`, rewizja `352c2446`, `BASAL_CORTEX_GRAPH=1`.
  Graf obejmuje końcowe warstwy 36–47 (koda) i normę. Na stałym wątku
  obsługuje jedną powtarzającą się długość do 128 tokenów. Utrzymuje
  wagi, tablice RoPE i bufory o stałych adresach. Pierwsze uruchomienie
  porównuje wynik BF16 z wykonaniem dynamicznym. Kopie wejścia i wyjścia
  na GPU wliczamy do czasu. Wymaga alokacji asynchronicznych i co najmniej
  1 GiB wolnej pamięci przed przechwyceniem. Taki zapas nie wyklucza
  wyczerpania pamięci. Przeniesienie backendu może zatrzymać graf i wagi
  na pierwotnym wątku aż do jego zakończenia.

| Max | Żądania/s | Serie osobno | Mediana | p95 | p95 multi | CPU/żądanie | VRAM MiB |
|---|---:|---|---:|---:|---:|---:|---:|
| A C1 | 18,874 | 18,982 / 18,768 | 46,40 | 79,40 | 79,45 | 52,34 | 12 892 |
| B C1 | 22,097 | 22,074 / 22,121 | 41,07 | 65,99 | 66,09 | 44,69 | 12 892 |
| C C1 | 18,872 | 18,926 / 18,818 | 46,59 | 79,05 | 79,23 | 52,50 | 12 892 |
| D C1 | 18,908 | 18,849 / 18,968 | 46,62 | 79,21 | 79,43 | 52,34 | 12 928 |
| A C4 | 19,279 | 19,302 / 19,257 | 207,91 | 235,17 | 235,44 | 52,23 | 12 892 |
| B C4 | 22,426 | 22,445 / 22,407 | 178,00 | 211,41 | 212,07 | 44,88 | 12 892 |
| C C4 | 19,325 | 19,315 / 19,335 | 206,65 | 246,00 | 246,40 | 52,11 | 12 892 |
| D C4 | 19,316 | 19,323 / 19,308 | 206,77 | 235,46 | 246,46 | 52,07 | 12 928 |

**SIGNAL dla B.** Przepustowość wzrosła o 17,1% przy C1 i 16,3% przy C4.
p95 spadło odpowiednio o 16,9% i 10,1%. Dla samego `multi` przy C1
mediana spadła z 79,01 do 65,87 ms. Obie serie B były szybsze od obu
serii A. Próba obejmuje tylko cztery przypadki na jednej współdzielonej
karcie. Nie opisuje innych rozmiarów wejścia i architektur GPU.

**Brak przekonującej korzyści dla C i D.** Zmiany przepustowości
nie przekraczały 0,3%. Przy C4 oba warianty miały wyższe p95 dla
`multi`. W przypadku C rejestrowaliśmy wynik całego żądania, bez
licznika połączonych transferów. D zajął dodatkowe 36 MiB. W każdym
z dwóch procesów HTTP przechwycono długość 91. Licznik z rozgrzewką
wykazał 99 uruchomień grafu i 151 wykonań dynamicznych na proces.
Dla długości 104 i 251 graf nie był używany w tych seriach.

**Zgodność.** Rozkłady, wybory i tokeny wszystkich 1280 żądań
były zgodne z pierwszą serią A. Dla B, C i D oba pliki eksportu były
bajtowo zgodne z `max-a` z poprzedniego pomiaru. W porównaniu z FP32
upstream zgadzało się 49 porządków tokenów, 43/44 wyborów w `bench`
i 5/5 w `systemone`. Pozostała ta sama rozbieżność w `bench/40`
(Security team zamiast Priority queue). W `bench` największe różnice
wyniosły 1,485224 dla logitu i 0,151841 dla odległości całkowitej
wariacji (TV). Ten eksport uruchomił graf tylko raz dla 111 tokenów.

### Powtarzanie grafu i drugi przebieg Max

Osobny eksport obejmował osiem pytań długości 104 tokenów. Zmiany
interpunkcji dały pięć różnych wektorów logitów. Eksport wylicza wynik
surowy i obsłużoną odpowiedź. Po jednym wykonaniu dynamicznym nastąpiło
15 uruchomień grafu. Rozgrzewka trwała 9,59 ms, przechwycenie i utworzenie
instancji 2,79 ms, pierwsze uruchomienie 9,34 ms. Wynik `systemone.jsonl`
był bajtowo identyczny z bazą. Różnice logitów i TV wyniosły zero.

W diagnostyce P2 podnieśliśmy `default_exit_tau` z 0,8 do 1 w osobnej
kopii metadanych Max i użyliśmy `--no-calibration`. Wagi pozostały
bez zmian. Do ośmiu przykładów dołączyliśmy `multi` (104 + 91 tokenów).
Sam próg 1 nie wyklucza wyjścia przy pewności dokładnie 1. W procesie A
Nsight Systems zarejestrował 1440 uruchomień `gemma_scale_bf16`.
Odpowiada to 20 odczytom po 72 wykonania warstw z P2, wobec 48 bez P2.
Wszystkie trzy warianty dały bajtowo identyczny `systemone.jsonl`
jak A w tej konfiguracji. W każdym porównaniu 10 porządków i 29 logitów
nie było różnic. D wykonał 17 uruchomień grafu i 3 przebiegi dynamiczne.
Nie używamy diagnostyki z inną bramką do oceny jakości ani czasów HTTP.

### Dodatkowy pomiar FP8 na Edge

Po obejrzeniu wyników Max sprawdziliśmy też Edge, ponieważ kształty
części gęstych projekcji spełniają warunek wariantu B. Użyliśmy tych
samych binariów A i B co dla Max, w kolejności A, B, B, A.
Dla Edge wyłączyliśmy tabelę osadzeń na CPU i włączyliśmy U1 fused.
Żadna z tych wersji nie zawiera eksperymentu ze zmianą kafla U1.

| Edge FP8 | Żądania/s | Serie osobno | Mediana | p95 | p95 multi | CPU/żądanie | VRAM MiB |
|---|---:|---|---:|---:|---:|---:|---:|
| A C1 | 18,451 | 18,553 / 18,350 | 48,64 | 79,39 | 79,54 | 53,59 | 12 734 |
| B C1 | 19,966 | 20,049 / 19,885 | 45,44 | 71,61 | 71,64 | 49,53 | 12 734 |
| A C4 | 18,585 | 18,584 / 18,585 | 214,07 | 239,65 | 255,48 | 54,14 | 12 734 |
| B C4 | 20,000 | 19,970 / 20,031 | 199,38 | 232,81 | 237,03 | 50,35 | 12 734 |

**SIGNAL.** Przepustowość wzrosła o 8,2% przy C1 i 7,6% przy C4.
Rozkłady, wybory i tokeny 640 żądań zgadzały się z pierwszą serią A.
Pliki eksportu B były bajtowo zgodne z wcześniejszym `edge-a`.
Porównanie z FP32 dało ten sam wynik co dla kafla U1.
Trzystopniowy wariant FP8 dał największy powtarzalny zysk na obu modelach.
Zakres pomiarów nie wystarcza do zmiany domyślnego wykonania na wszystkich
obsługiwanych kształtach.

## Źródła i prawa do danych

[MASSIVE 1.1](https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz),
Copyright Amazon.com Inc. or its affiliates, [Jack FitzGerald i in. (2022)](https://arxiv.org/abs/2204.08582),
korzysta z tłumaczeń i lokalizacji [SLURP](https://aclanthology.org/2020.emnlp-main.588/)
(Emanuele Bastianelli, Andrea Vanzo, Paweł Świętojański, Verena Rieser, 2020).
Oba zbiory udostępniono na licencji [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Wybraliśmy podzbiór, połączyliśmy wypowiedzi w grupy, dodaliśmy identyfikatory,
podział, pytanie i polskie opisy opcji. Przypadek `massive-pl-test-9632`
pochodzi z wcześniejszej próby 300 i służy wyłącznie do pomiaru wydajności.
Przy redystrybucji zachowaj atrybucję, opis zmian, `LICENSE`, `NOTICE.md`
i `CITATION.md` z `quality/massive/`. Szczegóły zawiera `CORPUS.md`.

## Dane i odtworzenie

- URI `hf://buckets/itsoltech/basal-rs/measurements/cascade-policies-2026-12-12/fcff1498ceb24842053ca6a0a38b1532c6dd318047833095b6bea68fe2d79302/measurement-data.tar.gz`
- SHA-256 `fcff1498ceb24842053ca6a0a38b1532c6dd318047833095b6bea68fe2d79302`
- Rozmiar w bajtach wynosi 1655827. Po pobraniu z logowaniem i anonimowo
  potwierdziliśmy SHA-256 archiwum oraz wszystkie 116 sum plików w obu kopiach.

Pod `reports/cascade-policies-2026-12-12/` znajdują się trzy katalogi.

- `quality/` zawiera korpus w `massive/`, rozkłady i czasy w
  `predictions.jsonl`, liczby tokenów w `tokens.jsonl`, dobór maksimum
  w `scores.jsonl` i `fit.json`, porównanie reguł w `comparison.json`, analizę grup w `paired.py` i `paired.json`
  oraz porównanie prób w `cross.json`. SHA-256 korpusu wynosi
  `c9b4183d5c66668fbdf4aead32fd6d7f268325d53ed5e7dc303c026364366ee3`.
- `live/` zawiera po jednym pliku JSON dla modelu lub aliasu. Pole `requests`
  przechowuje identyfikatory, odczyty, czasy i liczby tokenów. Dla każdej
  kaskady można przejść po modelach w kolejności z tabeli, porównać
  `confidence` z kolejnymi `thresholds` i sprawdzić `level` oraz `automated`.
  Po ostatniej odmowie poziom nadal wynosi 3.
- `cortex/` zawiera wejścia `*-set.jsonl`, pomiary `u128-*`, `edgehttp-*`,
  `maxhttp-*`, `edgefp8-*`, eksporty `*-exp/`, porównania `*-exp.json`,
  dane powtórzeń `repeat*` i diagnostyki `p2*`, liczniki `graph-counters.json`
  i podsumowanie profilu `diag-host-summary.json`. W wynikach HTTP wiersz
  `requests` podaje indeks klienta, ID przypadku, początek względem startu
  i czas trwania w ns oraz indeks wariantu odpowiedzi. `binaries.sha256`
  identyfikuje kompilacje. Mini używał `checked`, Edge do oceny jakości
  używał `v`, Max używał `host`. Serwer trzech modeli to `live`.
  Kafle Edge 64 × 128 i 128 × 128 mają nazwy `u1` i `tile`.

Wykonaj polecenia z katalogu repozytorium. Do porównania bajtowego użyliśmy
CPythona 3.14.8. Zmiany w sumowaniu i funkcjach matematycznych mogą wpłynąć
na ostatnie cyfry. Polecenia zakładają dostępność `basal` w PATH.

```bash
set -eu
dl=$(mktemp -d)
hf=hf
if [ -x "$HOME/.local/bin/hf" ]; then hf="$HOME/.local/bin/hf"; fi
sha=fcff1498ceb24842053ca6a0a38b1532c6dd318047833095b6bea68fe2d79302
uri=hf://buckets/itsoltech/basal-rs/measurements/cascade-policies-2026-12-12
"$hf" buckets cp "$uri/$sha/measurement-data.tar.gz" "$dl/measurement-data.tar.gz"
(
  cd "$dl"
  echo "$sha  measurement-data.tar.gz" | sha256sum -c -
  tar -xzf measurement-data.tar.gz
  sha256sum -c SHA256SUMS
)
d="$dl/reports/cascade-policies-2026-12-12"
python3 tools/perf/fit-cascade.py --measurement-artifacts "$d/quality" \
  --max-error 0.05 --review-ms 1000 --out "$dl/fit.json"
cmp "$dl/fit.json" "$d/quality/fit.json"
python3 tools/perf/compare-policies.py --measurement-artifacts "$d/quality" \
  --out "$dl/comparison.json"
cmp "$dl/comparison.json" "$d/quality/comparison.json"
python3 "$d/quality/paired.py" --measurement-artifacts "$d/quality" \
  --out "$dl/paired.json"
cmp "$dl/paired.json" "$d/quality/paired.json"
basal compare --a "$d/cortex/repeat-host" --b "$d/cortex/repeat-graph" \
  --out "$dl/repeat.json"
for b in fp8 group graph; do
  cmp "$d/cortex/p2-host/systemone.jsonl" "$d/cortex/p2-$b/systemone.jsonl"
  basal compare --a "$d/cortex/p2-host" --b "$d/cortex/p2-$b" --out "$dl/p2-$b.json"
done
```

Odtworzyliśmy bajtowo `fit.json`, `comparison.json` i `paired.json` z anonimowej kopii.
Do porównań z FP32 potrzebne są dodatkowo [dane upstream 3.0.5](../upstream-305-2026-12-12/README.md).
W `basal compare` podaj jako `--a` katalog `refs/edge-stream` dla Edge
albo `refs/cortex-wide` dla Max. Jako `--b` podaj odpowiedni katalog `*-exp`.
Przy porównywaniu raportów JSON pomiń pola `a` i `b` wskazujące katalogi.
