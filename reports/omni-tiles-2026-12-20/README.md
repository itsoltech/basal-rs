# Nano Q8 Edge i Mini W8A16 na dwóch kartach Ada

20 grudnia 2026 r. Porównanie z Basalem 3.0.7 Remka Kinasa na krótkich polskich poleceniach z MASSIVE 1.1.

**Przy czterech klientach HTTP oba modele obsłużyły więcej żądań na sekundę niż upstream na obu kartach i w obu zadaniach.** Na kalendarzu przewaga Nano Q8 wyniosła 3,9% na RTX 4060 i 7,0% na RTX 6000 Ada. Dla Mini z opcjonalnym profilem `--omni-last-token` było to odpowiednio 76,0% i 7,3%. Po kolejnym starcie Mini na Adzie przewaga nad powtórzonym pomiarem upstreamu wyniosła 1,2%. Wielkość tej przewagi jest wrażliwa na warunki pomiaru.

**Dla wdrożenia** warto zacząć od automatycznego grupowania Nano Q8 i osobno sprawdzić ruch jednego klienta. Na RTX 4060 w krótkiej próbie z jednym klientem Nano Q8 stracił 4,6% względem upstreamu. W dłuższej próbie na tej karcie uzyskał o 3,8% więcej żądań/s. Przy dwóch klientach Nano Q8 obsłużył o 1,2% więcej żądań na sekundę niż upstream, a p99 wzrosło z 31,12 do 38,01 ms. Przed włączeniem profilu Mini warto sprawdzić decyzje blisko progów. W obu modelach nowa wersja Rust zachowała odpowiedzi poprzedniej, w tym różnice względem upstreamu.

## Przepustowość i opóźnienie

Każdy wiersz porównuje serwery przy tym samym obciążeniu. C1, C2, C4 i C8 to liczby równoległych klientów HTTP. Kolumny „przed” i „po” oznaczają basal-rs. Dwie kolejne kolumny ze zmianą procentową porównują nowy Rust odpowiednio ze starym Rust i z Basalem 3.0.7 Remka Kinasa. P99 obejmuje całe żądanie po stronie klienta. Dla kalendarza C4 łączymy czas i liczbę odpowiedzi z dwóch faz, a p99 liczymy ze wszystkich ich czasów odpowiedzi.

### RTX 6000 Ada

| Model | Próba | Przed [żąd./s] | Po [żąd./s] | Upstream [żąd./s] | Względem Rust | Względem upstreamu | p99 przed / po / upstream [ms] |
|---|---|---:|---:|---:|---:|---:|---:|
| Nano Q8 Edge | kalendarz C1 | 121,21 | 120,43 | 80,78 | -0,6% | +49,1% | 8,34 / 8,41 / 12,96 |
| Nano Q8 Edge | kalendarz C2 | 171,80 | 179,78 | 118,91 | +4,6% | +51,2% | 12,23 / 11,50 / 21,49 |
| Nano Q8 Edge | kalendarz C4 | 154,76 | 201,31 | 188,13 | +30,1% | +7,0% | 31,00 / 20,57 / 22,00 |
| Nano Q8 Edge | kalendarz C8 | 186,38 | 200,36 | 173,75 | +7,5% | +15,3% | 50,80 / 40,46 / 58,01 |
| Nano Q8 Edge | poczta C4 | 149,76 | 198,88 | 160,95 | +32,8% | +23,6% | 30,38 / 20,84 / 39,25 |
| Mini W8A16 | kalendarz C1 | 29,13 | 42,69 | 36,28 | +46,6% | +17,7% | 34,51 / 23,93 / 27,94 |
| Mini W8A16 | kalendarz C4 | 63,43 | 84,85 | 79,05 | +33,8% | +7,3% | 65,36 / 49,55 / 51,48 |
| Mini W8A16 | poczta C4 | 62,92 | 83,27 | 78,66 | +32,3% | +5,9% | 65,81 / 50,46 / 51,75 |

### RTX 4060

| Model | Próba | Przed [żąd./s] | Po [żąd./s] | Upstream [żąd./s] | Względem Rust | Względem upstreamu | p99 przed / po / upstream [ms] |
|---|---|---:|---:|---:|---:|---:|---:|
| Nano Q8 Edge | kalendarz C1 | 43,58 | 40,16 | 42,09 | -7,8% | -4,6% | 23,20 / 35,65 / 24,57 |
| Nano Q8 Edge | kalendarz C2 | 44,10 | 68,22 | 67,40 | +54,7% | +1,2% | 45,77 / 38,01 / 31,12 |
| Nano Q8 Edge | kalendarz C4 | 68,66 | 71,06 | 68,39 | +3,5% | +3,9% | 60,23 / 61,70 / 107,64 |
| Nano Q8 Edge | kalendarz C8 | 69,23 | 71,51 | 69,28 | +3,3% | +3,2% | 176,05 / 112,70 / 118,74 |
| Nano Q8 Edge | poczta C4 | 69,14 | 71,07 | 67,75 | +2,8% | +4,9% | 59,92 / 60,08 / 61,46 |
| Mini W8A16 | kalendarz C1 | 13,18 | 19,03 | 13,14 | +44,4% | +44,8% | 81,78 / 57,43 / 77,20 |
| Mini W8A16 | kalendarz C4 | 19,56 | 27,39 | 15,57 | +40,0% | +76,0% | 242,15 / 153,61 / 258,66 |
| Mini W8A16 | poczta C4 | 19,28 | 26,46 | 15,53 | +37,3% | +70,4% | 228,66 / 211,39 / 259,32 |

### Energia na RTX 6000 Ada

| Model | Próba | Przed [Wh/1000] | Po [Wh/1000] | Upstream [Wh/1000] |
|---|---|---:|---:|---:|
| Nano Q8 Edge | kalendarz C1 | 0,5964 | 0,6838 | 0,8142 |
| Nano Q8 Edge | kalendarz C2 | 0,4328 | 0,4230 | 0,5453 |
| Nano Q8 Edge | kalendarz C4 | 0,4935 | 0,3986 | 0,4144 |
| Nano Q8 Edge | kalendarz C8 | 0,4155 | 0,3964 | 0,4294 |
| Nano Q8 Edge | poczta C4 | 0,5164 | 0,3918 | 0,4629 |
| Mini W8A16 | kalendarz C1 | 2,5090 | 1,6008 | 1,7766 |
| Mini W8A16 | kalendarz C4 | 1,1799 | 0,8011 | 0,9561 |
| Mini W8A16 | poczta C4 | 1,1945 | 0,8070 | 0,9537 |

## Wybory i próg 90%

„Poprawne” oznacza zgodność z etykietą MASSIVE PL. „Auto” oznacza odpowiedzi o pewności co najmniej 90%. „Błędne auto” liczy odpowiedzi z tej grupy niezgodne z etykietą. Ostatnie kolumny porównują odpowiedź i kwalifikację po zmianie w Rust z odpowiadającym serwerem upstream. Pokazujemy pierwszy przebieg kalendarza C4 oraz pocztę.

| GPU | Model | Próba | N | Poprawne Rust / upstream | Auto Rust / upstream | Błędne auto Rust / upstream | Inny wybór | Inna kwalifikacja |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 6000 Ada | Nano Q8 Edge | kalendarz | 1263 | 1129 / 1129 | 987 / 987 | 61 / 61 | 0 | 0 |
| 6000 Ada | Nano Q8 Edge | poczta | 1536 | 1419 / 1419 | 1281 / 1281 | 25 / 25 | 0 | 0 |
| 6000 Ada | Mini W8A16 | kalendarz | 512 | 446 / 447 | 422 / 423 | 23 / 23 | 1 | 3 |
| 6000 Ada | Mini W8A16 | poczta | 512 | 482 / 482 | 436 / 436 | 8 / 8 | 0 | 0 |
| 4060 | Nano Q8 Edge | kalendarz | 1263 | 1127 / 1127 | 988 / 988 | 61 / 61 | 0 | 0 |
| 4060 | Nano Q8 Edge | poczta | 1536 | 1419 / 1419 | 1281 / 1281 | 25 / 25 | 0 | 0 |
| 4060 | Mini W8A16 | kalendarz | 512 | 447 / 447 | 423 / 423 | 23 / 23 | 0 | 2 |
| 4060 | Mini W8A16 | poczta | 512 | 482 / 482 | 437 / 436 | 8 / 8 | 0 | 1 |

### Co się zmieniło w odpowiedziach

W głównym porównaniu przed zmianami i po nich każda karta zwróciła 4958 odpowiedzi Edge oraz 1664 odpowiedzi Mini. W każdym z 13 244 porównań obu wersji Rust zgodziły się liczby tokenów, wybory i kwalifikacja przy progu 90%. Prawdopodobieństwo klasy pozytywnej i pewność po dekodowaniu JSON były bitowo identyczne. Liczba porównań obejmuje kolejne użycia tych samych przykładów.

- **Nano Q8** dał te same wybory i kwalifikacje co upstream na danej karcie we wszystkich fazach głównego porównania. Największa różnica prawdopodobieństwa wyniosła poniżej 0,00026 p.p.
- **Mini na Adzie** różnił się od upstreamu przy indeksie 377 kalendarza w obu przebiegach C4. Rust przypisał klasie kalendarza 50,0054%, upstream 49,6785%. Poprawna była odpowiedź upstreamu. Przy progu 90% oba serwery skierowałyby tę sprawę do weryfikacji. Kwalifikacja zmieniła się dla innych przykładów, o indeksach 313, 405 i 446. Na poczcie zgadzały się wszystkie wybory i kwalifikacje.
- **Mini na RTX 4060** zachował wybory upstreamu. Przy 90% różnice dotyczyły indeksów 313 i 405 kalendarza oraz 239 poczty. W głównym porównaniu maksymalna różnica prawdopodobieństw Mini na obu kartach nie przekroczyła 1,762 p.p.

### Powtarzalność i ograniczenia

W drugiej sesji na RTX 6000 Ada uruchomiliśmy Mini w kolejności Rust, upstream, Rust. Każdy wiersz odpowiada jednemu uruchomieniu.

| Serwer | Kalendarz C1 żąd./s | Kalendarz C4 żąd./s | Kalendarz C4 p99 [ms] | Kalendarz C4 Wh/1000 | Poczta C4 żąd./s | Poczta C4 p99 [ms] |
|---|---:|---:|---:|---:|---:|---:|
| Rust | 42,69 | 84,85 | 49,55 | 0,8011 | 83,27 | 50,46 |
| Upstream | 36,31 | 79,41 | 51,35 | 0,9581 | 79,45 | 51,28 |
| Rust po restarcie | 41,89 | 80,37 | 52,06 | 0,8611 | 80,16 | 51,85 |

Po restarcie p99 w Rust wzrosło powyżej p99 upstreamu w obu zadaniach C4. Szczyt zajętości pamięci GPU w Mini na Adzie wynosił 5096 MiB w Rust oraz 16 192–16 398 MiB w upstreamie. Na RTX 4060 było to 4710 i 6840 MiB. Obie wersje Rust miały takie same szczyty. Dwa uruchomienia upstream Mini na Adzie różniły się liczbowo w czterech odpowiedziach C4a, maksymalnie o 0,205 p.p., bez zmiany wyboru ani kwalifikacji.

W Edge na Adzie przy C4 na kalendarzu poprzednia wersja obsłużyła w parach 134 z 2526 żądań, końcowa 2524. Na RTX 4060 odpowiednio 0 i 2524. Wcześniejszy pomiar po zmianie grupowania, jeszcze przed ostatnią zmianą w Mini, dał na Adzie 204,24 i 200,70 żąd./s, a na RTX 4060 71,03. Na Adzie mamy tylko jeden proces odniesienia Edge. Poprzedni [raport dla Ady](../omni-307-rtx6000-ada-2026-12-20/README.md) pokazał zmienność upstreamu między zadaniami. Nie porównywaliśmy tutaj nowego grupowania z jawnym wyłączeniem okna.

### Jeden klient Nano Q8 na RTX 4060

Krótki przebieg po Mini W8A16 dał w Rust 40,16 żąd./s na 128 przykładach. Wariant pośredni w tej samej kolejności uzyskał 39,90, a upstream w głównej serii 42,09. Dlatego dodatkowo porównaliśmy po dwa świeże procesy każdego serwera na wszystkich 1263 przykładach kalendarza, w kolejności Rust, upstream, upstream, Rust.

| Serwer | Pierwszy start [żąd./s] | Drugi start [żąd./s] | Łącznie [żąd./s] | Łączne p99 [ms] |
|---|---:|---:|---:|---:|
| Rust | 43,61 | 43,59 | 43,60 | 23,28 |
| Upstream | 41,99 | 42,04 | 42,01 | 24,72 |

W długiej próbie Rust uzyskał o 3,8% większą przepustowość. Wszystkie wybory i kwalifikacje były zgodne. Zmieniliśmy jednocześnie długość próby i kolejność uruchomień, więc nie da się przypisać rozbieżności jednej przyczynie. Przy jednym kliencie żądania są wykonywane pojedynczo. Ta próba nie mierzy korzyści z łączenia w pary.

## Skąd bierze się różnica

### Nano Q8 Edge

Oba serwery używają tej samej biblioteki Edge Remka Kinasa. Zmieniliśmy sposób, w jaki basal-rs wybiera z kolejki żądania do wspólnego wykonania. Natywna biblioteka może przebudowywać graf CUDA po zmianie liczby wierszy. Przy dwóch klientach przetwarzanych na przemian serwer może też stale widzieć tylko jeden gotowy prompt.

Jeżeli biblioteka potwierdzi pakowanie Nano Q8 na CUDA, serwer po wykryciu ruchu równoległego czeka do 1 ms na drugie żądanie. Gdy para jest gotowa, może rozpocząć pracę. Dla krótkich pojedynczych promptów preferuje grupy po dwa, a dla promptów do 64 tokenów dopuszcza komplet zweryfikowanych wierszy. Zasady zależą też od budżetu tokenów. [Dokumentacja](../../docs/EDGE.md#grupowanie-żądań-nano-q8-na-cuda) opisuje limity i sposób wyłączenia. Jawne `batch_window_ms` zastępuje automatykę.

### Mini W8A16

W8A16 i tabele na hoście są funkcjami Basala 3.0.7. W implementacji CUDA basal-rs zmieniliśmy rozmieszczenie danych i podział pracy.

1. Przy ładowaniu modelu zapisujemy po cztery kody INT8 w kolejności, w której wątek GPU wykorzysta je w mnożeniu macierzy. Dekodowanie do BF16 zachowuje dokładną wartość każdego kodu.
2. Początkowa zmiana samego rozmieszczenia i dekodowania przyspieszyła kalendarz C4 na RTX 4060 z 19,56 do 27,19 żąd./s. **Regresja na RTX 6000 Ada** wyniosła 11,1% przy C4 (63,43 → 56,39) i 36,3% przy C1 (29,13 → 18,56). Dane pozostają w archiwum jako `mini-layout`.
3. Ostatecznie każdy blok CUDA oblicza fragment 32×32 zamiast 64×64. Daje to więcej niezależnych bloków przy tej samej liczbie wierszy. Dla maksymalnie ośmiu wierszy i K do 10 240 osiem grup po 32 wątki oblicza równolegle niezależne iloczyny po 128 elementów. Jedna grupa nakłada skale i akumuluje wyniki w dotychczasowej kolejności. Wybór zależy od kształtu macierzy. Obie karty wykonują ten sam kod.

Na obu kartach porównaliśmy też wynik pojedynczej projekcji BF16 dla 36 kombinacji wymiarów, w tym 8 i 9 wierszy. Dla 12 najmniejszych przypadków sprawdziliśmy oba nowe warianty. Wszystkie porównania z poprzednim kernelem dały identyczne bity. Dla czterech wierszy, K = 10 240 i N = 2560 czas spadł ze 152,81 do 17,02 µs na Adzie i z 254,84 do 88,58 µs na RTX 4060. To średnie z 60 wywołań po pięciu rozgrzewkach na tych samych syntetycznych buforach. Pamięć podręczna sprzyja takim pomiarom. Podczas tej krótkiej próby na Adzie bezczynna usługa zajmowała część VRAM. Na czas serii HTTP została zatrzymana.

Na RTX 4060 potwierdziliśmy też identyczność bitową dla K = 10 368 tuż ponad limitem krótkiego wariantu przy 8 i 9 wierszach oraz dla macierzy o 2 097 153 wierszach, która wymaga podziału siatki CUDA między osie Y i Z.

## Co i jak mierzymy

Użyliśmy tych samych modeli, kalibracji, sprzętu, bibliotek i ustawień wątków co w raportach z [RTX 4060](../omni-307-rtx4060-2026-12-20/README.md#co-mierzymy) oraz [RTX 6000 Ada](../omni-307-rtx6000-ada-2026-12-20/README.md#jak-mierzyliśmy). Obie karty mają architekturę SM89. RTX 4060 ma 8 GB pamięci, limit 115 W i sterownik 615.78.08. RTX 6000 Ada ma 48 GB, limit 300 W i sterownik 580.159.03. Użyliśmy Linuksa x86_64, CUDA 12.9.1 do kompilacji Rust, PyTorch 2.11.0+cu128 na RTX 4060 i 2.11.0+cu130 na Adzie.

- [Basal 3.0.7 Remka Kinasa](https://github.com/rkinas/basal/tree/f871378959c4dbe8c72fdc4af035fcb4ed73fafc). Dla Nano Q8 oba serwery używają tej samej natywnej biblioteki upstream basal-edge 0.1.0, ABI 1, CUDA, cztery wątki. Dla Mini oba korzystają z W8A16 i tabel na hoście. We wszystkich wariantach Rust Mini ma włączony opcjonalny profil `--omni-last-token`. Ograniczanie końcowych obliczeń do pozycji odczytu stosuje również upstream.
- [Rust przed zmianami](https://github.com/itsoltech/basal-rs/tree/c667334c3fa09cf08700e2494937ea63d685ac8c) korzysta z dokładnie tej samej binarki co poprzedni pomiar na Adzie. Jej SHA-256 to `879487675532d1a8b5f69a818f9bd7c50e32fff630fcf0eb6f7ba856981ea1cc`. Poprzedni raport opisuje weryfikację binarki mimo starszej etykiety `6359d2a6` w `--version`. Commit `c667334c` dodawał wyłącznie raport.
- [Wariant pośredni](https://github.com/itsoltech/basal-rs/tree/d4727b63b11eac07afcf12d1f5fc75c6f75af3b4) ma etykietę `d4727b63` i SHA-256 `26ebbda7fd23fb6400ac13fb488c17919bd8846e00735d2b31026d5b0bbef754`.
- [Wynik końcowy](https://github.com/itsoltech/basal-rs/tree/1351808d9f832deded8b941ee46937a6a0b9509e) ma etykietę `1351808d` i SHA-256 `1fdf1aa04366b89855536c3595806f638713e6bf6d5f8d2ceed011f77be8cc68`. Oba nowe warianty zbudowaliśmy dla SM89 przez `BASAL_GIT_SHA=$(git rev-parse HEAD) cargo build --locked --release --features basal-cli/cuda -p basal-cli`, po czym usunęliśmy symbole za pomocą `strip`. Na każdej karcie uruchomiliśmy te same pliki wykonywalne.
- Użyliśmy jednego porządku opcji, bez cache odpowiedzi. Każdy klient po otrzymaniu odpowiedzi wysyła kolejne żądanie przez trwałe połączenie HTTP. Przed każdą fazą wykonuje się łącznie 32 wywołania rozgrzewki. Czas ładowania, kompilacji grafów przy starcie i rozgrzewki jest poza pomiarem. Przepustowość to liczba odpowiedzi podzielona przez czas całej fazy. P99 to obserwacja o randze zaokrąglonej w górę.
- W Edge mierzymy kolejno 128, 256, 1263, 1263 i 512 pierwszych poleceń kalendarza przy C1, C2, C4, C4 i C8 oraz 1536 poleceń poczty przy C4. W Mini mierzymy pierwszych 128 przy C1, dwa razy pierwszych 512 przy C4 na kalendarzu i pierwszych 512 przy C4 na poczcie. Częściowe próby Mini ograniczają porównywalność z wcześniejszymi pełnymi przebiegami. Powtórzenie nie dostarcza kolejnych niezależnych przykładów.
- Próbki `nvidia-smi` z całej karty zbieraliśmy co 100 ms. Na Adzie zużycie energii liczymy z przyrostu licznika NVML w mJ podczas pomiaru, podzielonego przez 3600 i liczbę odpowiedzi. Wynik w Wh na 1000 żądań obejmuje całą kartę, bez CPU i RAM. Na RTX 4060 brak wiarygodnego licznika. Krótkie fazy są szczególnie wrażliwe na wahania czasu i moment aktualizacji licznika.
- Na Adzie najpierw zmierzyliśmy Edge (stary Rust, pośredni, upstream), Mini (upstream, pośredni, stary) i powtórzenie Edge na pośrednim. W drugiej sesji uruchomiliśmy Mini (końcowy Rust, drugi pomiar upstreamu, ponownie końcowy Rust) i Edge na końcowym Rust. Na RTX 4060 kolejność to Mini pośredni, Edge pośredni, Mini upstream, Mini stary, Edge upstream, Edge stary, Mini końcowy i Edge końcowy. Każdy start oznacza nowy proces. Na obu kartach w danym momencie działał tylko jeden mierzony serwer. Próby rozpoznawcze i rozruch lokalny przerwany podczas równoległej kompilacji są poza porównaniem.
- Główne tabele zestawiają pierwszy przebieg końcowego serwera na każdej karcie z bazami z pierwszej sesji. Na Adzie podajemy też porównanie Mini w drugiej sesji. Czas między pomiarami, kolejność i temperatura mogą wpływać na małe różnice. Nie wyznaczamy przedziałów ufności z dwóch kolejnych faz tego samego procesu.
- Weryfikujemy liczbę tokenów, wybór, prawdopodobieństwo klasy pozytywnej i pewność po odczytaniu JSON. Porównanie bitowe obejmuje dwie ostatnie wartości przed zmianą i po niej w Rust. Nie obejmuje wewnętrznych tensorów. Referencją jest serwer w danej precyzji. Nie zmienialiśmy kolejności operacji modelu ani nie wykonaliśmy nowego eksportu FP32.

### Dane

Użyliśmy [MASSIVE PL, holdout](../../examples/optimize-massive-pl/README.md) oraz [rozłącznego zbioru poczty](../omni-307-rtx6000-ada-2026-12-20/README.md#dane-i-etykiety). Te zadania były znane podczas prac nad zmianą. Zestaw nie reprezentuje długich dokumentów ani otwartego strumienia żądań z przerwami.

Źródło obu zadań to [MASSIVE 1.1](https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz) © Amazon.com Inc. or its affiliates, [FitzGerald i in.](https://arxiv.org/abs/2204.08582), oparte na [SLURP, Bastianelli i in.](https://aclanthology.org/2020.emnlp-main.588/). Dobór próby, kolejność i mapowanie na dwie klasy pochodzą z basal-rs. Dane i ich adaptacja na licencji [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Zobacz też [NOTICE](../../examples/optimize-massive-pl/NOTICE.md).

## Archiwum i powtórzenie analizy

- URI `hf://buckets/itsoltech/basal-rs/measurements/omni-tiles-2026-12-20/9a811315d76b4e6cc11eb2ca9e93464b9cc4da46cf49c1d6f71a0fb3648aee34/measurement-data.tar.gz`
- SHA-256 `9a811315d76b4e6cc11eb2ca9e93464b9cc4da46cf49c1d6f71a0fb3648aee34`
- Obie pobrane kopie, z logowaniem i anonimowo, przeszły kontrolę SHA-256 archiwum oraz 253/253 sum plików. Powtórzenie audytu odtworzyło dokładnie `summary.json`.

Pliki pod `reports/omni-tiles-2026-12-20/` zawierają skrypty klienta, etykiety poczty, audyt i `summary.json`. Katalogi `4060` i `ada` zawierają wyniki dla `edge` i `mini` z końcówką `old` dla poprzedniego Rust, `new` dla nowego, `up` dla upstreamu, `layout` dla wariantu pośredniego, `repeat` dla powtórzenia wariantu pośredniego Edge lub końcowego Mini i `reference` dla powtórzenia upstream Mini. W każdym są `identity.json`, próbki GPU w `samples.gpu` oraz JSON i JSONL dla poszczególnych faz. Indeksy w raportach zaczynają się od zera.

Uruchom w katalogu repozytorium z Pythonem 3.11+ i CLI `hf`.

```sh
set -eu
name=omni-tiles-2026-12-20
sha=9a811315d76b4e6cc11eb2ca9e93464b9cc4da46cf49c1d6f71a0fb3648aee34
mkdir -p .cache/measurement-artifacts
work=$(mktemp -d "$PWD/.cache/measurement-artifacts/$name-XXXXXX")
hf buckets cp "hf://buckets/itsoltech/basal-rs/measurements/$name/$sha/measurement-data.tar.gz" "$work/data.tar.gz"
echo "$sha  $work/data.tar.gz" | sha256sum -c -
tar -xzf "$work/data.tar.gz" -C "$work"
(cd "$work" && sha256sum -c SHA256SUMS)
(cd examples/optimize-massive-pl && sha256sum -c SHA256SUMS)
d="$work/reports/$name"
python3 "$d/audit.py" "$d" > "$work/summary.json"
cmp "$work/summary.json" "$d/summary.json"
```

### Powtórzenie ruchu

Użyj [parametrów serwerów i ustawień wątków](../omni-307-rtx4060-2026-12-20/README.md#powtórzenie-ruchu) z jednym porządkiem. Dla Edge w obu wariantach Rust pomiń `batch_window_ms`, a dla Mini w obu dodaj `--omni-last-token`. Sprawdź w `/v1/models` zgodność wag, kalibracji, urządzenia i trybu. Wyeksportuj `PORT` serwera i `LOOPBACK` z adresem IPv4 pętli zwrotnej.

Odtwórz pocztę z oryginalnego zbioru. Skrypt sprawdza jego SHA-256 przed wczytaniem.

```sh
curl -fLsS https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz -o "$work/massive.tar.gz"
python3 "$d/build_sample.py" "$work/massive.tar.gz" "$work/email"
cmp "$work/email/labels.json" "$d/email-labels.json"
echo "6436d573bff6fbc105f8c133534bcd9ba7e1045b05fa1c81970385e50177c2d8  $work/email/email.jsonl" | sha256sum -c -
ln -s "$PWD/examples" "$work/examples"
```

Uruchom klienta osobno dla każdego serwera. Na Adzie użyj `traffic_nvml.py` z pomiarem energii GPU 0. Na RTX 4060 użyj `traffic.py`.

```sh
trial=$(mktemp -d "$work/trial-XXXXXX")
export PHASES='c1:128 c2:256 c4a:1263 c4b:1263 c8:512 email4:1536'
# Dla Mini ustaw PHASES='c1:128 c4a:512 c4b:512 email4:512'
client=traffic_nvml.py
nvidia-smi --query-gpu=memory.used,utilization.gpu,clocks.sm,clocks.mem,temperature.gpu,power.limit \
  --format=csv,noheader,nounits -i 0 -lms 100 > "$trial/samples.gpu" &
sampler=$!
trap 'kill "$sampler" 2>/dev/null || true' EXIT
(cd "$work" && python3 "$d/$client" "$trial/requests")
kill "$sampler"
wait "$sampler" || true
trap - EXIT
```

### Porównanie pojedynczych projekcji CUDA

Wymaga historii obu commitów PR, kompilatora CUDA 12.9 i karty SM89. Pliki `projection.txt` zawierają N, K, M oraz średnie czasy w µs dla każdego wariantu. Program kończy pracę przy pierwszej różnicy bitowej. Czasy zależą od sprzętu i stanu pamięci podręcznej.

```sh
python3 "$d/make_projection.py" > "$work/projection.cu"
nvcc -arch=compute_89 -code=compute_89 -O3 -std=c++17 "$work/projection.cu" -o "$work/projection"
"$work/projection"
```

Na RTX 4060 powtórz generowanie z `--boundary` po nazwie skryptu, by sprawdzić przypadki z `4060/boundary.txt`. Dla długiej próby jednego klienta użyj `PHASES='c1:1263'`, w kolejności serwer Rust, upstream, upstream, Rust. Każdy pomiar wymaga nowego procesu. Wyniki są w `4060/abba/{rs1,up1,up2,rs2}`.
