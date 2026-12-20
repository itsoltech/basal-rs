# Nano Q8 Edge, Nano BF16 i Mini W8A16 na RTX 6000 Ada

20 grudnia 2026 r. sprawdziliśmy, czy ustawienia, które poprawiły przepustowość na [RTX 4060](../edge-307-followup-2026-12-20/README.md), pomagają również na RTX 6000 Ada. Porównaliśmy basal-rs z [Basalem 3.0.7 Remka Kinasa](https://github.com/rkinas/basal/releases/tag/v3.0.7) na dwóch zadaniach klasyfikacji krótkich polskich poleceń. Wszystkie wyniki dotyczą serwerów HTTP, jednego pytania na żądanie i jednego porządku opcji.

## Co wybrać na tej karcie

- **Nano Q8 Edge** — przy czterech klientach warto zacząć od `batch_window_ms: 0`. Na kalendarzu okno 1 ms obniżyło przepustowość ze 175,27 do 152,61 żądania/s (−12,9%) i podniosło p99 z 28,31 do 33,09 ms. Na RTX 4060 przy tym samym zadaniu zysk wyniósł 23,1%. Te dwa wyniki uzasadniają dobór okna na docelowej karcie i ruchu. Na poczcie upstream był szybszy od obu konfiguracji Rust.
- **Nano BF16** — warto sprawdzić `--omni-last-token` dla kilku klientów. Przy czterech klientach profil zwiększył przepustowość Rust o 10,5% na kalendarzu i 8,3% na poczcie. Na obu zadaniach zużycie energii GPU na żądanie spadło o 18,9%. Jednocześnie spadła liczba poprawnych odpowiedzi, a przy jednym kliencie spadła też przepustowość. Przed włączeniem profilu trzeba sprawdzić progi na własnych danych.
- **Mini W8A16** — gdy priorytetem jest przepustowość, na obu zadaniach przy czterech klientach wygrywa upstream. Rust z profilem był o około 20% wolniejszy i zużył o 24–25% więcej energii GPU na żądanie. Zajął za to maksymalnie 5096 MiB wobec 16 398 MiB w upstreamie. Szczyty zależą od ustawień serwera i nie określają minimalnych wymagań modeli.

„Rust baza” i „Rust zmiana” oznaczają dwa ustawienia tej samej kompilacji. Dla Edge porównujemy wyłączone okno i domyślne 1 ms. Dla pozostałych modeli porównujemy wyłączony i włączony opcjonalny profil `--omni-last-token`. „Upstream” oznacza serwer Basal 3.0.7 w odpowiadającym trybie. Wybory porównujemy niezależnie od pewności. Za kwalifikację do automatyzacji przyjmujemy pewność co najmniej 90%.

## Nano Q8 z oknem i bez okna

C1 oznacza jednego klienta HTTP, a C4 czterech. W pierwszej parze zmierzyliśmy kolejno 0 ms i 1 ms. Po pomiarach Mini powtórzyliśmy porównanie w Rust, najpierw z oknem 1 ms (`edge-return`), potem z 0 ms (`edge-zero`). Poniżej łączymy obie pary dla wspólnych faz. Każde ustawienie ma osobny proces w każdej parze. Przepustowość wynika z sumy czasów i liczby żądań, p99 z połączonych czasów klienta, a energia z sumy przyrostów licznika. Pozostałe tabele dotyczą głównej serii.

| Próba | Okno [ms] | Pierwsza para żąd./s | Druga para żąd./s | Łącznie żąd./s | p99 [ms] | Wh/1000 |
|---|---:|---:|---:|---:|---:|---:|
| kalendarz C1 | 0 | 121,07 | 120,68 | 120,88 | 8,55 | 0,6522 |
| kalendarz C1 | 1 | 119,82 | 118,57 | 119,19 | 8,57 | 0,6800 |
| kalendarz C4 | 0 | 176,92 | 173,66 | 175,27 | 28,31 | 0,4446 |
| kalendarz C4 | 1 | 154,73 | 150,56 | 152,61 | 33,09 | 0,5060 |

W obu parach przepustowość C4 była wyższa bez okna, ale poszczególne fazy bez okna miały duży rozrzut. W drugiej parze C4a i C4b dały 153,15 i 200,50 żądania/s przy 0 ms oraz 150,18 i 150,94 przy 1 ms. Upstream zmierzyliśmy w jednym procesie. Różnica między 175,27 a 170,03 żądania/s nie wystarcza do stwierdzenia trwałej przewagi Rust. Powtórzenie w odwrotnej kolejności obejmowało tylko C1 i C4 kalendarza.

Dla Nano Q8 porównaliśmy prawdopodobieństwo klasy pozytywnej i pewność po odczytaniu JSON przez klienta. Między ustawieniami Rust obie wartości były bitowo identyczne we wszystkich wspólnych fazach. Przy czterech klientach Rust i upstream zwróciły te same wybory i kwalifikacje przy progu 90% dla wszystkich 2799 różnych poleceń obu zadań. Same prawdopodobieństwa między serwerami różniły się nieznacznie.

## Kalendarz · 1263 polecenia

C1 oznacza jednego klienta i pierwsze 256 rekordów. Czterech klientów przetworzyło cały zbiór dwukrotnie, w fazach C4a i C4b. W kolumnach C4 łącznie uwzględniamy oba czasy i oba przyrosty energii. Wartości rozdzielone ukośnikiem podajemy w kolejności przebiegów.

| Model i serwer | C1 żąd./s | C4a / C4b żąd./s | C4 łącznie żąd./s | C4 p99 [ms] | C4 Wh/1000 | Szczyt MiB |
|---|---:|---:|---:|---:|---:|---:|
| Nano Q8, upstream | 80,83 | 170,07 / 170,00 | 170,03 | 38,98 / 38,96 | 0,4445 | 3486 |
| Nano Q8, Rust baza | 121,07 | 204,45 / 155,92 | 176,92 | 20,27 / 28,05 | 0,4396 | 3486 |
| Nano Q8, Rust zmiana | 119,82 | 151,27 / 158,35 | 154,73 | 32,33 / 33,85 | 0,4984 | 3486 |
| Nano BF16, upstream | 62,46 | 153,28 / 153,23 | 153,26 | 26,97 | 0,4840 | 13766 |
| Nano BF16, Rust baza | 84,68 | 145,59 / 148,43 | 147,00 | 29,94 / 29,96 | 0,4820 | 4166 |
| Nano BF16, Rust zmiana | 78,01 | 165,47 / 159,52 | 162,44 | 26,98 / 27,46 | 0,3910 | 4232 |
| Mini W8A16, upstream | 36,86 | 78,79 / 78,26 | 78,53 | 51,77 / 52,07 | 0,9598 | 16398 |
| Mini W8A16, Rust baza | 32,62 | 62,17 / 61,34 | 61,75 | 70,85 / 71,99 | 1,2896 | 5030 |
| Mini W8A16, Rust zmiana | 29,06 | 63,05 / 62,35 | 62,70 | 65,50 / 70,19 | 1,2001 | 5096 |

Dodatkowo pierwsze 512 rekordów Nano Q8 obsłużyło ośmiu klientów.

| Serwer | C8 żąd./s | C8 p99 [ms] | C8 Wh/1000 | Inne wybory | Inne kwalifikacje |
|---|---:|---:|---:|---:|---:|
| Nano Q8, upstream | 130,87 | 72,30 | 0,5274 | 0 | 0 |
| Nano Q8, Rust baza | 197,97 | 43,87 | 0,4082 | 0 | 0 |
| Nano Q8, Rust zmiana | 182,61 | 52,53 | 0,4208 | 0 | 0 |

### Decyzje przy C4

„Poprawne” oznacza zgodność z etykietą MASSIVE. „Auto” oznacza pewność co najmniej 90%, a „Błędne auto” to błędy względem etykiet w tej grupie. Ostatnie dwie kolumny porównują wybór i przekroczenie progu z odpowiednim wariantem upstream w tej samej fazie. Wspólna wartość dla C4a i C4b oznacza identyczną liczbę w obu powtórzeniach.

| Model i serwer | Poprawne | Auto | Błędne auto | Inne wybory | Inne kwalifikacje |
|---|---:|---:|---:|---:|---:|
| Nano Q8, upstream | 1129 | 987 | 61 | 0 | 0 |
| Nano Q8, Rust baza | 1129 | 987 | 61 | 0 | 0 |
| Nano Q8, Rust zmiana | 1129 | 987 | 61 | 0 | 0 |
| Nano BF16, upstream | 1130 | 985 | 62 | 0 | 0 |
| Nano BF16, Rust baza | 1129 | 982 | 62 | 3 | 3 |
| Nano BF16, Rust zmiana | 1128 | 982 | 62 | 2 | 3 |
| Mini W8A16, upstream | 1106 | 1049 | 59 | 0 | 0 |
| Mini W8A16, Rust baza | 1106 | 1047 | 58 | 2 | 4 |
| Mini W8A16, Rust zmiana | 1106 | 1048 | 59 | 2 | 3 |

## Poczta elektroniczna · 1536 innych poleceń

W tej próbie czterech klientów jednokrotnie przetworzyło cały zbiór. Ustawienia modeli i próg pozostały takie same.

| Model i serwer | Żąd./s | p99 [ms] | Wh/1000 | Poprawne | Auto | Błędne auto | Inne wybory | Inne kwalifikacje |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Nano Q8, upstream | 188,77 | 21,71 | 0,4222 | 1419 | 1281 | 25 | 0 | 0 |
| Nano Q8, Rust baza | 150,18 | 28,12 | 0,5279 | 1419 | 1281 | 25 | 0 | 0 |
| Nano Q8, Rust zmiana | 144,99 | 29,92 | 0,5376 | 1419 | 1281 | 25 | 0 | 0 |
| Nano BF16, upstream | 153,01 | 27,05 | 0,4960 | 1426 | 1274 | 20 | 0 | 0 |
| Nano BF16, Rust baza | 140,04 | 32,32 | 0,4986 | 1425 | 1273 | 20 | 3 | 5 |
| Nano BF16, Rust zmiana | 151,73 | 32,65 | 0,4044 | 1423 | 1275 | 22 | 3 | 5 |
| Mini W8A16, upstream | 78,01 | 52,26 | 0,9684 | 1450 | 1331 | 14 | 0 | 0 |
| Mini W8A16, Rust baza | 57,48 | 81,09 | 1,3852 | 1450 | 1330 | 14 | 0 | 3 |
| Mini W8A16, Rust zmiana | 62,41 | 67,53 | 1,2037 | 1450 | 1326 | 14 | 0 | 5 |

## Różnice prawdopodobieństw względem upstreamu

Bezwzględne różnice prawdopodobieństwa opcji „Kalendarz” albo „Poczta elektroniczna” w punktach procentowych. Dla C4 pokazujemy obie fazy. Dwa ostatnie pola zawierają liczbę odmiennych wyborów i liczbę kwalifikacji po przeciwnej stronie progu.

| Model i serwer | Próba | Średnia | p95 | Maksimum | Inne wybory | Inne kwalifikacje |
|---|---|---:|---:|---:|---:|---:|
| Nano Q8, Rust baza | kalendarz C1 | 0,000021 | 0,000089 | 0,000218 | 0 | 0 |
| Nano Q8, Rust baza | kalendarz C4a | 0,000022 | 0,000089 | 0,000224 | 0 | 0 |
| Nano Q8, Rust baza | kalendarz C4b | 0,000022 | 0,000089 | 0,000224 | 0 | 0 |
| Nano Q8, Rust baza | poczta C4 | 0,000016 | 0,000082 | 0,000224 | 0 | 0 |
| Nano Q8, Rust zmiana | kalendarz C1 | 0,000021 | 0,000089 | 0,000218 | 0 | 0 |
| Nano Q8, Rust zmiana | kalendarz C4a | 0,000022 | 0,000089 | 0,000224 | 0 | 0 |
| Nano Q8, Rust zmiana | kalendarz C4b | 0,000022 | 0,000089 | 0,000224 | 0 | 0 |
| Nano Q8, Rust zmiana | poczta C4 | 0,000016 | 0,000082 | 0,000224 | 0 | 0 |
| Nano BF16, Rust baza | kalendarz C1 | 0,178538 | 0,801164 | 1,962721 | 0 | 0 |
| Nano BF16, Rust baza | kalendarz C4a | 0,199174 | 0,993940 | 3,062087 | 3 | 3 |
| Nano BF16, Rust baza | kalendarz C4b | 0,199011 | 0,993940 | 3,062087 | 3 | 3 |
| Nano BF16, Rust baza | poczta C4 | 0,144327 | 0,767523 | 3,387219 | 3 | 5 |
| Nano BF16, Rust zmiana | kalendarz C1 | 0,079820 | 0,339293 | 0,847447 | 0 | 0 |
| Nano BF16, Rust zmiana | kalendarz C4a | 0,200327 | 0,927534 | 3,940243 | 2 | 3 |
| Nano BF16, Rust zmiana | kalendarz C4b | 0,200163 | 0,927534 | 3,940243 | 2 | 3 |
| Nano BF16, Rust zmiana | poczta C4 | 0,135855 | 0,727385 | 4,155701 | 3 | 5 |
| Mini W8A16, Rust baza | kalendarz C1 | 0,127940 | 0,642347 | 2,001685 | 0 | 0 |
| Mini W8A16, Rust baza | kalendarz C4a | 0,116173 | 0,661725 | 2,794054 | 2 | 4 |
| Mini W8A16, Rust baza | kalendarz C4b | 0,116173 | 0,661725 | 2,794054 | 2 | 4 |
| Mini W8A16, Rust baza | poczta C4 | 0,076358 | 0,459588 | 1,778340 | 0 | 3 |
| Mini W8A16, Rust zmiana | kalendarz C1 | 0,110510 | 0,560479 | 1,934057 | 0 | 0 |
| Mini W8A16, Rust zmiana | kalendarz C4a | 0,119317 | 0,662869 | 1,761548 | 2 | 3 |
| Mini W8A16, Rust zmiana | kalendarz C4b | 0,119317 | 0,662869 | 1,761548 | 2 | 3 |
| Mini W8A16, Rust zmiana | poczta C4 | 0,079649 | 0,434682 | 2,102697 | 0 | 5 |

### Kiedy zgodność z upstreamem i trafność dają różne wnioski

Dla Nano BF16 przy C4 na kalendarzu profil zmniejszył liczbę różnych wyborów względem upstreamu z 3 do 2, lecz pogorszył trafność o jedną odpowiedź. Na poczcie oba profile Rust miały po 3 wybory różne od upstreamu, dotyczyły one jednak zupełnie innych rekordów. Zmiana zwiększyła liczbę błędnych automatycznych odpowiedzi z 20 do 22. Liczenie samych rozbieżności bez sprawdzenia etykiet nie ujawniłoby tej regresji.

Dla jednego klienta Nano BF16 nowy profil zmniejszył średnią różnicę prawdopodobieństwa z 0,179 do 0,080 p.p. Zmniejszył przy tym przepustowość z 84,68 do 78,01 żąd./s. Przy czterech klientach na kalendarzu przepustowość wzrosła, ale średnia różnica pozostała w okolicy 0,20 p.p. Na RTX 4060 przy tym samym obciążeniu spadła z 0,194 do 0,094 p.p.


Na poczcie dodatkowe błędy automatyzacji Nano BF16 dotyczą indeksów 543 i 651. W obu przypadkach etykieta to „Inny temat”. Oba warianty Rust błędnie wskazały pocztę. Po włączeniu profilu pewność wzrosła z 89,598% do 90,595% i z 89,755% do 90,192%. Wystarczyło to do pominięcia ręcznej kontroli przy przyjętej regule.

W Mini przy C4 oba profile Rust wybrały te same odpowiedzi na obu zadaniach. Mimo to trzy kwalifikacje zmieniły się na kalendarzu, a cztery na poczcie. Przykładowo dla indeksu 546 kalendarza błędny wybór przekroczył próg po wzroście pewności z 89,971% do 90,158%. Upstream także automatyzował ten błąd.

## Czy zmiana karty zmienia decyzje?

Porównujemy pierwsze pełne przebiegi kalendarza na [RTX 4060](../edge-307-followup-2026-12-20/README.md) i RTX 6000 Ada. Dla Edge na RTX 4060 bierzemy `base-a`, `confirm` i `up-a`. Wszystkie pary mają zgodne identyfikatory wag i kalibracji oraz liczbę tokenów na wejściu. Ostatnie kolumny pokazują liczbę zmienionych wyborów i kwalifikacji dla tego samego serwera między kartami.

| Model i serwer | Średnia różnica [p.p.] | Inne wybory | Inne kwalifikacje |
|---|---:|---:|---:|
| Nano Q8, upstream | 0,15780 | 2 | 7 |
| Nano Q8, Rust baza | 0,15780 | 2 | 7 |
| Nano Q8, Rust zmiana | 0,15780 | 2 | 7 |
| Nano BF16, upstream | 0,18412 | 2 | 3 |
| Nano BF16, Rust baza | 0,20845 | 2 | 3 |
| Nano BF16, Rust zmiana | 0,19156 | 3 | 4 |
| Mini W8A16, upstream | 0,11582 | 1 | 1 |
| Mini W8A16, Rust baza | 0,11501 | 0 | 3 |
| Mini W8A16, Rust zmiana | 0,11475 | 1 | 2 |

W Nano Q8 po zmianie środowiska zarówno upstream, jak i oba warianty Rust zmieniły wybór na indeksach 177 i 313 oraz kwalifikację na tych samych siedmiu innych rekordach. Zgodność serwerów na jednej karcie nie gwarantuje więc zachowania wszystkich decyzji przy przeniesieniu usługi.

To porównanie dwóch środowisk. Zmieniły się także sterownik, host, kształty obliczeń i wersja CUDA w PyTorch. Przykładowo upstream Nano BF16 raportował 12 grafów i budżet 4096 tokenów na RTX 4060 oraz 169 grafów i budżet 12 288 na RTX 6000 Ada. Nie da się na tej podstawie przypisać rozbieżności samemu GPU. Referencją jest odpowiedni serwer w danej precyzji. Nie wykonaliśmy nowego eksportu FP32 na Adzie.

## Jak mierzyliśmy

Jedna fizyczna NVIDIA RTX 6000 Ada Generation, 48 GB, SM89, limit 300 W, sterownik 580.159.03, Linux x86_64. Przed sesją zatrzymaliśmy bezczynną usługę. W czasie pomiarów monitorowaliśmy procesy GPU. Uruchamialiśmy tylko jeden badany serwer naraz. Nie doliczamy czasu startu serwera, ładowania wag ani kompilacji grafów przy starcie.

- [Basal 3.0.7 Remka Kinasa](https://github.com/rkinas/basal/tree/f871378959c4dbe8c72fdc4af035fcb4ed73fafc), Python 3.12.3, PyTorch 2.11.0+cu130, Transformers 5.17.0, Triton 3.6.0. Obie implementacje Edge korzystały z tej samej biblioteki upstream basal-edge 0.1.0 z CUDA i ABI 1.
- [basal-rs z PR #42](https://github.com/itsoltech/basal-rs/tree/0ec5d74009017cc294ab5dbc4a600f78cb13896e), release z `basal-cli/cuda`, CUDA 12.9.1, SM89. Po usunięciu symboli debugowania SHA-256 badanego pliku wynosi `879487675532d1a8b5f69a818f9bd7c50e32fff630fcf0eb6f7ba856981ea1cc`. Porównaliśmy go bajtowo z produktem `cargo build --locked --release --features basal-cli/cuda -p basal-cli` w tym checkoutcie. W osadzonej etykiecie `--version` pozostał starszy skrót `6359d2a6` z pamięci podręcznej budowania. Dla własnej kompilacji można przekazać `BASAL_GIT_SHA=$(git rev-parse HEAD)`.
- [Nano](https://huggingface.co/Remek/basal-omni-2.0-nano/tree/bac6fe4106361459088a42e6038106f6993b9802), [Mini](https://huggingface.co/Remek/basal-omni-2.0-mini/tree/b536a8ad60f8dde12560378b4f36042197387012), [Nano Q8 GGUF](https://huggingface.co/Remek/basal-omni-2.0-nano-GGUF/tree/8d4cb3812177c5e71c6cb2f3345c378b5f7b3997). Przed uruchomieniem sprawdziliśmy sumy plików. W obrębie każdego modelu porównujemy te same wagi, kalibrację i jeden porządek odpowiedzi.
- Edge porównuje dwa ustawienia serwera Rust na tym samym pliku wykonywalnym. Wariant bazowy ma `batch_window_ms: 0`, a zmieniony korzysta z domyślnego okna 1 ms po potwierdzeniu `cuda_pack=verified` i `blocks=q8_0`. Zmiana dotyczy grupowania powracających żądań w Rust.
- Dla Nano BF16 i Mini W8A16 oba serwery używają `--table-offload on` dla porównywalności z [RTX 4060](../edge-307-followup-2026-12-20/README.md). W Rust baza działa bez flagi, zmiana włącza [`--omni-last-token`](../../docs/EDGE.md#opcjonalny-profil-dla-krótkich-tekstów). Ograniczanie końcowych obliczeń do pozycji odczytu stosuje również upstream. Profil Rust zmienia też wyrównanie krótkich partii do wielokrotności 64 tokenów i redukcje FP32. Nie sprawdzaliśmy, czy na karcie 48 GB jest to najszybszy sposób uruchomienia tych modeli.
- Kolejność głównej serii to Edge baza, zmiana, upstream, następnie Nano upstream, baza, zmiana i Mini zmiana, baza, upstream. Każdy wariant uruchomiliśmy jako osobny proces. W każdej fazie po 32 poleceniach rozgrzewki z `warm.jsonl` klienci wysyłali różne żądania przez trwałe połączenia HTTP. Kolejne żądanie klienta ruszało po odebraniu poprzedniej odpowiedzi. Cache odpowiedzi był wyłączony. C1 i C8 obejmują odpowiednio pierwsze 256 i 512 rekordów. P99 to obserwacja o randze zaokrąglonej w górę, od wysłania żądania do odebrania całej odpowiedzi.
- Przepustowość liczymy z liczby żądań i czasu całej fazy. Każde żądanie zawiera jedno pytanie. Wh na 1000 żądań to przyrost sprzętowego licznika energii NVML w mJ podzielony przez 3600 i liczbę odpowiedzi. Obejmuje całą kartę, bez CPU, RAM i pozostałych elementów serwera. Krótkie fazy, zwłaszcza C1, są wrażliwe na częstotliwość aktualizacji licznika. Szczyt zajętości pamięci to największa próbka z całej karty co 100 ms podczas rozgrzewki i pomiarów.
- Przed pełną serią jedna próba zakończyła się błędem ścieżki do binarki przed pomiarem. Następna przerwała się po kalendarzu, gdy klient w rozgrzewce nowego zadania oczekiwał innego klucza. Zachowujemy jej cztery ukończone fazy jako `edge-interrupted` poza agregatami. C4a i C4b bez okna dały wtedy 204,13 i 157,87 żądania/s. Po poprawce klienta powtórzyliśmy pomiary od początku.

### Dane i etykiety

Pierwszy zestaw to [MASSIVE PL, holdout](../../examples/optimize-massive-pl/README.md) z pytaniem o kalendarz. Te dane były już znane przy pracy nad profilami. Do drugiego zadania wybraliśmy przed uruchomieniem modeli 1536 polskich wypowiedzi z innych intencji. Wykluczyliśmy ID i teksty z `fit`, `warm` i `holdout` po ujednoliceniu wielkości liter i białych znaków. Każda wybrana wypowiedź miała trzy oceny `intent_score=1`. Zbiór zawiera po 384 przykłady `email_query` i `email_sendemail` oraz po 192 przykłady `social_post`, `lists_query`, `transport_query` i `alarm_set`. Pytanie „Czego dotyczy polecenie?” ma opcje „Poczta elektroniczna” i „Inny temat”. Połowa etykiet to poczta. Nie wykluczamy podobnych parafraz ani obecności tekstów w danych treningowych modeli.

Źródłem obu zadań jest [MASSIVE 1.1](https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz) © Amazon.com Inc. or its affiliates, [FitzGerald i in.](https://arxiv.org/abs/2204.08582), oparte na [SLURP, Bastianelli i in.](https://aclanthology.org/2020.emnlp-main.588/). Dobór próby, kolejność i przypisanie do dwóch klas opracowaliśmy w basal-rs. Dane i ich adaptacja są dostępne na [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Zobacz też [NOTICE](../../examples/optimize-massive-pl/NOTICE.md).

## Archiwum i powtórzenie analizy

- URI `hf://buckets/itsoltech/basal-rs/measurements/omni-307-rtx6000-ada-2026-12-20/b564c6f91c8c362131de323878ce057d701a550c7f845e35ca4a751b083a8aa6/measurement-data.tar.gz`
- SHA-256 `b564c6f91c8c362131de323878ce057d701a550c7f845e35ca4a751b083a8aa6`

Pobrania z uwierzytelnieniem i anonimowe potwierdziły SHA-256 archiwum oraz 130/130 sum plików. W obu kopiach odtworzyliśmy identyczne podsumowanie.

Uruchom w katalogu repozytorium z Pythonem 3.11+ i CLI `hf`. Pierwszy audyt wymaga archiwum Ady i plików z repozytorium. Do porównania między kartami pobierz również [archiwum RTX 4060](../edge-307-followup-2026-12-20/README.md#publiczne-archiwum).

```sh
set -eu
name=omni-307-rtx6000-ada-2026-12-20
base=hf://buckets/itsoltech/basal-rs/measurements
mkdir -p .cache/measurement-artifacts
work=$(mktemp -d "$PWD/.cache/measurement-artifacts/$name-XXXXXX")
fetch_measurement() {
  mkdir "$work/$1"
  hf buckets cp "$base/$1/$2/measurement-data.tar.gz" "$work/$1/archive.tar.gz"
  echo "$2  $work/$1/archive.tar.gz" | sha256sum -c -
  tar -xzf "$work/$1/archive.tar.gz" -C "$work/$1"
  (cd "$work/$1" && sha256sum -c SHA256SUMS)
}
fetch_measurement "$name" b564c6f91c8c362131de323878ce057d701a550c7f845e35ca4a751b083a8aa6
(cd examples/optimize-massive-pl && sha256sum -c SHA256SUMS)
d="$work/$name/reports/$name"
python3 "$d/audit.py" "$d" > "$work/summary.json"
cmp "$work/summary.json" "$d/summary.json"
old=edge-307-followup-2026-12-20
fetch_measurement "$old" 6c843f0d369845f6526fe8fea240fc487dc86f31e8792ed817fc37a8dd78fcf9
python3 "$d/cross.py" "$d" "$work/$old/reports/$old" > "$work/cross.json"
cmp "$work/cross.json" "$d/cross.json"
```

W `reports/omni-307-rtx6000-ada-2026-12-20/` pliki `summary.json` i `cross.json` zawierają agregaty oraz indeksy rozbieżności liczone od zera. Przedrostki `edge-`, `nano-`, `mini-` oznaczają Nano Q8, Nano BF16 i Mini W8A16. Końcówki `up`, `base`, `final` oznaczają upstream, bazę Rust i Rust po zmianie. Pliki `identity.json` zawierają skróty wag i kalibracji oraz ustawienia wykonania. Wyniki faz `c1`, `c4a`, `c4b`, `c8` i `email4` znajdują się w JSON i JSONL. W plikach `*.gpu` są próbki zajętości pamięci w MiB, wykorzystania GPU w procentach, zegarów SM i pamięci w MHz, temperatury w °C oraz limitu mocy w W.

### Powtórzenie pomiarów

Dla każdego wariantu uruchom osobny serwer zgodnie z [instrukcją i tabelą argumentów obu serwerów](../omni-307-rtx4060-2026-12-20/README.md#powtórzenie-ruchu). Użyj jednego porządku, w Rust włącz `--strict-calibration`. W Edge podaj cztery wątki i urządzenie CUDA. Dla bazy Edge ustaw `batch_window_ms: 0` w [YAML](../../docs/EDGE.md#uruchomienie-edge), dla zmiany zostaw domyślne okno. Dla obu wariantów Nano BF16 jawnie podaj BF16. W zmienionych wariantach Nano BF16 i Mini W8A16 dodaj `--omni-last-token`. Sprawdź najpierw tożsamość modelu w `/v1/models`.

W terminalu klienta ustaw `LOOPBACK` na adres IPv4 pętli zwrotnej, a `PORT` na port serwera. Archiwum nie zawiera treści żądań. Skrypt `build_sample.py` odtwarza próbę poczty z oryginalnego zbioru. Klient korzysta z licznika energii pierwszej fizycznej karty przez NVML.

```sh
repo=$PWD
curl -fLsS https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz -o "$work/massive.tar.gz"
python3 "$d/build_sample.py" "$work/massive.tar.gz" "$work/email"
cmp "$work/email/labels.json" "$d/email-labels.json"
echo "6436d573bff6fbc105f8c133534bcd9ba7e1045b05fa1c81970385e50177c2d8  $work/email/email.jsonl" | sha256sum -c -
ln -s "$repo/examples" "$work/examples"
```

Zmieniaj katalog wyjściowy dla każdej próby. Faza C8 dotyczy tylko Edge. Dla drugiej pary Edge ustaw tylko `PHASES='c1:256 c4a:1263 c4b:1263'`.

```sh
trial=$(mktemp -d "$work/measurement-XXXXXX")
export PHASES='c1:256 c4a:1263 c4b:1263 email4:1536'
# Dla Edge ustaw PHASES='c1:256 c4a:1263 c4b:1263 c8:512 email4:1536'
nvidia-smi --query-gpu=memory.used,utilization.gpu,clocks.sm,clocks.mem,temperature.gpu,power.limit \
  --format=csv,noheader,nounits -i 0 -lms 100 > "$trial/samples.gpu" &
sampler=$!
trap 'kill "$sampler" 2>/dev/null || true' EXIT
(cd "$work" && python3 "$d/traffic.py" "$trial/requests")
kill "$sampler"
wait "$sampler" || true
trap - EXIT
```
