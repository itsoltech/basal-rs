# Krótkie wejścia Mini na M1 Pro bez kwantyzacji

**Omni 2.0 Mini z Clamp odpowiedział szybciej niż upstream Edge na 51 z 52
długości od 62 do 512 tokenów.** Mediana przyspieszenia wyniosła **1,042×**,
a mediana skrócenia czasu **4,03%**. W 49 przypadkach wszystkie próby
Clamp trwały krócej od każdej próby Edge. Decyzje zgadzały się z FP32
na wszystkich 136 odczytach. Zmiany zachowały wartości z Join, w tym
dotychczasowe różnice względem FP32.

Spośród pięciu wcześniejszych strat trzy zmieniły się w wyraźne
wygrane. Przy 97, 112 i 161 tokenach uzyskaliśmy
przewagę odpowiednio 6,74, 6,75 i 10,40 ms. Dwie najkrótsze długości
wymagają ostrożności.

- **62 tokeny, SIGNAL** — mediana Clamp 116,375 ms i Edge 116,310 ms.
  Stratę 0,064 ms obliczyliśmy z niezaokrąglonych median. W serii
  rosnącej Clamp stracił 1,602 ms, a w malejącej zyskał 0,074 ms.
- **63 tokeny, SIGNAL** — mediana Clamp 114,980 ms i Edge 116,226 ms.
  W serii rosnącej Clamp stracił 0,292 ms, a w malejącej zyskał 1,261 ms.
- **289 tokenów, SIGNAL** — przewaga 2,390 ms w połączonej próbie.
  Oba kierunki dały krótsze mediany w Rust. Zakresy prób nakładały się.

## Jak zmieniliśmy projekcje

Wszystkie wersje liczą Omni 2.0 Mini na GPU M1 Pro z pełnych wag
`Remek/basal-omni-2.0-mini` (`b536a8ad60f8dde12560378b4f36042197387012`).
Rust używa FP16, tabel na hoście, Candle 0.11.0 i kompilacji release.
W tej serii pracuje sam Metal. W [badaniu pierwszego MLP](../metal-ane-adaptive-2026-12-26/README.md)
podział między Metal i Core ML zwiększał błąd końcowy względem FP32.
Tu wymagamy zachowania wyników obliczeń Join.

- **Join** (`395ede84`) dopełnia jednorazowo wejście MLP do wielokrotności
  32, gdy brakuje najwyżej 1/16 liczby wierszy. MLP działa niezależnie
  na każdym tokenie. Odcinamy dodatkowe wiersze po trzeciej projekcji.
- **Pair** (`a3fe80a4`) łączy [Fill i Three](../metal-mini-mlp-2026-12-22/README.md).
  Przy 33–60, 97–120, 161–180 i 225–240 wierszach rozszerza dopełnienie
  MLP do końca kafla 64. Dla projekcji z trzema kaflami po 64 wiersze
  wyłącza grupowanie parami. Obejmuje to projekcje uwagi, wspólną
  projekcję osadzeń warstw i MLP przy 161–192 wierszach. Przy 62 i 63
  oba warianty już dopełniają MLP do 64. Pair jest niezależny od
  eksperymentu Paired z pierwszym MLP.
- **Clamp** (`f5535f70`) zachowuje reguły Pair. W pozostałych niepełnych
  kaflach przesuwa sprawdzanie granicy wejścia przed pętlę mnożenia.
  Wątki przypisane do brakujących wierszy czytają ostatni prawdziwy
  wiersz. Kernel odrzuca ich wyniki przy zapisie. Nie zmieniamy długości
  promptu, maski uwagi ani kolejności akumulacji. Kernel wymaga pełnych
  kafli w obu wymiarach wag, po 32 elementy. Wygenerowane z szablonu
  Steel grupy mają po dwa wątki na wiersz i akumulatory FP32.

Dla Clamp liczy się rozmiar konkretnej projekcji po ewentualnym
dopełnieniu. Przy M od 32 do 256 i reszcie z dzielenia M przez 64
od 1 do 31 działa nowy kafel 32, przy reszcie od 33 do 63 działa nowy
kafel 64. W obu przypadkach obejmuje to projekcje o wymiarach wag
przynajmniej 512 × 512. Reszta 0 albo 32 zostawia kod Pair.
Gdy wejście przekracza limity uwagi dwukierunkowej modelu, silnik
dzieli je na fragmenty po 2048 tokenów. Reguły dla krótkich projekcji
dotyczą fragmentu o 32–512 wierszach. Przy 4196 tokenach mamy kolejno
2048, 2048 i 100 wierszy.
Identyfikator `mini-last-token.v14` jest wspólny dla trzech wersji.
Plik `binaries.json` przypisuje seriom rewizje i SHA-256 binarek.

## Jak mierzyliśmy

Maszyna to Apple M1 Pro, 32 GiB pamięci. Punktem odniesienia jest
niezmieniony upstream basal 3.0.7 (`f871378959c4dbe8c72fdc4af035fcb4ed73fafc`),
Edge 0.1.0 Metal z GGUF F16 wydawcy, budżetem 10 240 MiB i limitem
8192 tokenów. Bez kwantyzacji. Jeden klient, jedno pytanie „First?”
o pierwszy kolor, jedna kolejność opcji. N obejmuje szablon i odpowiedzi.
W 36 przypadkach powtarzamy długości do 512 z [poprzednich pomiarów](../metal-context-2026-12-21/README.md).
Dodaliśmy 16 długości blisko granic kafli i progów dopełniania.
Zestaw służy do sprawdzania czasu i numeryki. Wszystkie długości
powtarzają to samo proste zadanie z odpowiedzią `a`.

W upstreamie mierzymy `Server.decide` z kolejką, w Rust `Engine::decide`.
Pomijamy HTTP, ładowanie modelu i po jednej rozgrzewce na wejście
w każdym procesie. Każdy proces zbiera pięć czasów na długość.
Porównujemy skróty SHA-256 list identyfikatorów tokenów z rozgrzewek
Edge, eksportów Rust i FP32. Edge sprawdza każdą odpowiedź. Rust
zapisuje odpowiedź z rozgrzewki, którą porównujemy z eksportem.

Pierwsza seria obejmowała kolejno Edge, Join i Pair rosnąco po N,
potem Pair, Join i Edge malejąco. W drugiej mierzyliśmy Edge i Clamp
rosnąco, następnie Clamp i Edge malejąco. To łącznie 2600 prób
i 520 rozgrzewek. Pierwsza próba uruchomienia Edge przerwana przy restarcie
procesu nadzorującego sesję nie dostarczyła czasów. Po sprawdzeniu,
że procesy zakończyły pracę, pierwszą serię czasową wykonaliśmy od początku.

### Wyniki względem upstreamu

Dla każdej długości bierzemy medianę dziesięciu czasów. Dzielimy medianę
Edge z tej samej serii przez medianę Rust. W grupie podajemy medianę
ilorazów i oddzielnie medianę zmian czasu `100 × (Rust / Edge − 1)`.
Każda długość ma równą wagę. „Obie” oznacza przewagę w obu kierunkach
osobno. „Rozłączne” wymaga, aby najdłuższa próba Rust była krótsza
niż najkrótsza próba Edge. To opis rozrzutu, bez przedziałów ufności.
Podział na kafle dotyczy pierwotnego N do 256, przed dopełnieniem MLP.

| Grupa | Wersja | Wygrane | Obie | Rozłączne | Przyspieszenie × | Zmiana czasu |
|---|---|---:|---:|---:|---:|---:|
| Wszystkie | Join | 39/52 | 39 | 32 | 1,0185 | −1,82% |
| Wszystkie | Pair | 50/52 | 50 | 45 | 1,0313 | −3,03% |
| Wszystkie | Clamp | 51/52 | 50 | 49 | 1,0420 | −4,03% |
| Wcześniejsze | Join | 31/36 | 31 | 27 | 1,0254 | −2,48% |
| Wcześniejsze | Pair | 34/36 | 34 | 30 | 1,0309 | −3,00% |
| Wcześniejsze | Clamp | 35/36 | 34 | 33 | 1,0451 | −4,32% |
| Nowe | Join | 8/16 | 8 | 5 | 1,0012 | −0,12% |
| Nowe | Pair | 16/16 | 16 | 15 | 1,0315 | −3,05% |
| Nowe | Clamp | 16/16 | 16 | 16 | 1,0412 | −3,96% |
| Pięć wcześniejszych strat | Join | 1/5 | 1 | 0 | 0,9947 | 0,54% |
| Pięć wcześniejszych strat | Pair | 3/5 | 3 | 3 | 1,0271 | −2,63% |
| Pięć wcześniejszych strat | Clamp | 4/5 | 3 | 3 | 1,0359 | −3,47% |
| Niepełny kafel 32 | Join | 9/9 | 9 | 5 | 1,0187 | −1,84% |
| Niepełny kafel 32 | Pair | 9/9 | 9 | 7 | 1,0185 | −1,82% |
| Niepełny kafel 32 | Clamp | 9/9 | 9 | 9 | 1,0514 | −4,89% |
| Niepełny kafel 64 | Join | 12/25 | 12 | 9 | 0,9998 | 0,02% |
| Niepełny kafel 64 | Pair | 23/25 | 23 | 22 | 1,0293 | −2,85% |
| Niepełny kafel 64 | Clamp | 24/25 | 23 | 23 | 1,0375 | −3,62% |
| Wyrównane do 32 | Join | 7/7 | 7 | 7 | 1,0400 | −3,84% |
| Wyrównane do 32 | Pair | 7/7 | 7 | 6 | 1,0443 | −4,24% |
| Wyrównane do 32 | Clamp | 7/7 | 7 | 7 | 1,0450 | −4,31% |
| Powyżej 256 | Join | 11/11 | 11 | 11 | 1,0598 | −5,64% |
| Powyżej 256 | Pair | 11/11 | 11 | 10 | 1,0597 | −5,63% |
| Powyżej 256 | Clamp | 11/11 | 11 | 10 | 1,0610 | −5,75% |

**Co dały poszczególne zmiany w Rust.** Pair zmienił konfigurację
na 19 z 52 długości. Na wszystkich 19 był szybszy niż Join w obu
kierunkach, z rozłącznymi zakresami i medianą różnicy −7,25 ms.
W pozostałych 33 przypadkach zakresy pokrywały się, mediana różnicy
wyniosła −0,005 ms.

Clamp obejmuje 34 długości z niepełnym kaflem. We wszystkich uzyskaliśmy
krótszy czas niż w osobnej serii Pair, z medianą różnicy −2,63 ms.
Mediana różnicy wyniosła −5,48 ms dla 9 długości z kaflem 32
i −2,19 ms dla 25 długości z kaflem 64. W 15 z 34 porównań zakresy
się nakładały. Porównanie różnych serii może obejmować zmiany
obciążenia komputera. Pozostałe 18 długości zachowuje konfigurację Pair.

### Mediany czasu odpowiedzi w ms

Edge 1 jest odniesieniem dla Join i Pair, Edge 2 dla Clamp.
Znak † oznacza **SIGNAL** przy nakładaniu zakresów min–max Rust i Edge.
Znak ‡ oznacza, że przewaga w próbie łącznej wystąpiła tylko w jednym
z dwóch kierunków.

| N | Edge 1 | Join | Pair | Edge 2 | Clamp | Join × | Pair × | Clamp × |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 62 | 115,795 | 117,575 | 117,581 | 116,310 | 116,375 | 0,9849 † | 0,9848 † | 0,9994 † |
| 63 | 115,813 | 116,308 | 115,919 | 116,226 | 114,980 | 0,9957 † | 0,9991 † | 1,0108 † ‡ |
| 64 | 116,083 | 113,287 | 113,485 | 115,691 | 113,123 | 1,0247 | 1,0229 † | 1,0227 |
| 65 | 162,132 | 158,613 | 158,419 | 161,364 | 152,648 | 1,0222 † | 1,0234 | 1,0571 |
| 66 | 162,051 | 159,075 | 159,104 | 161,021 | 153,139 | 1,0187 † | 1,0185 † | 1,0515 |
| 79 | 162,026 | 159,786 | 160,079 | 161,790 | 153,119 | 1,0140 † | 1,0122 † | 1,0566 |
| 80 | 162,400 | 159,301 | 159,379 | 161,809 | 153,896 | 1,0195 † | 1,0190 | 1,0514 |
| 95 | 161,989 | 157,858 | 157,870 | 162,066 | 156,205 | 1,0262 | 1,0261 | 1,0375 |
| 96 | 162,648 | 154,459 | 155,054 | 162,255 | 154,437 | 1,0530 | 1,0490 | 1,0506 |
| 97 | 194,695 | 193,910 | 188,828 | 193,603 | 186,861 | 1,0041 † | 1,0311 | 1,0361 |
| 98 | 194,821 | 194,035 | 188,667 | 194,080 | 186,947 | 1,0041 † | 1,0326 | 1,0382 |
| 104 | 194,536 | 194,579 | 188,303 | 194,031 | 186,331 | 0,9998 † | 1,0331 | 1,0413 |
| 112 | 195,003 | 196,049 | 189,867 | 194,764 | 188,012 | 0,9947 † | 1,0271 | 1,0359 |
| 119 | 194,491 | 195,646 | 188,540 | 194,916 | 186,724 | 0,9941 † | 1,0316 | 1,0439 |
| 120 | 194,571 | 195,841 | 189,296 | 194,006 | 187,283 | 0,9935 † | 1,0279 | 1,0359 |
| 121 | 194,223 | 190,601 | 189,679 | 194,645 | 187,882 | 1,0190 | 1,0240 | 1,0360 |
| 126 | 195,045 | 190,065 | 189,854 | 194,763 | 188,305 | 1,0262 | 1,0273 | 1,0343 |
| 127 | 195,382 | 190,833 | 191,226 | 195,015 | 188,482 | 1,0238 | 1,0217 † | 1,0347 |
| 128 | 194,493 | 185,756 | 186,630 | 195,279 | 185,991 | 1,0470 | 1,0421 | 1,0499 |
| 129 | 234,172 | 231,637 | 231,863 | 235,426 | 226,560 | 1,0109 | 1,0100 | 1,0391 |
| 144 | 235,916 | 233,166 | 232,724 | 235,881 | 229,231 | 1,0118 | 1,0137 | 1,0290 |
| 159 | 235,764 | 232,838 | 231,764 | 236,399 | 230,308 | 1,0126 | 1,0173 | 1,0264 |
| 160 | 235,531 | 229,474 | 229,341 | 236,516 | 228,936 | 1,0264 | 1,0270 | 1,0331 |
| 161 | 271,594 | 277,368 | 263,486 | 271,700 | 261,298 | 0,9792 | 1,0308 | 1,0398 |
| 162 | 271,711 | 278,467 | 263,977 | 271,638 | 261,866 | 0,9757 | 1,0293 | 1,0373 |
| 176 | 272,165 | 278,381 | 263,866 | 272,350 | 261,602 | 0,9777 | 1,0315 | 1,0411 |
| 180 | 271,567 | 280,523 | 265,761 | 272,203 | 262,363 | 0,9681 | 1,0218 | 1,0375 |
| 181 | 271,733 | 272,612 | 265,358 | 271,711 | 262,585 | 0,9968 † | 1,0240 | 1,0348 |
| 187 | 272,933 | 272,235 | 265,386 | 272,354 | 262,872 | 1,0026 † | 1,0284 | 1,0361 |
| 190 | 271,859 | 272,734 | 265,735 | 272,704 | 262,951 | 0,9968 † | 1,0230 | 1,0371 |
| 191 | 272,263 | 272,841 | 265,503 | 273,330 | 262,701 | 0,9979 † | 1,0255 | 1,0405 |
| 192 | 272,070 | 267,174 | 260,139 | 272,221 | 260,491 | 1,0183 | 1,0459 | 1,0450 |
| 193 | 312,524 | 302,731 | 302,617 | 311,957 | 295,872 | 1,0323 | 1,0327 | 1,0544 |
| 224 | 313,506 | 301,454 | 300,215 | 313,492 | 300,667 | 1,0400 | 1,0443 | 1,0427 |
| 225 | 347,048 | 342,541 | 333,286 | 346,908 | 330,535 | 1,0132 | 1,0413 | 1,0495 |
| 233 | 347,272 | 344,168 | 334,891 | 348,216 | 332,050 | 1,0090 | 1,0370 | 1,0487 |
| 237 | 347,658 | 344,669 | 334,511 | 347,565 | 332,475 | 1,0087 | 1,0393 | 1,0454 |
| 240 | 347,659 | 343,968 | 334,597 | 347,878 | 331,210 | 1,0107 | 1,0390 | 1,0503 |
| 241 | 347,566 | 334,973 | 334,967 | 347,650 | 331,784 | 1,0376 | 1,0376 | 1,0478 |
| 255 | 348,916 | 335,474 | 335,964 | 348,970 | 332,651 | 1,0401 | 1,0385 | 1,0491 |
| 256 | 348,439 | 329,836 | 329,695 | 348,471 | 329,755 | 1,0564 | 1,0569 | 1,0568 |
| 257 | 394,682 | 379,042 | 378,705 | 394,472 | 379,084 | 1,0413 | 1,0422 | 1,0406 |
| 273 | 395,522 | 379,420 | 379,540 | 396,398 | 379,250 | 1,0424 | 1,0421 | 1,0452 |
| 289 | 427,943 | 425,901 | 425,869 | 428,115 | 425,725 | 1,0048 | 1,0049 † | 1,0056 † |
| 321 | 473,985 | 453,100 | 453,180 | 474,200 | 453,346 | 1,0461 | 1,0459 | 1,0460 |
| 383 | 512,088 | 483,213 | 483,250 | 512,816 | 483,310 | 1,0598 | 1,0597 | 1,0610 |
| 384 | 511,843 | 476,325 | 476,326 | 513,324 | 476,354 | 1,0746 | 1,0746 | 1,0776 |
| 449 | 644,099 | 603,990 | 603,656 | 645,871 | 604,150 | 1,0664 | 1,0670 | 1,0691 |
| 480 | 648,403 | 598,166 | 598,000 | 648,197 | 598,506 | 1,0840 | 1,0843 | 1,0830 |
| 481 | 676,462 | 642,585 | 642,586 | 676,539 | 642,796 | 1,0527 | 1,0527 | 1,0525 |
| 511 | 678,603 | 632,958 | 632,346 | 678,265 | 632,286 | 1,0721 | 1,0732 | 1,0727 |
| 512 | 677,678 | 624,962 | 624,957 | 676,624 | 625,088 | 1,0844 | 1,0844 | 1,0824 |

### Dokładność Omni względem FP32

W trzech wersjach Rust identyfikatory tokenów oraz wyeksportowane
logity, prawdopodobieństwa przed kalibracją i po niej zgadzały się
bitowo na każdym sprawdzonym wejściu. Obejmuje to 52 pytania z pomiaru
czasu, 37 pytań z odwrotną kolejnością opcji, 4196 tokenów na granicy
fragmentów oraz 46 odczytów jakości. Po zamianie opcji 37 razy
wybrano `b`, a przy 4196 tokenach `a`. Zgodność porównywaliśmy
na granicy eksportu. Nie sprawdzaliśmy każdego tensora pośredniego.

Względny błąd L2 podajemy w procentach. Dla każdej kolumny łączymy
wszystkie opcje i pytania z grupy w jeden wektor i dzielimy normę
różnicy przez normę referencji. Zgodność decyzji dotyczy wartości
przed i po kalibracji. Dla Edge mamy jedynie odpowiedzi po kalibracji.

| Zbiór | Logity Rust | Przed Rust | Po Rust | Po Edge | Decyzje Rust |
|---|---:|---:|---:|---:|---:|
| Pomiar czasu | 0,02885% | 0,00402% | 0,00599% | 0,00124% | 52/52 |
| Odwrócone opcje | 0,02292% | 0,00315% | 0,00354% | brak | 37/37 |
| 4196 tokenów | 0,00342% | 0,00342% | 0,00378% | brak | 1/1 |
| Jakość | 0,02772% | 0,07793% | 0,07495% | brak | 46/46 |

**Edge zachował niższy błąd końcowy na 52 pytaniach.** Maksymalna
bezwzględna różnica po kalibracji względem FP32 wyniosła tam
0,01885 punktu procentowego w Rust i 0,00383 punktu w Edge.
Na zestawie jakości maksima Rust to 0,017389 dla logitów,
0,31913 punktu przed kalibracją i 0,29486 punktu po niej.

Dla 16 nowych długości wykonaliśmy eksport upstream 3.0.7 na CPU
w FP32 po rozszerzeniu oryginalnych wag BF16. Powtórki 62 i 256
zgodziły się bitowo z wcześniejszymi referencjami. Pozostałe dane
pochodzą z [serii kontekstowej](../metal-context-2026-12-21/README.md),
[pytań z odwróconymi opcjami](../metal-context-followup-2026-12-22/README.md)
i [porównania pierwszego MLP](../metal-ane-adaptive-2026-12-26/README.md).
W 46 odczytach jakości referencja dla 44 pytań bench pochodzi
z 3.0.7, dla dwóch System One z 3.0.5.

## Zakres integracji i ograniczenia

Do silnika weszły obie reguły Pair i oba kernele Clamp.
W wersji pomiarowej brak zgodnego potoku Metal przerywał próbę.
W wersji do integracji (`7a6b7ac3`) przy nieudanej kompilacji,
niezgodnym urządzeniu lub ustawionej zmiennej
`CANDLE_METAL_ENABLE_FAST_MATH` projekcja może wrócić do wcześniejszego
wariantu Steel. Zmiana dotyczy wyboru potoku. Kod obu nowych kerneli
jest taki sam. **GAP** — przy próbie sprawdzenia wersji z powrotem
do Steel komputer pracował na baterii i nie miał rezerwy RAM wymaganej
do pełnego pomiaru. Nie uruchomiliśmy jej na M1 Pro. Wszystkie czasy
i porównania bitowe Clamp w tym raporcie pochodzą z `f5535f70`.

W pierwszej serii rezerwa RAM (wolna pamięć i pamięć plików) wynosiła
co najmniej 11,278 GiB, w drugiej 12,371 GiB. Szczyt RSS Edge wyniósł
odpowiednio 17,085 i 17,080 GB, a Rust w pierwszej serii 8,981 GB.
Na dysku pozostało co najmniej 36,34 GB. Swap utrzymał się na 222,62 MiB
bez nowych zapisów. Zasilanie, temperatura i presja pamięci były prawidłowe
podczas obu serii. Telemetria pozostaje lokalna. Archiwum pozwala sprawdzić
czasy i numerykę, ale nie te odczyty zasobów.

Pomiar dotyczy pojedynczej decyzji tekstowej w Mini na M1 Pro.
Nie mierzy przepustowości serwera ani czasu generowania odpowiedzi
wielotokenowej. Nie obejmuje innych GPU, BF16 ani Bielika.
Przypadek 4196 tokenów sprawdza poprawność końcówki, bez pomiaru czasu.

## Dane i odtworzenie

Archiwum ma 94 832 bajty. Pobraliśmy je z uwierzytelnieniem i anonimowo.
W obu kopiach zweryfikowaliśmy SHA-256 archiwum, wszystkie 39 plików
i zgodność przeliczonego `summary.json` co do bajtu.

- URI `hf://buckets/itsoltech/basal-rs/measurements/metal-mini-short-2026-12-26/e49c31e4701f0d4c147c4984ec96d73b47ebb06011e9a709b6187e80a06f79e8/measurement-data.tar.gz`
- SHA-256 `e49c31e4701f0d4c147c4984ec96d73b47ebb06011e9a709b6187e80a06f79e8`

Zapisane dane i skrypty znajdują się w `reports/metal-mini-short-2026-12-26/`
w archiwum. Czasy i odpowiedzi są w `measurements/s{E,J,P,E2,C}.json`
oraz odpowiednich plikach z przyrostkiem `Back`. Eksporty Rust to
`sJoin`, `sPair`, `sClamp`, `revJ`, `revP` i `revC`. Zestaw jakości
obejmuje `qualityjoin`, `qPair` i `qClamp`. Referencje FP32 mają prefiks
`ref`. Pliki JSON zawierają dane liczbowe po redukcji przez `records.py`.
Surowe logi i telemetria pozostają lokalne.

Po pobraniu do pustego katalogu sprawdź SHA-256 archiwum, rozpakuj je
i uruchom poniższe polecenia. Do przeliczenia tabel wystarcza Python 3.10+.

```sh
set -eu
sha256sum -c SHA256SUMS
data="$PWD/reports/metal-mini-short-2026-12-26"
work=$(mktemp -d)
python3 -I "$data/analyse.py" --measurement-artifacts "$data/measurements" > "$work/summary.json"
cmp "$work/summary.json" "$data/summary.json"
python3 -I "$data/cases.py" omni $(cat "$data/sizes") > "$work/forward.jsonl"
python3 -I -c 'import sys; sys.stdout.writelines(reversed(sys.stdin.readlines()))' \
  < "$work/forward.jsonl" > "$work/back.jsonl"
python3 -I "$data/reverse.py" omni $(cat "$data/rev-sizes") > "$work/extra.jsonl"
python3 -I "$data/cases.py" omni 4196 >> "$work/extra.jsonl"
```

W osobnym czystym katalogu ze źródłami (np. `7a6b7ac3`)
sprawdź, czy `git rev-parse HEAD:crates` zwraca
`7c0961dad650c7f2f399406f4b888f73c3acbee2`. Polecenie
`git apply "$data/restore-join.patch"` odtwarza z tej wersji źródła
Join (`395ede84fb638a089bea3b71284f9810d30a9d93`). Zbuduj Join.
Nałóż `git apply "$data/pair.patch"` i zbuduj Pair,
następnie nałóż `git apply "$data/clamp.patch"` i zbuduj Clamp.
Nałożenie na Clamp pliku `integration.patch` przywraca kod do integracji.
Sprawdziliśmy zgodność drzew `crates` po każdym z tych czterech kroków.
Każdorazowo użyj `cargo build --locked --release -p basal-cli --bin basal -j2`
i zachowaj oddzielną kopię `target/release/basal`. Pozostaw
`CANDLE_METAL_ENABLE_FAST_MATH` i `BASAL_BUILD_ANE` nieustawione.
Sprawdź skróty wag i wejść w `binaries.json`. Zmienna `OMNI` wskazuje
katalog modelu, `GGUF` plik Edge, `bin` jedną z binarek. Wybierz
unikatowy `tag` dla każdego procesu i `order` równy `forward` lub `back`.
Wywołuj polecenia pojedynczo zgodnie z kolejnością serii, pod nadzorem
pamięci, miejsca na dysku, swapu, temperatury i zasilania.

```sh
mkdir "$work/inputs-$tag"
cp "$work/forward.jsonl" "$work/inputs-$tag/systemone.jsonl"
: > "$work/inputs-$tag/bench.jsonl"
nice -n 15 "$bin" export --upstream --inputs "$work/inputs-$tag" --out "$work/export-$tag" \
  --model "$OMNI" --table-offload on --dtype f16 --orders 1 --batching single
nice -n 15 "$bin" bench-requests --requests "$work/$order.jsonl" --reps 5 \
  --model "$OMNI" --table-offload on --dtype f16 --orders 1 --batching single --out "$work/$tag.json"
nice -n 15 python3 "$data/upstream.py" edge "$OMNI" "$work/$order.jsonl" \
  "$work/edge-$tag.jsonl" --gguf "$GGUF" --gpu-mb 10240 --batch-tokens 8192 --reps 5
```

Do dodatkowego eksportu podstaw `extra.jsonl` w miejsce `forward.jsonl`.
Włącz środowisko upstreamu 3.0.7 do pomiaru Edge. W serii Clamp
użyliśmy `upstream-wide-10240-8192.py`, który ustawia oba parametry
Edge na stałe i dodatkowo sprawdza urządzenie oraz wypisuje diagnostykę
kalibracji. Aby odtworzyć ten wariant, w powyższym poleceniu zastąp
`upstream.py` tym plikiem i pomiń `--gpu-mb 10240 --batch-tokens 8192`.

Do referencji CPU
użyj `python3 "$data/fp32.py" "$OMNI" "$questions" "$out"` z plikiem pytań
JSONL i nowym katalogiem wyjściowym, z `BASAL_UPSTREAM` wskazującym
checkout 3.0.7 i `PYTHONPATH` wskazującym `tools/reference`.
Zestaw jakości opisuje [raport dla pełnych wag](../metal-mini-full-2026-12-21/README.md#dane-i-odtworzenie).
