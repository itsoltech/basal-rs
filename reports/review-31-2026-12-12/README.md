# Poprawki do API 3.0.5 w PR #31, 12 grudnia 2026

## Warunki porównania

- Porównanie obejmuje kod sprzed poprawek (A, `83a1136f`) i po nich
  (B, `7220ebfd` w pierwszej serii i `145bba54` w dwóch kolejnych).
  Warianty B różni tylko moment rozwiązywania zależności po zakończeniu
  rankingów. Wyniki poprawności dotyczą pierwszego B, chyba że podano inaczej.
  Wykorzystano binarkę A z `9de34077`. Do `83a1136f`
  doszły jedynie dokumentacja i raport. Wszystkie warianty zbudowano w trybie
  release z CUDA dla SM89. Sprzęt to RTX 4060 8 GiB.
- Referencją decyzji był [Basal 3.0.5](https://github.com/rkinas/basal/tree/88d443447eb8bdf759ba9cd68100082a95e9db10)
  na CPythonie 3.12.15 z `eager`, FP32 i jedną kolejnością opcji.
  Rust FP32 korzystał z `--gemm-table none`. Pomiary Mini FP16 korzystały
  z [tabeli GEMM dla RTX 4060](../../crates/basal-cli/gemm-tables/nvidia-geforce-rtx-4060--basal-2.0-mini--f16--cublaslt120901.json).
- Użyto modeli Basal 2.0 Mini (`cb81b32ce89b0b87e62fcdad28f0435e25c953f3`),
  Basal 1.5 Mini (`1978d0705ce09cd2d7d8d3e87b304468121e7255`) oraz
  Omni 2.0 Nano (`2702c64c4528d3dbe925e1aa5a6c38d80f245a0a`).
  Dla Nano użyto jednej warstwy na CPU, w FP16 z `BASAL_GEMM=cublas`.

## Poprawność na GPU

1. **Koszty i remisy.** W eksporcie 2.0 Mini FP32 dla czterech wyników
   z kosztami 0,1, 0,1, 0,1 i 0,2 druga akcja przypisywała te same koszty
   tym samym wynikom w odwrotnej kolejności. Prosta suma w A dała
   0,1027470486238599 i 0,10274704862385989. Obie wartości publiczne
   po zaokrągleniu wynosiły 0,102747. A wybrał drugą akcję. B i upstream
   wybrały pierwszą. Przypadek dobrano na podstawie prawdopodobieństw A.
   Oddzielne wywołanie HTTP w A już wybierało pierwszą akcję, ponieważ
   w tym trybie prawdopodobieństwa nieznacznie się różniły.
2. **Porównanie z upstream.** Dla 15 żądań 2.0 Mini, 32 pytań, w tym
   dziewięciu `act` w obu postaciach, `basal compare` wykazał zgodność
   wszystkich porównanych decyzji. Największa różnica prawdopodobieństwa
   wyniosła 4,6641 × 10⁻⁶, a oczekiwanego kosztu około 10⁻⁶. Eksporty
   `systemone.jsonl` A i B dla tych żądań były identyczne bajtowo.
   Na `145bba54` powtórzono eksport i porównanie 32 odpowiedzi z FP32
   z tym samym wynikiem. Potwierdzono również izolację samoodwołania
   z rankingiem opisaną w punkcie 3.
   Przypadek remisu z punktu 1 zmierzono osobno.
3. **Izolacja błędów.** Przy `errors: "per_question"` A zwracał HTTP 422
   przy samoodwołaniu obok poprawnego rankingu z `chunk: 0` oraz po
   skróceniu stanu pytania z `evidence` w 1.5 Mini. B i upstream zwróciły
   HTTP 200, błędy pytania i jego zależności oraz wynik niezależnego
   pytania. W 1.5 Mini wynik tego pytania był identyczny z osobnym
   żądaniem do B. Dla 2.0 Mini bez głowicy dowodów potwierdzono też
   izolację odmowy z powodu braku głowicy.
4. **Kolejności opcji.** Zestaw 2.0 Mini FP16 zawierał cztery odczyty
   bench i dwa w żądaniu wielopytaniowym. Dla każdej z opcji
   `--orders 1`, `2`, `auto` oba pliki JSONL A i B były identyczne
   bajtowo. Zawierają prompty, tokeny, permutacje, logity, rozkłady
   i odpowiedzi. Samo ustawienie `auto` nie zapewnia wywołania drugiej
   kolejności na każdym pytaniu.
5. **SDK.** Audyt [przypadków](../../tools/sdk/live-basal2-omni/cases.jsonl)
   na endpointach Rust z Mini FP16 objął cztery SDK, 34 obserwacje wyników,
   siedem odczytów metadanych i 14 kontroli błędów. Audyt zwrócił PASS.
   Odrzucenie `files` w Batch TypeScript sprawdzono statycznie. Wykonano
   również kompilację i pakowanie bibliotek TypeScript i C#.
6. **KV po restarcie.** W 2.0 Mini FP16 dla każdego z trybów 8 i 16 bitów
   wykonano po siedem odczytów przed restartem i po nim. Użyto 64 MiB
   budżetu GPU oraz 0,25 GiB na dysku. Wszystkie 28 obiektów `answers`
   pokryło się z [wcześniejszymi wynikami A](../contract-305-2026-12-12/README.md).
   Trafienia po restarcie były identyczne z trafieniami w pamięci. Przy
   ośmiu bitach wynik pierwszego odczytu różnił się od wyniku trafienia.
   Przy 16 bitach były jednakowe. Nie symulowano awarii zapisu ani braku miejsca.
7. **Omni.** Porównanie B z [eksportami A](../contract-305-2026-12-12/README.md)
   dało zgodność bajtową dla 49 odczytów Nano FP16, 49 FP32 i dwóch
   z mediami FP16. W osobnym eksporcie ten sam obraz jako adres `data:`
   lub obiekt `{content_type,base64}` w `images` dał identyczne pola
   `items`, `answer` i `answer_upstream` jak `media`. Pole `request` zachowało
   oryginalną formę wejścia.

Łącznie w punktach 4 i 7 porównano 12 plików JSONL i 118 odczytów.
Każdy z tych plików był identyczny bajtowo w obu wersjach. Osobny przypadek
remisu `act` celowo zmienia decyzję, aby odtworzyć wynik CPythona 3.12.

## Jak mierzono przepustowość

Każdy z czterech przebiegów A–B–B–A używał osobnych procesów dla ruchu
tekstowego, KV i multipart. Klienci wysyłali następne żądanie po odczytaniu
całej odpowiedzi HTTP 200 na tym samym połączeniu przez loopback. Włączono
FIFO, jedną kolejność, tryb `auto`, cztery wątki Rayon, MKL i OMP oraz jeden
OpenBLAS. Wyłączono osobną kolejkę długich żądań i cache stałych prefiksów.
Cache stanu lub odpowiedzi włączano tylko w odpowiednich pomiarach.

- **Mini FP16.** Cztery krótkie stany po dwa pytania (`choice` i `noul`).
  Przy jednym kliencie 96 odpowiedzi na przebieg, przy czterech 576.
  Dla długiego stanu dopisano 26 powtórzeń zdania o opóźnieniu przesyłki
  i zebrano 64 odpowiedzi. Ranking produktów z korpusu SDK miał trzy
  pozycje, fragmenty po dwie pozycje i wybór dwóch najlepszych. Czterech
  klientów odebrało 48 odpowiedzi. Dwie rundy rozgrzewki przed każdą fazą.
- **Mini FP16 z KV.** Jeden klient, 256 MiB cache GPU. Po rozgrzewce
  najpierw 20 różnych dłuższych stanów, następnie 64 powtórzenia ostatniego
  stanu i 32 różne dopiski po jego końcu. Stan kończył się kropką, aby
  doklejony tekst nie zmieniał ostatniego tokenu. W próbie wstępnej
  końcowa spacja tokenizowała się inaczej po dopisaniu słowa. Tę próbę
  pominięto i powtórzono cały przebieg KV. Opis faz wynika z wejścia.
  Nie rejestrowano liczników dopasowań dla każdego prefiksu.
- **Omni Nano FP16.** Jeden klient, 16 MiB cache odpowiedzi, plik PNG
  768 × 600 o rozmiarze 1 383 488 B i pytanie o przewagę koloru czerwonego.
  Po pierwszym odczycie zmieniano liczbę spacji po JSON w części `request`
  dla 12 chybień, a następnie powtarzano ostatnie żądanie przez 200 trafień
  po czterech powtórzeniach rozgrzewkowych. Każdą klasyfikację trafienia
  potwierdził nagłówek `X-Basal-Cache`.

Przepustowość to łączna liczba odpowiedzi podzielona przez sumę czasów
dwóch przebiegów danego wariantu. P95 to obserwacja na pozycji zaokrąglonej
w górę z 95% połączonej próbki. Czas CPU obejmuje proces serwera. VRAM to
najwyższy zaobserwowany przyrost zajętości karty względem stanu przed
uruchomieniem procesu, próbkowany co 100 ms oraz na granicach faz.
Krótkie skoki zużycia mogły nie zostać zarejestrowane.

### Pierwsza seria z B w wersji `7220ebfd`

| Ruch | Żądania/s A → B | Zmiana | P95 w ms A → B | CPU w ms na odpowiedź A → B | VRAM w MiB A → B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Krótki, 1 klient | 47,03 → 47,24 | +0,43% | 23,36 → 23,00 | 21,04 → 20,94 | 3236 → 3236 |
| Krótki, 4 klienci | 59,02 → 59,19 | +0,28% | 71,56 → 71,01 | 17,00 → 16,94 | 3268 → 3268 |
| Długi, 4 klienci | 16,34 → 16,25 | -0,57% | 254,80 → 253,72 | 61,17 → 61,48 | 3364 → 3364 |
| Ranking, 4 klienci | 30,96 → 34,28 | +10,73% | 154,10 → 131,13 | 32,40 → 29,38 | 3364 → 3364 |
| KV, nowy stan | 13,78 → 13,83 | +0,36% | 75,74 → 74,19 | 72,25 → 71,75 | 3908 → 3908 |
| KV, powtórzenie | 52,05 → 52,88 | +1,61% | 19,52 → 19,43 | 18,98 → 18,75 | 3908 → 3908 |
| KV, dopisanie | 51,92 → 52,75 | +1,59% | 19,56 → 19,23 | 19,06 → 18,75 | 3908 → 3908 |
| Multipart, chybienie | 3,09 → 3,08 | -0,33% | 325,30 → 330,01 | 321,67 → 320,00 | 5610 → 5610 |
| Multipart, trafienie | 850,64 → 880,49 | +3,51% | 1,43 → 1,35 | 1,05 → 1,05 | 5610 → 5610 |

Obiekty odpowiedzi i liczniki użycia po pominięciu czasu serwera były
identyczne we wszystkich czterech przebiegach dla każdej z dziewięciu faz.
Pomiar rankingu w B dał 37,84 i 31,34 żądania/s, a trafień multipart
813,69 i 959,24. Zmiany średniej z tak krótkich serii są niepewne.
Dla długiego stanu odnotowano spadek o 0,57%.

### Powtórzenie z B w wersji `145bba54`

Ostatnia poprawka dotyczyła kolejności obsługi zależności rankingu. Gdy
wszystkie pozostałe pytania odziedziczą błąd, sesja może zakończyć się
bez oczekiwania na następne miejsce w kolejce. W drugim pomiarze powtórzono
A–B–B–A z tym samym wariantem A. Liczbę odpowiedzi przy długim stanie
i rankingu zwiększono do 192 na fazę i przebieg, przy chybieniu multipart
do 16, a przy trafieniu do 4000 po 16 odczytach rozgrzewkowych.
Dla krótkich wejść z czterema klientami zachowano 576 odpowiedzi.

Dodatkowo sprawdzono `errors: "per_question"` z rankingiem `chunk: 0`,
etykietą `x`, instrukcją `{candidate}` i jednym zależnym pytaniem. Pierwszych
50 kandydatów miało wartość `a`, ostatni zawierał 8192 powtórzenia ` word`.
Oba warianty zwróciły HTTP 200 i błędy obu pytań po przekroczeniu kontekstu
8192 tokenów. Dwie odpowiedzi na przebieg po jednej rozgrzewce wystarczają
do opisania zaobserwowanego błędu. Nie oceniamy na tej podstawie wydajności.

| Ruch | Żądania/s A → B | Zmiana | P95 w ms A → B | CPU w ms na odpowiedź A → B | VRAM w MiB A → B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Krótki, 4 klienci | 59,13 → 58,23 | -1,53% | 71,38 → 77,50 | 16,97 → 17,22 | 3268 → 3268 |
| Długi, 4 klienci | 16,35 → 16,39 | +0,29% | 255,53 → 255,96 | 61,12 → 60,86 | 3364 → 3364 |
| Ranking, 4 klienci | 37,54 → 32,16 | -14,35% | 108,77 → 131,64 | 26,77 → 31,28 | 3364 → 3364 |
| Błąd rankingu, 1 klient | 3,76 → 3,92 | +4,36% | 267,48 → 256,20 | 265,00 → 255,00 | 3396 → 3396 |
| Multipart, chybienie | 3,10 → 3,09 | -0,27% | 324,41 → 324,96 | 320,94 → 321,88 | 5610 → 5610 |
| Multipart, trafienie | 901,34 → 924,21 | +2,54% | 1,26 → 1,21 | 1,02 → 0,99 | 5610 → 5610 |

**Sygnał spadku przepustowości rankingu.** W drugiej serii spadek wyniósł
14,35%, a p95 wzrosło ze 108,77 do 131,64 ms. Oba procesy A osiągnęły
ponad 37 żądań/s, a oba B poniżej 33 żądań/s.

### Naprzemienne rundy z B w wersji `145bba54`

W trzeciej serii A–B–B–A każdy z czterech procesów przechodził sześć razy
od rankingu do krótkich zapytań. W każdej fazie po dwóch rozgrzewkach
zbierano 96 odpowiedzi przy czterech klientach. Daje to po 1152 odpowiedzi
na wariant dla każdego rodzaju ruchu.

| Ruch | Żądania/s A → B | Zmiana | P95 w ms A → B | CPU w ms na odpowiedź A → B | VRAM w MiB A → B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Krótki, 4 klienci | 58,11 → 58,49 | +0,65% | 77,68 → 73,56 | 17,25 → 17,14 | 3268 → 3268 |
| Ranking, 4 klienci | 36,03 → 35,15 | -2,43% | 130,91 → 133,75 | 27,92 → 28,57 | 3268 → 3268 |

## Wnioski

- W trzeciej serii ranking w B ponownie wypadł słabiej, tym razem o 2,43%.
  Poszczególne rundy A osiągały od 31,17 do 37,81 żądania/s, B od 28,18
  do 37,81. Także w jednym procesie występowały wyniki około 31 i 38.
  Rozrzut jest duży. Dwa ujemne wyniki końcowego kodu pozostawiają ryzyko
  regresji. Pomiary nie wskazują jednoznacznie jej przyczyny. Zachowano
  wcześniejszą rezerwację pamięci, która chroni serwer przed rozwinięciem
  dużego rankingu poza wspólnym limitem.
- Dla krótkich zapytań zmiana w dwóch ostatnich seriach wyniosła −1,53%
  i +0,65%. Dla długiego stanu wynik przeszedł z −0,57% do +0,29%. Trafienia
  multipart były szybsze w obu pomiarach, chybienia nieznacznie wolniejsze.
  W żadnym z porównań nie wzrósł zaobserwowany szczyt użycia VRAM.
- W drugiej i trzeciej serii, podobnie jak w pierwszej, wyniki `answers`
  i liczniki `usage` bez `latency_ms` były identyczne dla tych samych wejść.

## Ograniczenia

Wyniki dotyczą podanych modeli, ustawień i jednej karty. Nie badano
sprzętowo Cortex z przenoszeniem MLP U1 na CPU, Metal, Intel, wielu replik
ani wykonania Batch w tle. Dla U1 sprawdzono statycznie wybór warstw
i ich wpływ na kalibrację oraz sygnaturę reguł. Kompilacja CUDA nie daje
pomiaru tej ścieżki. Nie wywoływano rozłączeń klientów, braku miejsca na
dysku ani przeciążenia wszystkich kolejek. Zmiany czasu życia rezerwacji
i kolejności zapisów w tych warunkach oceniono przez przegląd kodu.
Nowy kontrakt Batch używa `basal-planner.8`.

## Dane i odtworzenie

- URI archiwum `hf://buckets/itsoltech/basal-rs/measurements/review-31-2026-12-12/50f8b448b813db535f8588f23bf907ef93be182b3839f9105c2e474139ddfc00/measurement-data.tar.gz`
- SHA-256 `50f8b448b813db535f8588f23bf907ef93be182b3839f9105c2e474139ddfc00`
- Pobranie uwierzytelnione i anonimowe potwierdziło sumę archiwum
  oraz wszystkie wpisy w `SHA256SUMS`.

Po [pobraniu i weryfikacji](../../docs/MEASUREMENT_ARTIFACTS.md) w katalogu
`reports/review-31-2026-12-12/` znajdują się następujące dane.

| Katalog | Zawartość |
| --- | --- |
| `api/` | Referencja `fp32` i eksporty `prev32`, `now32`, `final32`. Osobne `tie`, `oldtie`, `newtie` dla remisu. Odpowiedzi HTTP `ev*` dla 1.5 Mini, `extra*` dla 2.0 Mini. |
| `compare/` | Wyniki `basal compare` ze ścieżkami względem katalogu danych. |
| `before/`, `after/` | Pliki JSONL dla 1, 2 i auto, Nano FP32 (`nano`), FP16 (`fp16`), obrazu i audio (`media`). Dodatkowo `after/images` z obydwoma wariantami aliasu. |
| `sdk/`, `kv/` | Przypadki i wyniki audytu SDK oraz odczyty z obu procesów serwera dla każdego trybu KV. |
| `perf/`, `repeat/`, `rounds/` | Przebiegi 1–4 (A–B–B–A), czasy, odpowiedzi i próbki zasobów. W `summary.json` tablice `before` i `after` podają kolejno żądania/s, p95 w ms, ms CPU na żądanie i MiB VRAM. |

Z katalogu danych można porównać wyniki i odtworzyć eksport. Zmienna
`MODEL` wskazuje podaną wyżej rewizję 2.0 Mini.

```sh
basal compare --a api/fp32 --b api/final32 --out comparison.json
basal export --model "$MODEL" --dtype f32 --orders 1 --gemm-table none \
  --upstream --inputs api/fp32 --out replay --batching tree
basal compare --a api/fp32 --b replay --out replay-comparison.json
for variant in 1 2 auto nano fp16 media; do
  for file in bench.jsonl systemone.jsonl; do
    cmp "before/$variant/$file" "after/$variant/$file" || exit 1
  done
done
```
