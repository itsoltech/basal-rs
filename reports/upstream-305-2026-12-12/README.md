# Basal 3.0.5 na CUDA, zgodność decyzji i koszt obsługi

Pomiar z 12 grudnia 2026 obejmuje 13 natywnych checkpointów. [Instrukcja uruchomienia](../../docs/UPSTREAM_3.0.md)
opisuje zakres funkcji i warianty modeli. Skróty w tabelach odpowiadają katalogowi
[models.rs](../../crates/basal-cli/src/models.rs). Plik `revisions.json` w archiwum wiąże każdy model z pełnym SHA rewizji HF.

**Wszystkie 13 modeli zachowało decyzje w podstawowym zestawie**
(78/78 w pomiarach 16-bitowych). Mini 3.0, Nano i Cortex Max zachowały po
49/49 decyzji w rozszerzonej próbie CUDA z wybraną precyzją domyślną.
Na RTX 4060 Nano w BF16 zmienił jedną decyzję, co wpłynęło na wybór FP16.
W końcowych porównaniach HTTP z czterema klientami uzyskano od 14,8% do 35,7%
więcej żądań/s niż w odpowiadających im próbach upstreamu. Dla Cortex Max
przy jednym kliencie p95 nadal było gorsze. [Wyniki HTTP](#czas-i-zasoby)
obejmują też słabsze warianty i ustawienia wymagane do powtórzenia pomiaru.

## Metoda

- Upstream [rkinas/basal 3.0.5](https://github.com/rkinas/basal/tree/88d443447eb8bdf759ba9cd68100082a95e9db10).
  Python 3.12.3, PyTorch 2.13.0+cu130, Transformers 5.17.0, Tokenizers 0.23.2.
  Rust 1.95.0, Candle 0.11.0, CUDA 12.9.1, kompilacja release.
  Sprzęt to RTX 6000 Ada 48 GiB i RTX 4060 8 GiB. Porównania CPU upstream wykonano
  na maszynie z RTX 6000 Ada. Tylko pomiary HTTP dotyczą szybkości obsługi.
- Punktem wyjścia był `10e8efc2` (0.1.17). Pomiary powstawały w trakcie integracji.
  Pierwsze eksporty odpowiadają ścieżkom z `c8b152df`, jeszcze bez jawnego pola maski
  w wynikach Rust. Kolejne objęły kontrolę zawartości wag i maski (`fea4f742`),
  korekty norm i skalarów (`b6743f36`), U1 na GPU (`7d80b428`), pełne FP32 U1
  i fuzje BF16 (`bda99d8f`), FP16 Nano (`3a7a1a87`), PLE (`9eab20ab`)
  i okno 3 ms dla Omni 2.0 (`e21b79dd`).
  To punkty odniesienia dla zmian kodu. Część binariów zbudowano przed lokalnymi commitami.
  Każdy pomiar HTTP zapisuje SHA-256 binariów. Późniejsze zmiany nie były mierzone ponownie
  na każdej kombinacji modelu, wejścia i ustawień.
- [Eksporter 3.0.5](../../tools/reference/export_reference_v3.py) zapisuje logity liter
  i odpowiedzi. Porównanie `basal compare` obejmuje tekst promptu, tokeny, litery,
  permutacje i pakowanie. Pole `orders[].two_way` umożliwia kontrolę maski w nowych
  eksportach. Dodatkowo `basal check-prompts` sprawdza aktualny planer na metadanych
  i tokenizatorach przypiętych rewizji, z wyłączoną kalibracją. Próbki mediów wymagają
  enkoderów, więc sprawdzono je przez eksport. W 25 referencjach tekstowych
  `check-prompts` porównał 391 porządków bez rozbieżności. W 72 porównaniach
  eksportów dodatkowo skontrolowano argmax odpowiedzi System One w formacie
  upstreamu. Wystąpiła ta sama zmiana decyzji Nano w obu próbach BF16 na 4060.
- Decyzja w tabelach to argmax rozkładu po kalibracji dla każdego pytania. W `noul`
  odpowiada wyborowi tak/nie, a w `score` zwycięskiej kategorii. Zgodność kategorii
  nie oznacza identycznej wartości ciągłej. Liczymy również pytania System One.
  Maksima obejmują wszystkie porządki logitów liter i wszystkie pozycje `p_cal`,
  włącznie z System One. Samo pole `bench` w wyniku CLI obejmuje tylko część pytań.
  Wartości w raporcie są zaokrąglone. Powtórki HTTP nie powiększają zbioru unikalnych pytań.

## Zestaw podstawowy

Cztery pytania PL/EN dotyczą bankowości, zwrotu przesyłki, daty i oceny usługi.
Jedno żądanie System One ma dwa pytania o fakturę i dostarczenie paczki. Po jednym
porządku opcji dla każdego pytania. To kontrola przeniesienia obliczeń na rzeczywistych
wagach. Sześć przypadków nie daje podstaw do oceny jakości statystycznej modelu.

Referencją dla Omni i Cortex Max jest eager CPU FP32. Bielik w FP32 używa adaptacji HF
z jawną maską 4D i temperaturami LlamaGraph. Natywny graf LlamaGraph sprawdzono
osobno w BF16 dla Mini. Expert, Ultra i trzy Edge używają `VarLoopForward` z oryginalnymi
wagami BF16 w RAM i rozwijaniem kolejnych warstw do FP32. Dla Edge referencja dodatkowo
weryfikuje sumę cache U1 i dekoduje go funkcją upstreamu. Dzięki temu mierzymy
ten sam wariant wag mimo pomijania U1 przez standardowe eager. Arytmetyka FP8 i jej
progi pozostają **GAP**. Dla Ultra Compact dostępny był tylko natywny graf CUDA BF16.

W obu grupach kolumn podano zgodne decyzje, maksymalne |Δ logitu| i maksymalne |Δ p|. Druga grupa dotyczy wykonania 16-bitowego.

| Model | FP32 | Δ logitu | Δ p | FP16 lub BF16 | Δ logitu | Δ p |
|---|---:|---:|---:|---:|---:|---:|
| `3.0-mini` | 6/6 | 1,281e-05 | 8,643e-07 | 6/6 | 0,02048 | 0,0005459 |
| `3.0-max` | 6/6 | 6,716e-06 | 3,278e-07 | 6/6 | 0,02625 | 0,0006092 |
| `omni-2.0-nano` | 6/6 | 1,887e-05 | 4,47e-07 | 6/6 | 0,2256 | 0,005817 |
| `omni-2.0-mini-preview` | 6/6 | 1,192e-05 | 9,835e-07 | 6/6 | 0,04323 | 0,002805 |
| `omni-2.0-mini` | 6/6 | 1,47e-05 | 1,103e-06 | 6/6 | 0,09859 | 0,004161 |
| `omni-2.0-max` | 6/6 | 1,13e-05 | 8,643e-07 | 6/6 | 0,06786 | 0,001493 |
| `cortex-1.0-max` | 6/6 | 2,554e-05 | 6,557e-07 | 6/6 | 0,1732 | 0,004244 |
| `cortex-1.0-edge` | 6/6 | 2,243e-05 | 4,694e-07 | 6/6 | 0,09184 | 0,0051 |
| `cortex-1.0-expert` | 6/6 | 6,217e-06 | 2,757e-07 | 6/6 | 0,2283 | 0,02953 |
| `cortex-1.0-expert-edge` | 6/6 | 0,033 | 7,153e-07 | 6/6 | 0,2474 | 0,005578 |
| `cortex-1.0-ultra` | 6/6 | 1,216e-05 | 8,345e-07 | 6/6 | 0,0954 | 0,001077 |
| `cortex-1.0-ultra-edge` | 6/6 | 9,356e-06 | 2,682e-07 | 6/6 | 0,1318 | 0,00263 |
| `cortex-1.0-ultra-compact` | — | — | — | 6/6 | 0,1338 | 0,01087 |

Dla Bielika użyto FP16, w pozostałych pomiarach tej tabeli BF16.
Wiersz Nano w tabeli podstawowej dotyczy wcześniejszego wykonania BF16.
Dla bieżącego profilu Nano CUDA wyniki FP16 są w tabeli rozszerzonej.

## Pytania rozszerzone i dodatkowe warianty

Zestaw 49 pytań to 44 przykłady upstreamu i pięć pytań w czterech żądaniach
System One. Obejmuje żądanie z kilkoma pytaniami, NFD, tokeny specjalne
i przekroczenie limitu 4096 tokenów. Domyślna referencja to CPU FP32.
Skrót „graf” oznacza natywny graf CUDA BF16. Tabela podaje nazwy plików
`compare/<próba>.json` bez rozszerzenia.

| Próba | GPU | Tryb Rust i odniesienie | Decyzje | Δ logitu | Δ p |
|---|---|---|---:|---:|---:|
| `mini-wide-f32` | 6000 Ada | Bielik FP32 | 49/49 | 0,0001179 | 5,493e-05 |
| `mini-wide-auto` | 6000 Ada | Bielik FP16 | 49/49 | 0,04698 | 0,02182 |
| `mini-wide-bf16` | 6000 Ada | Bielik BF16 | 49/49 | 0,1722 | 0,04863 |
| `mini-bf16` | 6000 Ada | Bielik BF16, graf | 6/6 | 0,1409 | 0,002054 |
| `local-mini-wide` | 4060 | Bielik Q8_0 | 49/49 | 0,7125 | 0,2343 |
| `nano-wide-f32` | 6000 Ada | Nano FP32 | 49/49 | 5,958e-05 | 6,586e-06 |
| `nano-final` | 6000 Ada | Nano FP16 | 49/49 | 0,05111 | 0,002996 |
| `nano-tuned` | 6000 Ada | Nano FP16 z tabelą | 49/49 | 0,05215 | 0,004593 |
| `nano-final-bf16` | 6000 Ada | Nano BF16 | 49/49 | 0,2566 | 0,03042 |
| `nano-final-graph` | 6000 Ada | Nano FP16, graf | 49/49 | 0,3065 | 0,08153 |
| `nano-graph-compare` | 6000 Ada | Nano BF16, graf | 49/49 | 0,3571 | 0,1008 |
| `local-verify` | 4060 | Nano FP32 | 49/49 | 5,113e-05 | 6,586e-06 |
| `local-batch` | 4060 | Nano BF16, fuzje | 48/49 | 0,2199 | 0,05059 |
| `local-bf16-accurate` | 4060 | Nano BF16, bez fuzji | 48/49 | 0,3767 | 0,05054 |
| `local-next` | 4060 | Nano FP16 | 49/49 | 0,04738 | 0,004423 |
| `local-media4` | 4060 | Nano media FP32 | 2/2 | 0,0102 | 5,371e-06 |
| `local-next-media` | 4060 | Nano media FP16 | 2/2 | 0,075 | 0,003596 |
| `local-records-f32` | 4060 | Nano limity FP32 | 20/20 | 5,375e-05 | 5,96e-07 |
| `local-records-auto` | 4060 | Nano limity FP16 | 20/20 | 0,02205 | 0,0002089 |
| `cortex-wide-f32` | 6000 Ada | Cortex Max FP32 | 49/49 | 0,0001161 | 2,801e-06 |
| `cortex-wide-auto` | 6000 Ada | Cortex Max BF16 | 49/49 | 1,514 | 0,03075 |
| `cortex-wide-f16` | 6000 Ada | Cortex Max FP16 | 49/49 | 1,467 | 0,004719 |
| `cortex-wide-auto-graph` | 6000 Ada | Cortex Max BF16, graf | 49/49 | 0,4599 | 0,01895 |
| `cortex-wide-f16-graph` | 6000 Ada | Cortex Max FP16, graf | 49/49 | 0,3233 | 0,02592 |
| `cortex-tuned-graph` | 6000 Ada | Cortex Max BF16 z tabelą, graf | 49/49 | 2,024 | 0,02717 |
| `cortex-tuned` | 6000 Ada | Cortex Max BF16 z tabelą | 49/49 | 2,295 | 0,03453 |
| `cortex-new-bf16` | 6000 Ada | Cortex Max BF16, graf | 6/6 | 0,1984 | 0,005919 |
| `compact-long` | 6000 Ada | Ultra Compact BF16, graf | 6/6 | 0,2412 | 0,01214 |

## Różnice numeryczne i kontrola wykonania

- **FAIL dla BF16**. W Nano na RTX 4060 dla tekstu NFD i pytania o anulowanie zamówienia
  eager FP32 zwrócił 0,467986 dla „tak”, a adaptacyjny BF16 0,504852.
  To jedna zmiana decyzji na 49. Wariant BF16 bez fuzji również zmienił tę decyzję.
  Na RTX 6000 Ada w tym samym przypadku Rust BF16 zwrócił 0,496024,
  a graf BF16 upstreamu 0,497836. Domyślne CUDA FP16 dla Nano wybrano po
  porównaniu z FP32 na obu kartach. Różnice między próbkami nie pozwalają
  potwierdzić skuteczności progów `max_error` na innych danych.
- Na RTX 4060 `--gemma-host-layers 1` pozwoliło uruchomić Nano z PLE w RAM.
  Dla trzech dodatkowych żądań `wide/records.jsonl` maski zgadzały się w 20/20
  wierszy. Dziewięć promptów po 1123 tokeny ze wspólnym stanem zachowało odczyt
  dwukierunkowy. Dziewięć po 1048 z długimi osobnymi instrukcjami przeszło
  na przyczynowy. W trzecim żądaniu odczytano 72 tokeny dwukierunkowo, a 4232
  przyczynowo. Oba tryby Rust zgodne w 20/20 decyzji. Obraz PNG 128×128
  i jednosekundowy WAV 440 Hz są syntetyczne. Sprawdzają obliczenia tylko
  dla tych dwóch wejść Nano. Pierwsze próby przed instalacją wymaganych
  bibliotek procesora obrazu i korektą ładowania wieży audio zakończyły się
  błędem. W tabeli są wyniki po obu poprawkach.
- **SIGNAL**. Przy `q8_0` na RTX 4060 w Mini 3.0 nie zmienił się argmax,
  ale maksymalna różnica prawdopodobieństwa przekroczyła 0,23.
  Dwa porządki opcji zweryfikowano osobno na zestawie podstawowym dla Mini 3.0
  i Nano. Dwanaście wierszy na model i sześć zgodnych decyzji w obu przypadkach.
- W Edge bezpośrednia dekompresja U1 do FP32 obniżyła największą różnicę logitów
  z 0,01022 do 0,00002243. W Expert Edge z 0,1016 do 0,0330. Pozostałą różnicę
  zachowujemy jako **SIGNAL**. Możliwe źródło to wybór ekspertów przy prawie równych
  wynikach routera, bez potwierdzenia na poziomie warstw. Dla Expert i Expert Edge
  użyto 10 warstw w RAM, dla Ultra 32, dla Ultra Edge 12. W Ultra Compact cztery dodatkowe prompty
  miały 637–653 tokenów. Długość kwalifikuje je do WorkSet, ale sam eksport
  nie potwierdza liczby przejść bramki ani zgodności pozycji aktywnych w każdej warstwie.
- **SIGNAL**. W Cortex Max różnica logitu w pytaniu o wypowiedzenie umowy
  (indeks 29) sięgała 1,514 dla BF16 i 1,467 dla FP16 względem FP32.
  W kontrolnym uruchomieniu upstreamu w FP32 bramka przed kodą dała 0,800096
  przy progu 0,8. Pierwszy przebieg dokładnie odtworzył referencję. Po wymuszeniu
  drugiego przebiegu różnice tych samych logitów zmalały do 0,1151 i 0,02152.
  Również natywny graf upstreamu BF16 był bliższy drugiemu przebiegowi
  (0,3449 zamiast 1,170). To wskazuje na możliwe przełączenie bramki.
  Nie rejestrowano stanu bramki Rust. Dla ostatniego pytania (indeks 48)
  z tabelą GEMM różnica logitu 2,295 nie daje się tak wyjaśnić. Nawet przy
  wymuszeniu drugiego przebiegu pozostaje 1,561. Wybór pozostał zgodny.
  Dla Cortex Max zachowano domyślne BF16. Względem grafu upstreamu miało
  mniejszą maksymalną różnicę prawdopodobieństwa niż FP16 bez tabeli.
- **GAP**. W adaptowanej referencji FP32 dla Bielika upstream oznacza kalibrację
  LlamaGraph jako niezweryfikowaną. W starszym eksporcie Preview brakowało kontroli
  powiązania z wagami. W tych porównaniach `fields_same` i `calibration_same`
  mogą być fałszywe mimo zgodnego wyboru. Natywny graf Mini 3.0 potwierdził pola
  odpowiedzi na krótkiej próbie. Nie badano działania progów na zbiorze certyfikacyjnym.
- **Kontrole bitowe**. Na obu GPU dla 2.0 Mini przy wymuszonym
  `BASAL_GEMM=cublas` wyniki `bench.jsonl` i `systemone.jsonl` były bitowo
  zgodne ze stanem wyjściowym. W trybie doboru GEMM w czasie wykonania wystąpiły różnice
  (maksymalna różnica logitów w czterech pytaniach bench 0,007769 na 4060
  i 0,013298 na 6000 Ada). To **FAIL** kryterium identyczności dla trybu
  adaptacyjnego. Na 4060 powtórzenie pomiaru bez zmian binarium również
  zmieniło plik System One po porcie. Z przypiętą tabelą cuBLASLt
  `nvidia-geforce-rtx-4060--basal-2.0-mini--f16--cublaslt120901.json`
  oba pliki były bitowo zgodne przed i po porcie. Wyniki wskazują na zmienność
  przy doborze GEMM, ale nie rozstrzygają przyczyny każdej różnicy.
  W Edge wynik obu plików był identyczny przed i po przejściu z gęstych
  wag U1 na rozwijanie po jednej macierzy z tym samym zaokrągleniem do BF16.
  W Nano zmiana obsługi PLE zachowała oba pliki bitowo w FP16 na 4060 (tekst i media)
  i w BF16 na 6000 Ada (tekst). Cortex Max FP32 przed i po zmianach w wykonaniu
  dał te same wartości JSON po pominięciu dodanego pola maski.

## Czas i zasoby

Porównanie po rozgrzaniu na pojedynczej RTX 6000 Ada, sterownik 580.159.03,
limit mocy 300 W. Dwa serwery działały kolejno. Najpierw Rust, potem oficjalny
serwer Pythona w trybie `fast-nocompile` BF16 (Mini z LlamaGraph). Pięć żądań
z zestawu podstawowego w stałej rotacji na klienta, pojedynczy porządek, HTTP/1.1
z utrzymaniem połączenia, endpoint `POST /v1/basal`. Jeden lub czterech klientów
wysyłało kolejne żądanie po otrzymaniu poprzedniej odpowiedzi. Każdy klient
wykonał cztery cykle rozgrzewki i dwadzieścia mierzonych. Daje to 100 lub 400
żądań i 120 lub 480 decyzji, z powtórzeniami. Wyłączone cache odpowiedzi, stanu
i prefiksów. Ustawiono po cztery wątki OMP, MKL i Rayon i jeden OpenBLAS.
Rust używa FIFO, upstream domyślnego planera z oknem 3 ms. Oba bez toru długich żądań.

Czas od wysłania do pełnej odpowiedzi, p95 metodą najbliższej rangi.
Przepustowość to liczba żądań podzielona przez czas od pierwszego wysłania
do ostatniej odpowiedzi. Czas CPU grupy procesów z liczników systemowych,
bez generatora ruchu. Podano najwyższą próbkowaną sumę RSS i VRAM nowego procesu
obliczeniowego z NVML w MiB. Odstęp próbkowania 100 ms może pominąć krótkie
szczyty. RSS sumuje także strony współdzielone. PSS po próbie i surowe próbki
są w archiwum. Podane wartości dotyczą pracy rozgrzanego serwera bez czasu
startu, weryfikacji wag i strojenia cuBLASLt.

W komórkach podano Rust / upstream. C1 i C4 to liczby równoczesnych klientów.
Czas CPU oznacza ms na żądanie. Ostatnia kolumna to maksymalna różnica
prawdopodobieństwa odpowiedzi HTTP w danej parze.

| Próba | Klienci | żądania/s | p50 ms | p95 ms | CPU ms | RSS MiB | VRAM MiB | Δ p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `mini` | C1 | 54,03 / 49,97 | 18,53 / 19,95 | 19,28 / 21,16 | 18,00 / 19,70 | 669 / 2475 | 9662 / 13568 | 0,001878 |
| `mini` | C4 | 70,59 / 61,51 | 56,79 / 65,16 | 59,97 / 75,03 | 14,43 / 32,30 | 670 / 2476 | 9694 / 13576 | 0,004098 |
| `nano` | C1 | 44,54 / 65,01 | 19,64 / 14,75 | 38,10 / 18,01 | 22,00 / 15,40 | 1050 / 5805 | 9438 / 18742 | 0,007304 |
| `nano` | C4 | 53,26 / 140,90 | 77,77 / 26,66 | 93,01 / 35,77 | 19,07 / 14,15 | 1051 / 5805 | 9438 / 18750 | 0,01644 |
| `nano-new` | C1 | 76,62 / 64,41 | 12,50 / 14,94 | 14,94 / 18,28 | 12,70 / 15,10 | 1050 / 5807 | 9438 / 18996 | 0,01068 |
| `nano-new` | C4 | 130,15 / 135,58 | 30,90 / 26,99 | 33,66 / 36,70 | 7,90 / 14,70 | 1050 / 5808 | 9470 / 19004 | 0,02294 |
| `nano-tuned` | C1 | 82,07 / 63,63 | 11,76 / 15,13 | 13,78 / 18,56 | 9,40 / 15,40 | 1060 / 5807 | 9886 / 18742 | 0,01056 |
| `nano-tuned` | C4 | 129,94 / 116,63 | 31,63 / 34,76 | 38,14 / 37,37 | 5,45 / 17,38 | 1060 / 5807 | 9886 / 18750 | 0,01247 |
| `nano-3ms-ab` | C1 | 82,95 / 64,05 | 11,65 / 15,03 | 13,58 / 18,32 | 9,20 / 15,30 | 1066 / 5802 | 9886 / 18742 | 0,01056 |
| `nano-3ms-ab` | C4 | 143,28 / 117,85 | 28,02 / 34,70 | 30,08 / 36,75 | 4,55 / 17,20 | 1066 / 5802 | 9886 / 18750 | 0,01602 |
| `cortex-max` | C1 | 18,00 / 19,41 | 46,07 / 50,54 | 92,22 / 57,76 | 55,00 / 51,10 | 1058 / 1776 | 23966 / 35040 | 0,005059 |
| `cortex-max` | C4 | 18,17 / 18,26 | 229,01 / 241,34 | 231,26 / 264,84 | 55,33 / 56,50 | 1058 / 1777 | 23966 / 35048 | 0,009052 |
| `cortex-new` | C1 | 22,05 / 15,15 | 37,67 / 65,76 | 75,28 / 67,74 | 44,60 / 65,50 | 1052 / 1788 | 23934 / 35040 | 0,005919 |
| `cortex-new` | C4 | 21,80 / 22,56 | 190,27 / 169,54 | 195,70 / 249,36 | 46,15 / 46,02 | 1052 / 1796 | 23934 / 35048 | 0,01015 |
| `cortex-tuned` | C1 | 21,78 / 15,18 | 38,41 / 65,54 | 75,86 / 67,03 | 28,20 / 65,50 | 1048 / 1786 | 23934 / 35040 | 0,002267 |
| `cortex-tuned` | C4 | 21,95 / 16,17 | 188,68 / 247,31 | 228,20 / 258,10 | 28,23 / 63,27 | 1048 / 1788 | 23934 / 35048 | 0,005861 |

### Interpretacja

W ośmiu parach C1 i ośmiu C4 wszystkie 4800 powtórzonych decyzji HTTP
było zgodnych. W trzech wybranych parach (`mini`, `nano-3ms-ab`, `cortex-tuned`)
oba poziomy współbieżności dały niższą medianę, niższy koszt CPU na żądanie,
mniejszy RSS i VRAM oraz większą przepustowość niż w odpowiadającym przebiegu
upstreamu. W Nano z oknem 3 ms przy C4 zysk przepustowości wyniósł 21,6%,
zużycie CPU na żądanie spadło o 73,5%, a RSS o 81,6%. Maksymalna różnica
prawdopodobieństwa w tej próbie wyniosła 0,01602, a ciągłego `score` 0,01243.

- `mini`, `nano` i `cortex-max` to początkowe wykonanie w BF16 bez tabeli.
  Rust i upstream działały w tej samej precyzji. Dopiero warianty `-new`
  wykorzystują fuzje BF16 i grupowanie krótkich wierszy Omni. Dla Nano C4
  dało to 130,15 wobec początkowych 53,26 żądania/s. W tym pomiarze wynik
  pozostawał poniżej 135,58 upstreamu. Także `cortex-new` przy C4 miał
  niższą przepustowość niż upstream. Te porównania zachowujemy jako **FAIL**
  kryterium szybkości.
- W `nano-tuned`, `nano-3ms-ab` i `cortex-tuned` Rust używa `--dtype auto`
  (FP16 Nano, BF16 Cortex), jawnej tabeli cuBLASLt i `BASAL_CUDA_SYNC=blocking`.
  Zmiany ustawień występują łącznie. Nie da się przypisać całej różnicy jednej
  opcji. Przykładowo przy C4 w `cortex-tuned` CPU spadło do 28,23 ms na żądanie,
  a przepustowość pozostała w pobliżu 22 żądań/s. Przepustowość upstreamu
  Cortex C4 w trzech próbach wahała się od 16,17 do 22,56. Przy C1 w tej
  rodzinie p95 pozostało gorsze w Rust. Dwa pytania jednego żądania wymagają
  w Cortex osobnych przejść. Przy C4 w `nano-tuned` p95 również było gorsze.
- `nano-tuned` używa okna 1 ms na powracających klientów, `nano-3ms-ab`
  wersji z 3 ms. Oddzielny pomiar bez uruchamiania upstreamu na współdzielonej
  karcie dał dla 3 ms i 1 ms odpowiednio 135,79 i 126,66 żądania/s przy C4,
  p95 33,03 i 39,64 ms. Przy C1 wyniki były zbliżone (82,41 i 82,35).
  Wszystkie zwrócone prawdopodobieństwa i wartości `score` były w tej kontroli
  identyczne. W archiwum są też wcześniejsze próby na współdzielonej karcie
  `nano-isolated` i `nano-spin`, bez osobnego pomiaru upstreamu.
- **GAP**. Ustawienia i warianty tego badania nie gwarantują poprawy na innym
  urządzeniu ani dla dłuższych żądań. Kolejność AB, krótki czas i zmienność
  między uruchomieniami ograniczają dokładność. Bez pomiarów wydajności HTTP dla
  pozostałych dziesięciu checkpointów, mediów, transferów z RAM i ruchu mieszanego.
  Nie mierzono czasu kosztownego pierwszego pobrania ani przepustowości dysku.
  Nie zmieniono automatycznie ustawień synchronizacji CUDA i nie wbudowano
  zmierzonych tabel w program.

## Kontrole kompilacji

Formatowanie, Clippy i Rustdoc z ostrzeżeniami jako błędami przeszły dla Linux,
Intel i CUDA. Przeszły też kontrola wyjątku `paste`, odczyt drzewa zależności
i actionlint. **FAIL** `cargo deny` zgłasza siedem problemów RustSec i cztery
wycofane wersje. Lista błędów jest taka sama jak dla `10e8efc2`. Nie aktualizowano
tych zależności w ramach portu. **GAP** dla Metal, uruchomienia Intel, wielu
urządzeń i innych rodzin GPU. Wszystkie pomiary GPU dotyczą architektury Ada.

## Archiwum i powtórzenie

Archiwum zawiera dane w `reports/upstream-305-2026-12-12/`. `input/` i `wide/`
zawierają wejścia, `refs/` referencje, `rust/` eksporty RTX 6000 Ada, `rtx4060/`
eksporty lokalne, `legacy/` kontrolę starszego modelu, `compare/` porównania,
`prompts/` sprawdzenie tokenizacji i masek, `perf/` narzędzia i obserwacje HTTP,
`tables/` tabele GEMM, `revisions.json` rewizje checkpointów.
Usunięto lokalne ścieżki i szczegóły maszyn. W `diagnostic/` są dane bramki, skrypt do ich odtworzenia oraz audyt
porównań z referencjami. Skrypty HTTP rozwiązują teraz
adres pętli zwrotnej z nazwy. W `method.json` zachowano oryginalne skróty
uruchamianych narzędzi. Wagi i binaria nie są częścią archiwum.

| Pole | Wartość |
|---|---|
| URI | `hf://buckets/itsoltech/basal-rs/measurements/upstream-305-2026-12-12/33b934090a4babe71d231d97f4c21cbee1b77a4d67f70a7c29c716d15afd9ab9/measurement-data.tar.gz` |
| SHA-256 | `33b934090a4babe71d231d97f4c21cbee1b77a4d67f70a7c29c716d15afd9ab9` |
| Rozmiar | 1 096 876 B |
| Ponowne pobranie z logowaniem i anonimowo | zgodna suma archiwum i 492/492 plików w obu kopiach |

Pobranie i kontrola w nowym katalogu, z katalogu głównego projektu

```bash
set -eu
hash=33b934090a4babe71d231d97f4c21cbee1b77a4d67f70a7c29c716d15afd9ab9
base=measurements/upstream-305-2026-12-12
mkdir -p .cache
dl=$(mktemp -d .cache/verify-305.XXXXXXXX)
hf buckets cp "hf://buckets/itsoltech/basal-rs/$base/$hash/measurement-data.tar.gz" "$dl/measurement-data.tar.gz"
echo "$hash  $dl/measurement-data.tar.gz" | sha256sum -c -
tar -xzf "$dl/measurement-data.tar.gz" -C "$dl"
(cd "$dl" && sha256sum -c SHA256SUMS)
d=$dl/reports/upstream-305-2026-12-12
python -B "$d/diagnostic/audit305.py" --measurement-artifacts "$d"
```

Dla wersji CUDA release, oryginalnego modelu w `.models/omni-2.0-nano`
i repozytorium upstream w `upstream/` można powtórzyć eksport tekstowy.
Do odtworzenia samej referencji potrzebne jest środowisko Pythona upstreamu.
W przypadku kopii bez Gita należy dodatkowo ustawić `BASAL_UPSTREAM_REVISION`.

```bash
export BASAL_UPSTREAM="$PWD/upstream"
m=.models/omni-2.0-nano
OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 OPENBLAS_NUM_THREADS=1 \
  python -B tools/reference/export_reference_v3.py --model "$m" --out "$dl/python" \
    --device cpu --dtype float32 --orders 1 --n 44 --cases "$d/wide/cases.jsonl" --exact-cases
target/release/basal export --model "$m" --inputs "$d/refs/nano-wide" \
  --batching tree --upstream --orders 1 --out "$dl/nano"
target/release/basal compare --a "$d/refs/nano-wide" --b "$dl/nano" --out "$dl/nano.json"
```

Dla sześciu pytań zastąp `--n 44 --cases "$d/wide/cases.jsonl"` przez
`--questions "$d/input/bench.jsonl" --cases "$d/input/systemone.jsonl"`.
Dla referencji strumieniowych dodaj `--cortex-stream-fp32`. Dla grafu wybierz
`--device cuda --mode fast-nocompile --dtype bfloat16`. Referencje z początku
pomiarów mają flagi masek, których nie zapisywał jeszcze eksport Rust.
Dzisiejsze `compare` wykrywa ten brak w historycznych plikach. Należy odróżnić
taką różnicę formatu od niezgodności promptów lub decyzji.

Przykład powtórzenia pomiaru HTTP dla Nano przy zgodnym GPU i wersji cuBLASLt.
Tabela powstała przez `basal gemm-search --model .models/omni-2.0-nano --dtype f16 --invariant --out nano-f16.json`.
Dla Cortex Max użyto `--dtype bf16 --m-classes 64,96,128,192,256,512`
i nazwy `cortex-table.json`. Katalog wyników i plik tabeli powinny być nowe.

```bash
test ! -e nano-f16.json
cp "$d/tables/nano-f16.json" nano-f16.json
python -B "$d/perf/warmopt.py" --model omni-2.0-nano --mode fast-nocompile \
  --orders 1 --clients 1 4 --schedule ab --threads 4 --warmup 4 --rounds 20 \
  --rust-dtype auto --blocking --gemm-table nano-f16.json \
  --measurement-artifacts "$d/input" --out "$dl/http" 2>"$dl/private.log"
```

Diagnostykę bramki można odtworzyć po pobraniu Cortex Max w tym samym
środowisku Pythona. Skrypt wymusza oba przebiegi przez zmianę progu wyłącznie
w diagnostyce, bez edycji checkoutu upstreamu.

```bash
PYTHONPATH="$PWD/tools/reference" OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 OPENBLAS_NUM_THREADS=1 \
  python -B "$d/diagnostic/gate.py" --model .models/cortex-1.0-max \
    --measurement-artifacts "$d/refs/cortex-wide"
```
