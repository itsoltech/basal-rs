# Cortex Max i Edge na Ada oraz dobór progów kaskady

12 grudnia 2026 r. · CUDA SM89 · kompilacje release

| Pytanie | Wynik | Decyzja |
|---|---|---|
| Czy wspólne uruchomienie projekcji gate/up pomaga Max? | **FAIL**. Przepustowość spadła o 4,2% przy jednym i 4,3% przy czterech klientach. | Odrzucamy wariant. |
| Czy szerszy kafel U1 pomaga Edge? | **SIGNAL**. Mediana spadła o ok. 0,5% na krótkich wejściach i 2,8% przy 251 tokenach. | Pozostaje eksperymentem na SM89. |
| Czy kaskada spełniła cel 5% błędów? | **FAIL**. 9 błędów na 151 odłożonych pytaniach przy 4 błędach samego Max. | Bez domyślnych progów. |

## Sprzęt i wersje

Współdzielona RTX 6000 Ada Generation 48 GiB miała na początku 14 246 MiB
wolnej pamięci. Nie zmienialiśmy zegarów ani obciążenia innych użytkowników.
Pomiary krótkich serii są wrażliwe na to obciążenie. Dodatkowe odczyty
Mini i sprawdzenie interfejsów wykonaliśmy na RTX 4060.

| Model | Rewizja |
|---|---|
| Remek/basal-cortex-1.0-max | `bfe9c840488f5faba16757440012a66891a6959e` |
| Remek/basal-cortex-1.0-edge | `568140b05c78e3a6af7da278cef1ac6e8c147c1e` |
| Remek/basal-2.0-mini | `cb81b32ce89b0b87e62fcdad28f0435e25c953f3` |

W archiwum `cortex/binaries.sha256` identyfikuje pięć lokalnych binariów.
Rewizje eksperymentalne pozostają lokalne. Archiwum pozwala sprawdzić
wyniki, lecz nie zawiera kodu ani binariów tych wariantów. Samo publiczne
repozytorium nie wystarcza do ponownego zbudowania eksperymentów.

| Nazwa | Rewizja Rust | Zmiana |
|---|---|---|
| base | `5e00efd9` | baza, odpowiednik `f7f7401a` po przeniesieniu na scalony ranking |
| v | `6abed2c7` | pominięcie nieużywanego wejścia V w drugim przejściu VarLoop |
| host | `8880e472` | v z opcjonalną tabelą osadzeń na CPU |
| pair | `7abe5c6b` | host ze wspólnym uruchomieniem gate/up z `388631ca` |
| u1 | `33635f3d` | v z kaflem U1 64 × 128 |

Dla Cortex użyliśmy `--dtype bf16 --orders 1 --gemm-table none` i trybu
`auto`. Eksporty korzystały z `--batching tree --upstream`.
Poza kontrolą BF16 włączyliśmy `BASAL_GEMMA_FP8=row`. Mini w FP16 korzystał
z tabel w `crates/basal-cli/gemm-tables/`. Na RTX 6000 Ada była to
`nvidia-rtx-6000-ada-generation--basal-1.5-mini--f16--cublaslt120901.json`,
a na RTX 4060 `nvidia-geforce-rtx-4060--basal-2.0-mini--f16--cublaslt120901.json`.

### Ograniczenia pamięci

Szacowany rozmiar wag Max z projekcjami FP8 wynosi około 13 811 MiB przed
aktywacjami i buforami roboczymi. Warianty host i pair z
`BASAL_CORTEX_HOST_EMBED=1` trzymają tabelę BF16 o wielkości 1920 MiB w RAM.
Na GPU przesyłają wybrane wiersze. Prototyp ma ograniczenia diagnostyczne.
Estymatory w `doctor` i benchmarku nadal przypisują tabelę do VRAM, a opis
backendu pomija flagę. Położenie tabeli wynika z opisanego tu wariantu.

**GAP.** Pełny Max BF16 w VRAM nie zmieścił się w dostępnym budżecie pamięci.
W kontrolach BF16 użyliśmy `--gemma-host-layers 34`. Nie mierzyliśmy różnicy
wydajności FP8 i BF16 ani samodzielnego wpływu przeniesienia tabeli.

## Zgodność z referencją i między wariantami

Dla [upstream 3.0.5](../upstream-305-2026-12-12/README.md) w rewizji
`88d44344` wykorzystaliśmy eksporty FP32 z `refs/`. W tabeli podajemy
zgodność wyboru po uśrednieniu rozkładu oraz maksymalną bezwzględną
różnicę logitu i maksymalną odległość całkowitej wariacji (TV) dla
`bench`. Nie stwierdziliśmy braków ani różnic tokenów.

| Eksport Rust w cortex/ | Referencja | Porządki | bench | systemone | Δ logitu | TV |
|---|---|---:|---:|---:|---:|---:|
| control, control-v, control-h | cortex-max-cpu-1 | 6 | 4/4 | 2/2 | 0,127487 | 0,004747 |
| max-a, max-b | cortex-wide | 49 | 43/44 | 5/5 | 1,485224 | 0,151841 |
| edge-a, u1-edge | edge-stream | 6 | 4/4 | 2/2 | 1,163657 | 0,018431 |
| edge-d | edge-stream | 6 | 4/4 | 2/2 | 0,73966 | 0,01306 |

Porównaliśmy pliki `bench.jsonl` i `systemone.jsonl` bajt po bajcie wewnątrz
każdej z trzech pierwszych grup. Zgodne były trzy kontrole BF16 (base, v,
host), oba warianty Max FP8 (host, pair) i oba Edge U1 fused (v, u1).
W `edge-d` użyliśmy dekompresji U1. Obliczenia różnią się od fused.
Brak pomiaru czasu tej ścieżki.

**Różnica względem FP32.** W `bench/40` Max FP8 w obu wariantach wybrał
Security team (0,585672) zamiast Priority queue (0,564657 w FP32).
Etykieta to Security team. Jeden przypadek nie pozwala wnioskować o jakości.
W `systemone` dla Max FP8 maksymalna różnica logitu wyniosła 4,234629,
a TV 0,012549.

## Max w HTTP

Porównaliśmy host (A) i pair (B) w kolejności A1, B1, B2, A2. Każdy nowy
proces obsługiwał najpierw jednego klienta (C1), potem czterech (C4).
Użyliśmy `POST /v1/basal`, trwałych połączeń, FIFO,
`--no-prefix-cache --long-tokens 0 --state-cache-mb 0 --context-overflow refuse`
bez cache odpowiedzi. Rayon, OMP i MKL miały po 4 wątki, OpenBLAS jeden.

Każdy klient po 4 cyklach rozgrzewki wykonał 20 cykli po 5 przypadków
z `input/bench.jsonl` i `input/systemone.jsonl` archiwum upstream 3.0.5.
Kolejność była przesunięta o indeks klienta. Czas obejmuje wysłanie i pełny
odczyt odpowiedzi. Łączymy obie serie każdego wariantu, dla p95 wybieramy
obserwację o numerze zaokrąglonym w górę z 0,95 × N. Przepustowość to
liczba żądań podzielona przez sumę czasów ściennych serii. Czasy w ms.

| Tryb | N | Żądania/s | Mediana | p95 | multi mediana | multi p95 | CPU/żądanie |
|---|---:|---:|---:|---:|---:|---:|---:|
| A C1 | 200 | 20,927 | 39,995 | 79,101 | 79,012 | 79,541 | 47,350 |
| B C1 | 200 | 20,043 | 41,625 | 82,437 | 82,394 | 82,840 | 49,250 |
| A C4 | 800 | 21,338 | 195,021 | 196,249 | 195,294 | 234,788 | 47,225 |
| B C4 | 800 | 20,427 | 203,599 | 243,996 | 204,223 | 245,185 | 49,312 |

W obu seriach B przepustowość była niższa od obu serii A. Przy C4 p95
wariantu B wyniosło osobno 244,00 i 205,54 ms, a A 195,56 i 196,94 ms.
Szczyt procesu próbkowany przez NVML co 100 ms wyniósł 12 892 MiB VRAM
w obu wariantach. Maksymalne RSS było bliskie 2965 MiB. Pomiar pomija
ładowanie i może nie wykryć krótkich szczytów.

W 2000 żądaniach otrzymaliśmy dla każdego przypadku identyczne rozkłady,
odczyty i liczby tokenów. Przy A C1 najwolniejsze pojedyncze pytanie
zajęło 42,36 ms, a najszybsze `multi` 78,21 ms. Dwa pytania `multi`
tworzą dwa osobne wiersze o długościach 104 i 91 tokenów.

### Profil CUDA i drugi przebieg

Nsight Systems z `-t cuda --sample=none --cpuctxsw=none` objął
`bench-requests --reps 5` na `max-req.jsonl`. Z rozgrzewką dało to
12 promptów i 576 wywołań `gemma_scale_bf16` (12 × 48 warstw, P1).
Pierwsze wejście bez pola `model` zostało odrzucone przed pomiarem.
W archiwum jest poprawione wejście.

Osobno przy eksporcie `cortex-max-cpu-1` zmieniliśmy w kopii metadanych
`default_exit_tau` z 0,8 na 1,0 i użyliśmy `--no-calibration`.
Licznik potwierdził drugi przebieg (8 × 72 warstwy, P2).
Eksporty `max-p2-host` i `max-p2-pair` były bajtowo zgodne.
Próba diagnostyczna nie odzwierciedla częstości P2 w ruchu użytkowników.

Od początku pierwszego do końca ostatniego `gemma_scale_bf16` mierzyliśmy
łączny czas i czas bez zarejestrowanych kerneli, kopii CUDA i memset.
Suma czasu projekcji obejmuje `gemma_fp8_mm` i `gemma_fp8_gate_up`.

| Profil | Kernele | Przedział w ms | Bez zdarzeń w ms | Projekcje FP8 w ms |
|---|---:|---:|---:|---:|
| P1 host | 18 428 | 472,246 | 23,390 | 347,342 |
| P1 pair | 17 900 | 494,384 | 23,717 | 368,385 |
| P2 host | 56 432 | 628,596 | 74,868 | 358,636 |
| P2 pair | 55 888 | 651,289 | 74,699 | 382,170 |

Wspólne uruchomienie usunęło 528 wywołań w P1 i 544 w próbie P2.
Sam wzrost czasu projekcji przy P1 wyniósł 21,0 ms. W profilu P1 host
przerwy stanowiły około 5% przedziału. To górna granica zysku z samego
usunięcia tych przerw. Część wynika z zależności między GPU a CPU.
Nie wdrożyliśmy CUDA Graphs ani łączenia wierszy w jeden GEMM.
Różne długości i bramka P1/P2 utrudniają użycie jednego grafu, a wspólna
macierz zmieniłaby kształt mnożenia. Nie ma pomiaru zysku tych dwóch technik.

## Edge i krótkie projekcje U1

Dla `BASAL_U1_GEMM=fused` wariant u1 zastępuje kafel 64 × 64 przez
64 × 128 z ośmioma warpami. Dotyczy SM89, formatu Edge, M od 65 do
256 i wymiarów projekcji gate/up N = 15 360, K = 3840. Zachowano
kolejność redukcji. Porównaliśmy v, u1, u1, v przez
`bench-requests --batching tree --reps 32` na `edge-req.jsonl` bez HTTP.
Na przypadek i wariant przypadają dwie rozgrzewki oraz 64 pomiary.

| Wejście | Tokeny | v mediana / p95 w ms | u1 mediana / p95 w ms |
|---|---:|---:|---:|
| dept | 104 | 39,059 / 39,267 | 38,866 / 39,029 |
| received | 91 | 38,436 / 38,648 | 38,218 / 38,346 |
| multi | 104 + 91 | 77,494 / 78,012 | 77,077 / 77,235 |
| massive-pl-test-9632 | 251 | 63,222 / 64,767 | 61,475 / 63,217 |

Zapisane odpowiedzi z rozgrzewki i liczby tokenów były zgodne.
Próba obejmuje tylko cztery przypadki. Dla 251 tokenów nie mamy
osobnego eksportu logitów FP32. Nie kwalifikuje to całego zakresu M
ani innych kart do domyślnego użycia nowego kafla.

## Mini → Edge → Max → człowiek

**Cel 5% nie został spełniony na odłożonych danych.** Na 149 przykładach
użytych do wyboru progów kaskada popełniła 5 błędów (3,36%). Na 151
przykładach oceny popełniła 9 (5,96%). Wszystkie decyzje zostały przyjęte
automatycznie. Oszczędność czasu wynikała głównie z kończenia pracy na Mini.

### Dane i metoda

Użyliśmy 300 polskich poleceń z publicznego MASSIVE 1.1. Każde ma trzy zgodne
oceny intencji. Wybraliśmy ręcznie 30 przykładów z każdej z 10 intencji.
Wykluczyliśmy 200 ID z wcześniejszego pomiaru `choice-sets`. Pytanie
`choice` dotyczy intencji użytkownika. Kolejność opcji i ich polskie opisy
są stałe. Model dostaje oryginalną wypowiedź i pytanie, bez złotej etykiety,
numeru grupy i podziału danych.

Powiązane teksty pozostały razem w 122 grupach. Przed porównaniem predykcji
z etykietami podzieliliśmy grupy według intencji. Dla każdej klasy kolejność
wyznacza SHA-256 napisu `basal-1/` połączonego z identyfikatorem grupy.
Zachowujemy pierwszą kombinację grup dającą daną liczebność podczas
kolejnego dodawania grup do osiągalnych sum. Do doboru progów bierzemy
liczebność najbliższą 15, w remisie mniejszą. Otrzymaliśmy 64 grupy
w `fit` i 58 rozłącznych grup w `holdout`. Tylko dla `qa_definition`
podział wynosi 14 i 16 zamiast 15 i 15.

Modele uruchamialiśmy kolejno na tej samej RTX 6000 Ada. Każdy dostał
wszystkie 300 żądań w tej samej kolejności, po pięciu rozgrzewkach.
Jeden klient HTTP/1.1 z trwałym połączeniem mierzył czas od wysłania
`POST /v1/basal` do odczytu ostatniego bajtu. Użyto FIFO, jednego porządku,
bez cache odpowiedzi, prefiksów i stanu oraz bez długiego toru. Każda
odpowiedź zawierała dziesięć opcji w oryginalnej kolejności. Sprawdziliśmy
sumę rozkładu, wybraną opcję i maksimum bez zaokrąglania.

| Model | Wersja i konfiguracja | Mediana pojedynczego odczytu w ms |
|---|---|---:|
| Remek/basal-2.0-mini | `5e00efd9`, FP16, stała tabela GEMM | 7,73 |
| Remek/basal-cortex-1.0-edge | `6abed2c7`, row FP8 i U1 fused | 66,63 |
| Remek/basal-cortex-1.0-max | `8880e472`, row FP8, tabela osadzeń w RAM | 57,18 |

Wszystkie mediany pochodzą z 300 odczytów. W dalszych tabelach czas to
średnia **suma czasów modeli na wybranej ścieżce**. Odtworzenie offline
jest możliwe, ponieważ kolejny model dostaje pierwotne pytanie i stan.
Nie zmierzyliśmy wspólnego serwera z trzema modelami w pamięci. Suma pomija
koszt koordynacji i współbieżności, zawiera za to osobny transport HTTP
każdego modelu. Rzeczywiste czasy człowieka i koszt zmiany załadowanego
modelu są nieznane.

### Wybór progów

[Narzędzie do doboru progów](../../tools/perf/fit-cascade.md) sprawdziło
1000 kombinacji na `fit`. Na każdym poziomie przyjmuje wynik, gdy maksimum
rozkładu jest co najmniej równe progowi. Minimalizuje sumę czasów modeli
z umowną karą 1000 ms za każdą ręczną ocenę wśród konfiguracji spełniających
zadany empiryczny limit błędów automatycznych. Wybraliśmy 5% jako główny cel
eksploracyjny oraz 1% i 10% do porównania. Wszystkie trzy wartości i karę
ustalono przed analizą trafności. Publiczne pliki `fit-*.json` zawierają
pełną precyzję progów. W tabeli wartości są zaokrąglone.

| Cel | Progi Mini / Edge / Max | Błędy na fit | Błędy na holdout | Wynik na holdout |
|---|---|---:|---:|---|
| 5% | 0,43881 / 0,47941 / 0,54656 | 5/149 | 9/151 | **FAIL** 5,96% |
| 1% | 0,68444 / 0,47941 / 0,54656 | 1/149 | 5/151 | **FAIL** 3,31% |
| 10% | 0,43881 / 0,47941 / 0,54656 | 5/149 | 9/151 | 5,96%, poniżej celu w tej próbie |

Przy celu 5% już sam Mini spełniał warunek na `fit`. Wszystkie 149 odczytów
przeszło jego najniższy próg z siatki. Parametry Edge i Max rozstrzygnęła
kolejność remisów. Nie było na tej ścieżce obserwacji pozwalających
oszacować skuteczność dalszej eskalacji.

### Porównanie na 151 odłożonych przykładach

Liczby pod nazwami modeli oznaczają decyzje zakończone na danym poziomie.
Trafność liczymy tylko wśród decyzji automatycznych. Kolumna czasu pomija
umowną karę za ręczny przegląd.

| Polityka | Mini | Edge | Max | Człowiek | Trafność | Średnio ms |
|---|---:|---:|---:|---:|---:|---:|
| zawsze Mini | 151 | 0 | 0 | 0 | 142/151 | 7,73 |
| zawsze Edge | 0 | 151 | 0 | 0 | 147/151 | 68,98 |
| zawsze Max | 0 | 0 | 151 | 0 | 147/151 | 60,79 |
| dobór dla 5% lub 10% | 150 | 0 | 1 | 0 | 142/151 | 9,16 |
| dobór dla 1% | 140 | 10 | 1 | 0 | 146/151 | 13,76 |
| ilustracja 0,92 / 0,90 / 0,90 | 43 | 97 | 2 | 9 | 142/142 | 64,29 |

Przy celu 5% porównaliśmy też modele, które mogą pojedynczo skierować
pytanie do człowieka. Mini odroczył jedną decyzję i pomylił się 8 razy
na 150 przyjętych (5,33%). Edge odroczył jedną i pomylił się 3 razy
na 150 (2,00%). Max przyjął wszystkie, z 4 błędami (2,65%).
Po dodaniu umownej kary 1000 ms średni koszt wyniósł odpowiednio
14,35, 75,61 i 60,79 ms. Wartość kary ma znaczenie przy porównywaniu
wariantów o różnej liczbie odroczeń.

Ostatni wiersz to dodatkowe porównanie opisowe po obejrzeniu wyników.
Używa progów z wcześniejszego przykładu, bez przeszukiwania siatki. W tym
wariancie 108 pytań dotarło do Edge, 11 do Max, a 9 wymagało oceny człowieka.
Brak błędów w 142 przyjętych odpowiedziach wymaga potwierdzenia na nowych
danych. Suma czasów modeli była wyższa niż przy użyciu wyłącznie Max.

Wariant 5% zużył 15,07% sumy czasów samego Max. Jedyne pytanie przekazane
dalej dotyczyło radia. Żaden z trzech modeli nie wybrał poprawnej etykiety.
Wszystkie pomyłki Mini na odłożonych przykładach dotyczą muzyki (8) lub
radia (1). Max pomylił się przy muzyce raz i przy radiu trzy razy.
Na RTX 4060 z osobną tabelą GEMM Mini zwrócił te same wybory
w 300 przypadkach. Rozkłady różniły się w 300/300 przypadków, maksymalnie
o 0,004059 na opcję. Progi pozostają związane z konkretnym wykonaniem.

Przy stałych progach wariantu 5% wykonaliśmy 10 000 losowań ze zwracaniem
całych grup oceny, po 58 grup. Parowaliśmy decyzje modeli dla tych samych
wierszy. Przedział percentylowy 2,5–97,5% dla różnicy trafności kaskada minus
Max wyniósł od −8,80 do +1,24 pkt proc. Dla ilorazu sum czasów otrzymaliśmy
12,59–19,32%. To opis zmienności próby przy stałym podziale i odczytach.
Nie obejmuje ponownego wyboru progów, zmienności obciążenia ani niepewności
związanej z doborem samych przykładów.

**Decyzja.** Nie ustawiamy żadnego z tych profili jako domyślnego.
Wyniki dotyczą ręcznie dobranych polskich intencji. Nie wykluczają
wcześniejszego kontaktu modeli z danymi. Nie badano błędów operatora,
odmów silnika, awarii ani ruchu produkcyjnego. Kalibracja pojedynczego
modelu nie certyfikuje kaskady po selekcji pytań. Dla badanych trybów
FP8 i U1 zachowano dostępne temperatury bez gwarancji zgodności kalibracji.

### Źródła i prawa do materiału

[MASSIVE 1.1](https://huggingface.co/datasets/AmazonScience/massive/tree/ff6bd8e4b27c3543e4f8fe2108f32bb95a6f8740),
Copyright Amazon.com Inc. or its affiliates,
[Jack FitzGerald i in. (2022)](https://arxiv.org/abs/2204.08582).
Zbiór powstał z lokalizacji [SLURP](https://aclanthology.org/2020.emnlp-main.588/)
(Emanuele Bastianelli, Andrea Vanzo, Paweł Świętojański, Verena Rieser, 2020).
Oba źródła są udostępniane na [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Zachowaliśmy wypowiedzi i klucze intencji z części testowej pl-PL.
Dobór, grupowanie, podział, pytanie i polskie opisy opcji są opracowaniem
na potrzeby pomiaru. Przy redystrybucji zachowaj informacje o autorach,
źródłach, zmianach i licencji wraz z `CORPUS.md`, `NOTICE.md`, `CITATION.md`
i `LICENSE` z katalogu `routing/massive/`.

## Granice natywnego routingu

Na RTX 4060 ponowiliśmy pomiar z [raportu o dwóch modelach Mini](../cascade-edge-2026-12-12/README.md)
po zmianie walidacji HTTP, CLI i MCP w `665ff7f9`. Porównaliśmy odpowiedzi,
ślady i `usage` poza `latency_ms` z `routing/probe4.json`. Zgodne było
36 wyników w 9 wywołaniach trzech aliasów oraz 42 wyniki w 10 bezpośrednich
wywołaniach. Sprawdzenie OpenAPI objęło 11 odpowiedzi.

Powtórzony klucz pytania dał HTTP 422 i kod wyjścia 1 w CLI. CLI odmówiło
również `--value` z pustym wyjściem. MCP zgłosił błąd jednego wywołania
z powtórzonym polem. Kolejne wywołanie tej samej sesji zwróciło abstencję.
Przekroczenie terminu dało HTTP 504. Przy sześciu klientach z 18 żądań
dwa zakończyły się HTTP 200, a 16 odmową HTTP 503 z `Retry-After: 1`.
To obserwacja przy konkretnych limitach. Udział odmów zależy od czasu
przybycia żądań. Nie jest to pomiar przepustowości kaskady trzech modeli.

## Dane i odtworzenie

Publiczne archiwum ma 330 847 bajtów. Po pobraniu z autoryzacją i anonimowo
potwierdzono sumę archiwum oraz 79/79 sum w każdej kopii.

- URI `hf://buckets/itsoltech/basal-rs/measurements/cortex-routing-2026-12-12/0aa0b6072066e46808034bc2c0f19cceabe5e60b3b16c1677b846f853e8fc4e3/measurement-data.tar.gz`
- SHA-256 `0aa0b6072066e46808034bc2c0f19cceabe5e60b3b16c1677b846f853e8fc4e3`

W katalogu głównym repozytorium z `basal` w PATH wykonaj poniższe polecenia.
Pobierają dane do nowego katalogu. Kopia anonimowa pozwoliła odtworzyć
bajtowo trzy wyniki doboru progów i wynik losowania grup. Do porównania
bajtowego użyj CPythona 3.14.8, jak w pomiarze. Inne wersje mogą różnić
się ostatnimi cyframi sum w `paired.json`, zwłaszcza przed zmianą algorytmu
`sum()` w CPythonie 3.12.

```bash
set -eu
dl=$(mktemp -d)
hf=hf
if [ -x "$HOME/.local/bin/hf" ]; then hf="$HOME/.local/bin/hf"; fi
sha=0aa0b6072066e46808034bc2c0f19cceabe5e60b3b16c1677b846f853e8fc4e3
uri=hf://buckets/itsoltech/basal-rs/measurements/cortex-routing-2026-12-12
"$hf" buckets cp "$uri/$sha/measurement-data.tar.gz" "$dl/measurement-data.tar.gz"
(
  cd "$dl"
  echo "$sha  measurement-data.tar.gz" | sha256sum -c -
  tar -xzf measurement-data.tar.gz
  sha256sum -c SHA256SUMS
)
d="$dl/reports/cortex-routing-2026-12-12"
basal compare --a "$d/cortex/max-a" --b "$d/cortex/max-b" --out "$dl/max.json"
basal compare --a "$d/cortex/edge-a" --b "$d/cortex/u1-edge" --out "$dl/edge.json"
for t in 01 05 10; do
  python3 tools/perf/fit-cascade.py --measurement-artifacts "$d/routing" \
    --max-error "0.$t" --review-ms 1000 --out "$dl/fit-$t.json"
  cmp "$dl/fit-$t.json" "$d/routing/fit-$t.json"
done
python3 "$d/routing/paired.py" --measurement-artifacts "$d/routing" --out "$dl/paired.json"
cmp "$dl/paired.json" "$d/routing/paired.json"
```

- `reports/cortex-routing-2026-12-12/cortex/` zawiera eksporty i porównania
  z tabeli, porównanie diagnostyczne P2, serie HTTP `a1-c1.json` do
  `b2-c4.json`, profile zbiorcze `*-summary.json`, wejścia `*-req.jsonl`
  i pomiary `tile-*.json`. W seriach HTTP `requests` podaje indeks klienta,
  nazwę przypadku, start względem początku serii w ns, czas w ns i indeks
  odpowiedzi. Porównanie z FP32 wymaga osobnego archiwum upstream 3.0.5.
  W `basal compare` jako `--a` wskaż odpowiedni katalog z `refs/`, jako
  `--b` eksport Rust. Osiem takich porównań powtórzono na pobranej kopii.
- `reports/cortex-routing-2026-12-12/routing/` zawiera odczyty poszczególnych
  modeli, `scores.jsonl` z grupami i podziałem, `fit-*.json`, `illustration.json`,
  `paired.py`, `paired.json` i podsumowanie kontroli interfejsów `boundaries.json`.
  Podkatalog `massive/` zawiera korpus, wybór grup, licencję i opis odtworzenia.
  Archiwum nie zawiera wag, binariów, prywatnych logów ani surowych profili.
