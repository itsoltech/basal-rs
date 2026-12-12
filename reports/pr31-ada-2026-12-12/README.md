# PR #31 na RTX 6000 Ada, 12 grudnia 2026

## Warunki

- Porównano wersję A sprzed poprawek (`9de34077`, kod w `83a1136f`)
  i B po przeglądzie (`145bba54`, kod w `d7bea43e`). Między binarkami
  a wskazanymi wersjami PR zmieniały się tylko raporty i dokumentacja.
  To te same binarki CUDA SM89, których użyto w [pomiarach na RTX 4060](../review-31-2026-12-12/README.md).
- NVIDIA RTX 6000 Ada Generation, sterownik 580.159.03, limit 300 W.
  Zegar SM w 250 próbkach obejmujących też przerwy wynosił 210–2775 MHz.
  Nie blokowano zegara ani nie zatrzymywano innych usług. Przed każdym
  przebiegiem HTTP Mini było wolne 14 246 MiB pamięci GPU.
  Podczas części pierwszej serii pobierano i sprawdzano pliki Cortex.
  Druga seria odbyła się już po pobraniu wag.
- Modele `Remek/basal-2.0-mini` w rewizji `cb81b32ce89b0b87e62fcdad28f0435e25c953f3`
  i `Remek/basal-cortex-1.0-edge` w rewizji `568140b05c78e3a6af7da278cef1ac6e8c147c1e`.
  Wyniki porównano z zapisanymi wcześniej referencjami FP32 upstream
  [3.0.5](https://github.com/rkinas/basal/tree/88d443447eb8bdf759ba9cd68100082a95e9db10).

## Mini FP16 przez HTTP

Każda seria obejmuje osiem osobnych uruchomień serwera w kolejności
A–B–B–A, B–A–A–B. Ustawiono FIFO, `--orders 1`, tryb `auto`, po cztery
wątki Rayon, MKL i OMP oraz jeden OpenBLAS. Wyłączono osobną kolejkę dla
długich żądań i cache prefiksów, stanu oraz odpowiedzi. Każdy klient
czekał na całą odpowiedź HTTP 200 na tym samym połączeniu lokalnym
z `/v1/basal`. Nie uwzględniano uruchamiania serwera ani rozgrzewki.

W każdym procesie wykonano sześć par rund z czterema klientami.
Najpierw 96 rankingów z trzema produktami (`chunk: 2`, `limit: 2`,
`top: 2`, `trace: true`), potem 96 krótkich żądań z pytaniami
`choice` i `noul`. Każdy ranking wymagał trzech podżądań i 555 tokenów
wejściowych. Na koniec zmierzono 48 rankingów z jednym klientem i 192
z ośmioma. Każdą fazę poprzedzały dwa cykle wszystkich wejść na klienta.

Przepustowość to liczba odpowiedzi podzielona przez sumę czasów faz.
P95 pochodzi ze wszystkich czasów w danym wariancie, od rozpoczęcia
wysyłki do końca odczytu. Czas CPU obejmuje proces serwera.

### Dobór GEMM przy uruchomieniu, `--gemm-table none`

| Ruch | Żądania na wariant | Żądania/s A → B | Zmiana | P95 w ms A → B | CPU w ms na żądanie A → B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ranking, 1 klient | 192 | 61,59 → 62,45 | +1,40% | 16,93 → 16,92 | 15,99 → 15,68 |
| Ranking, 4 klienci | 2304 | 111,78 → 115,03 | +2,90% | 44,30 → 39,33 | 9,42 → 9,21 |
| Ranking, 8 klientów | 768 | 206,87 → 202,11 | -2,30% | 45,72 → 45,21 | 5,33 → 5,49 |
| Krótki tekst, 4 klienci | 2304 | 189,72 → 191,95 | +1,18% | 23,61 → 23,11 | 5,45 → 5,44 |

W obu wersjach serwer dobierał algorytmy cuBLASLt w czasie pracy.
Dla tych samych wejść nawet w jednym procesie występowały różne
prawdopodobieństwa. Największy rozstęp dla jednego wejścia
sięgał 0,001664 dla składowych rankingu i 0,002770 dla krótkich pytań.
Ranking zawsze zwracał `shell` i `coat` w tej kolejności. Etykiety
`choice`, strona progu 0,5 dla `noul` i liczniki użycia bez czasu
były zgodne. Ta seria nie potwierdza zgodności bitowej.

### Wspólna tabela GEMM

Użyto bez zmian [tabeli RTX 6000 Ada dla Mini 1.5](../../crates/basal-cli/gemm-tables/nvidia-rtx-6000-ada-generation--basal-1.5-mini--f16--cublaslt120901.json)
przez jawne `--gemm-table`. Mini 2.0 ma te same cztery kształty macierzy
projekcji. Tabela zawiera 100 wpisów FP16 dla cuBLASLt 12.9.1 i ustala
jeden algorytm na kształt wag niezależnie od wielkości partii.

| Ruch | Żądania na wariant | Żądania/s A → B | Zmiana | P95 w ms A → B | CPU w ms na żądanie A → B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ranking, 1 klient | 192 | 64,20 → 64,17 | -0,06% | 16,10 → 15,97 | 15,21 → 15,16 |
| Ranking, 4 klienci | 2304 | 116,10 → 117,17 | +0,92% | 38,97 → 38,62 | 9,14 → 9,05 |
| Ranking, 8 klientów | 768 | 194,38 → 194,89 | +0,26% | 47,35 → 46,71 | 5,68 → 5,69 |
| Krótki tekst, 4 klienci | 2304 | 196,31 → 198,50 | +1,12% | 25,53 → 22,49 | 5,30 → 5,25 |

Przy stałej tabeli we wszystkich ośmiu przebiegach dla każdego wejścia
był jeden wariant `answers`. Zgadzały się również liczniki `usage`
po usunięciu `latency_ms`. Łącznie porównano 11 136 odpowiedzi z tabelą
i tyle samo bez niej. Szczytowy zaobserwowany przyrost VRAM z tabelą
wyniósł 3651 MiB w obu wersjach. Próbkowanie co 100 ms i na granicach faz
mogło pominąć krótkie skoki. Licznik obejmuje całą kartę.

Spadek o 14,35% i 2,43% dla czterech klientów z RTX 4060 nie powtórzył
się w łącznym wyniku na RTX 6000 Ada. Przy stałej tabeli dla czterech
klientów w części A–B–B–A było +2,28%, a w B–A–A–B −0,49%. Przy ośmiu
klientach odpowiednio +3,01% i −2,14%. Bez tabeli przy ośmiu klientach
spadek pojawił się w obu częściach (−1,43% i −3,09%). Różnice tych
rozmiarów przy zmiennym zegarze i współdzielonej karcie nie rozstrzygają
o zmianie wydajności na innych obciążeniach. Do porównań wymagających
identycznych liczb należy używać wspólnej tabeli.

## Mini FP32 i kalibracja

Zbiór z [wcześniejszej weryfikacji](../review-31-2026-12-12/README.md)
zawiera 15 żądań z 32 pytaniami i osobne żądanie z remisem `act`.
Użyto `basal export --dtype f32 --orders 1 --gemm-table none --batching tree --upstream`
oraz `basal compare`. W obu wariantach wczytania plików eksporty A i B dla
tego samego wariantu były identyczne bajtowo.

- **Katalog lokalny**, używany również w pomiarach HTTP. Silnik nie mógł
  potwierdzić powiązania progów z checkpointem. Zachował temperatury.
  W obu wersjach względem referencji różniło się 17 porównań `calibration`
  i jedno `max_error`. Wybór odpowiedzi pozostał zgodny.
- **Migawka Hugging Face.** Zweryfikowano identyfikatory wszystkich ośmiu
  plików i odtworzono migawkę przez `snapshot_download`. W obu wersjach
  decyzje dla 32/32 pytań i porównane pola kalibracji zgadzały się
  z referencją. Maksymalna różnica prawdopodobieństwa wyniosła
  4,143 × 10⁻⁶. W osobnym przykładzie remisu obie wersje wybrały
  pierwszą akcję, zgodnie z upstream. Na tej karcie wcześniejszy błąd
  zaokrąglenia w A nie wystąpił.

## Cortex 1.0 Edge

Wykorzystano `BASAL_U1_GEMM=fused`, BF16, jedną kolejność, `--batching tree`
i `--gemm-table none` dla eksportu. Warianty 32 i 48 oznaczają liczbę
pierwszych warstw z MLP w RAM (`--gemma-host-layers`). Wariant FP8 używał
`BASAL_GEMMA_FP8=row` bez przenoszenia wag. Punktem odniesienia był
[wcześniejszy eksport edge-stream](../upstream-305-2026-12-12/README.md)
z VarLoopForward upstream i dekwantyzacją U1 w FP32. Porównano cztery
przypadki bench i dwa pytania w jednym żądaniu. Maksima obejmują cały
zestaw, Δp oznacza różnicę prawdopodobieństwa przed kalibracją.

### Działanie serwera

- **48 warstw.** A po wczytaniu modelu przerwał start z komunikatem
  `VarLoop projection mode differs from the loaded backend`. B osiągnął
  gotowość, zwrócił HTTP 200 na `/v1/basal` i obie decyzje zgodne z FP32.
  W `/v1/models` zwrócił `fused_u1: true`, `quant.u1_gemm: "fused"` oraz
  listę wszystkich 17 indeksów U1 w `varloop_options.basal_rs.u1_host_mlp_layers`.
  Mechanizm uwagi nadal działał na GPU. Błąd A dotyczył startu serwera, eksport z CLI działał.
- **32 warstwy.** Oba serwery zwróciły HTTP 200, identyczne odpowiedzi
  i liczniki po pominięciu czasu. W A brakowało informacji o przeniesionych
  MLP U1. B podał dziewięć właściwych indeksów (1–4 i 6–10).
  Skrót planu pozostaje taki sam dla 32 i 48 warstw. Konfiguracje odróżnia
  `varloop_options`, uwzględniane w [sygnaturze reguł](../../crates/basal-core/src/rules.rs).
- Zgodnie z oczekiwaniem przy obu ustawieniach B zachował oznaczenie
  `unvalidated` i nie ogłosił certyfikatów z pliku niedopasowanego do
  wykonania U1. Sprawdzono rzeczywiste metadane i odpowiedzi. Nie dopasowywano
  nowej kalibracji ani nie mierzono przepustowości przenoszenia wag.

### Eksporty i porównania z FP32

| Konfiguracja B | Zgodne decyzje | Maks. Δ logitu | Maks. Δp | Maks. Δp po kalibracji |
| --- | ---: | ---: | ---: | ---: |
| U1, 32 MLP w RAM | 6/6 | 0,10415 | 0,005006 | 0,005662 |
| U1, 48 MLP w RAM | 6/6 | 0,14877 | 0,004137 | 0,004870 |
| U1 z FP8 row, wszystkie warstwy na GPU | 6/6 | 1,16366 | 0,018431 | 0,019413 |

W każdej z trzech konfiguracji pliki `bench.jsonl` i `systemone.jsonl`
były identyczne bajtowo między A i B. FP8 dało największe odchylenia
od referencji. Zgodność sześciu decyzji nie przesądza o jakości na
większym korpusie. Nie mierzono przepustowości Cortex ani pamięci samych
buforów MLP. Próbki użycia GPU dotyczą całej karty.

## Dane i odtworzenie

- URI `hf://buckets/itsoltech/basal-rs/measurements/pr31-ada-2026-12-12/497412a3b4b2be1dfee7c73be71a2c232d270b14222dedd7427a64424e534306/measurement-data.tar.gz`
- SHA-256 `497412a3b4b2be1dfee7c73be71a2c232d270b14222dedd7427a64424e534306`
- Po pobraniu z autoryzacją i anonimowo sprawdzono SHA-256 archiwum
  oraz wszystkie 283 wpisy w `SHA256SUMS`.

Po [pobraniu i weryfikacji archiwum](../../docs/MEASUREMENT_ARTIFACTS.md)
dane są w `reports/pr31-ada-2026-12-12/`.

- `versions.json` zawiera identyfikatory wersji i sumy binarek oraz tabeli.
  `inputs.json` zawiera treść pięciu żądań HTTP dla Mini.
  W `device.json` są próbki parametrów karty obejmujące część sesji.
- `mini/` i `fixed/` zawierają odpowiednio ruch bez tabeli i ze stałą
  tabelą. Podkatalogi 1–8 odpowiadają kolejnym uruchomieniom.
  W `summary.json` wartości `before` i `after` to kolejno żądania/s, p95
  w ms, czas CPU w ms na odpowiedź, maksymalny próbkowany przyrost VRAM
  w MiB i liczba żądań. `series` podaje żądania/s kolejnych procesów.
  W `drift.json` zapisano wszystkie zaobserwowane decyzje i rozstępy liczb.
- W plikach faz `requests` zawiera numer klienta, klucz wejścia,
  początek od fazy i czas w ns oraz indeks wariantu w `answers`.
  `tokens` zawiera `usage` bez `latency_ms`.
- `api/` zawiera referencje Mini FP32 `fp32` i `tie`, eksporty A i B,
  w tym `snap-*` dla migawki. `edge/` zawiera referencję Cortex,
  eksporty oraz metadane i odpowiedzi z działających serwerów.
  `compare/` zawiera wyniki `basal compare`.

Z katalogu danych można ponowić porównania. Zmienna `EDGE` wskazuje
katalog podanej rewizji Cortex.

```sh
basal compare --a api/fp32 --b api/snap-fp32-B --out api.json
basal compare --a edge/reference --b edge/all-B --out all.json
BASAL_U1_GEMM=fused basal export --model "$EDGE" --dtype bf16 \
  --orders 1 --batching tree --gemm-table none --gemma-host-layers 48 \
  --upstream --inputs edge/reference --out replay
basal compare --a edge/reference --b replay --out replay.json
```
