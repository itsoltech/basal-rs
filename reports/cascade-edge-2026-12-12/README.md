# Kaskady na RTX 4060 i dwa eksperymenty Cortex Edge na RTX 6000 Ada

12 grudnia 2026 r. Obie serie używają kompilacji release CUDA dla SM89.
Bazą jest `0a398cf3` z [pomiarami rankingu](../rank-305-2026-12-12/README.md).
Binarka bazowa pochodzi z `69f5549a`. Drzewo `crates/` jest w obu wersjach identyczne.
Kaskady i zmiany w Cortex mierzono osobno.

- **Kaskada** rozstrzygnęła jedno z pięciu pytań na pierwszym poziomie,
  przekazała pozostałe cztery drugiemu modelowi i oznaczyła jego cztery
  propozycje do oceny przez człowieka. Mediana czasu HTTP wyniosła 72,12 ms.
  Gdy pierwszy model rozstrzygał wszystkie pytania, mediana wyniosła 30,43 ms.
- **Cortex Edge** zachował identyczne bajty eksportów. Pominięcie nieużywanego
  wejścia V zmniejszyło liczbę wywołań kerneli o 1,93% przy wymuszonym drugim
  przebiegu. Domyślna konfiguracja kończyła obliczenia po pierwszym przebiegu.
  Nie ma podstaw do deklarowania przyspieszenia w tym profilu.

## Natywny routing v1

[Kontrakt kaskad](../../docs/ROUTING.md) opisuje obsługiwane pytania, progi,
znaczenie abstencji i weryfikację sygnatury. Wersja końcowa to `5e00efd9`.
Pomiary obejmują dwa fizyczne modele w jednym procesie na jednej RTX 4060 8 GiB.

| Kolejność | Model | Rewizja | GEMM |
|---|---|---|---|
| 1 | Remek/basal-2.0-mini | `cb81b32ce89b0b87e62fcdad28f0435e25c953f3` | stała tabela dla RTX 4060 |
| 2 | Remek/basal-1.5-mini | `1978d0705ce09cd2d7d8d3e87b304468121e7255` | `gemm_table: none` |

Oba modele używały FP16, jednego porządku, FIFO, `no_prefix_cache: true`,
`state_cache_mb: 0` i `long_tokens: 0`. Tabela pierwszego modelu w
`crates/basal-cli/gemm-tables/` to
`nvidia-geforce-rtx-4060--basal-2.0-mini--f16--cublaslt120901.json`.
Serwer miał `systemone_dialect: upstream`, włączone metryki, limit 8 żądań,
w tym 2 dużych. Limit aktywnych kaskad wynosił 2. Poziom miał 5 s na odpowiedź,
cała kaskada 10 s. Osobny alias `cascade-time` miał 1 ms na pierwszy poziom.

### Jak odtworzyć wejścia i ocenić wyniki

Wstaw zawartość `routing/config.json` z archiwum jako pole `routing` w konfiguracji
`basal serve --config` z powyższymi modelami. W `routing/input.json` zmieniaj
`model` na nazwę modelu lub alias z tabeli. Wyślij JSON do `POST /v1/basal`.
Stan opisuje dostarczoną paczkę bez faktury. Pytania obejmują wybór działu,
dwa pytania `noul`, ocenę pilności i wybór liczby z listy. Przejście następuje,
gdy maksimum rozkładu jest mniejsze od progu. Równość wystarcza do akceptacji.

| Alias | Próg przejścia | Próg oceny człowieka | Przyjęte na poziomie 1 | Przekazane poziomowi 2 | Do oceny człowieka |
|---|---:|---:|---:|---:|---:|
| `cascade-pass` | 0,001 | 0,99 | 5 | 0 | 0 |
| `cascade-mix` | 0,95 | 0,99 | 1 | 4 | 4 |
| `cascade-human` | 1 | 1 | 0 | 5 | 5 |

W profilu mieszanym `received` zakończyło się na pierwszym modelu.
Poziom 2 dostał razem `dept`, `other`, `score` i `number`. Żądanie zużyło
922 tokeny wejściowe w dwóch wywołaniach. Dla kontroli wywołano pierwszy model
z całym wejściem, a drugi dokładnie z przekazanym podzbiorem. Porównano pola
odpowiedzi modelu, rozkłady w śladzie, kolejność eskalacji, listę abstencji,
liczbę wywołań i sumę tokenów wejściowych. Pola próbkowania sprawdzano osobno.

Wariant `partial` dodaje pytanie `"bad":{"type":"choice","criteria":[]}`
i `errors: per_question`. Wariant `error` pozostawia wyłącznie błędne pytanie.
Dla każdego z trzech aliasów i każdego z tych dwóch wariantów oraz pełnego
wejścia uzyskano HTTP 200. Błąd pozostał przy pytaniu. Poprawne wyniki przetrwały
izolację błędu. W dziewięciu seriach z routingiem porównano po 30 poprawnych
odpowiedzi na pytania, łącznie 270 powtórzeń tych samych przypadków.
Dla `probe3`, `probesample3`, `final1`, `final2`, `probe4` i `run4`
wszystkie 66 sprawdzeń względem OpenAPI 0.6.0 przeszło. Na serię przypadało
dziewięć kopert odpowiedzi oraz schematy `Capabilities` i `CascadeRouter`.

### Granice obsługi

- Pytanie z 11 opcjami przekroczyło wspólny limit 10, choć pierwszy model
  dopuszczał 255. Serwer zwrócił 422. Przy `per_question` zwrócił 200,
  oznaczył błąd `wide` i zachował wynik `received`.
- `decision_rule: null` dało 422 z `unsupported_routing`. Przekroczenie 1 ms
  dało 504 z `ROUTE_TIMEOUT`.
- W każdej z czterech prób z sześcioma klientami i 18 żądaniami `cascade-human`
  dwa żądania zakończyły się powodzeniem. Pozostałe 16 otrzymało 503
  z `Retry-After: 1`. W `probe4` licznik `overloaded_routing` wyniósł 16.
- Przy 2 MiB cache powtórzenie bezpośredniego żądania dało `hit`. Alias
  nie miał nagłówka cache ani na `/v1/basal`, ani na `/v1/systemone`.
  Identyfikatory wpisów dziennika były unikalne, a podpisy kaskad zgodne
  z podpisami konfiguracji w dzienniku. Przy próbkowaniu 100% bez cache
  pole `review` otrzymały wyłącznie decyzje automatyczne.
- CLI odczytało pełną odpowiedź mieszaną. Dla `--value` z kaskadą odmówiło
  odczytu z kodem 1 i pustym stdout. Most MCP stdio zwrócił nazwę modelu
  fizycznego, `automated: false` i `abstain: true` dla `cascade-human`.

### Opóźnienia HTTP

Jeden klient z trwałym połączeniem, bez śladu, dziennika i cache odpowiedzi.
Każdy proces wykonał cztery rozgrzewki i 32 pomiary dla każdego badanego profilu.
Czas obejmuje wysłanie żądania i odczyt całego ciała. We wszystkich tabelach
p95 jest obserwacją o numerze `ceil(0,95 × n)` po sortowaniu od 1.
Żądania/s obliczono jako 1000 podzielone przez średnią liczbę milisekund.

| Wersja i seria | Profil | n | p50 ms | p95 ms | Żądania/s |
|---|---|---:|---:|---:|---:|
| baza, `base1/2` | bezpośrednio Mini 2.0 | 64 | 30,41 | 31,51 | 32,81 |
| `b034f1dd`, `group1/2` | bezpośrednio Mini 2.0 | 64 | 30,21 | 31,19 | 33,05 |
| `b034f1dd` | pass | 64 | 30,49 | 30,98 | 32,88 |
| `b034f1dd` | mix | 64 | 72,34 | 73,58 | 13,80 |
| `b034f1dd` | human | 64 | 74,69 | 75,85 | 13,39 |
| `a4f35349`, `final1/2` | bezpośrednio Mini 2.0 | 64 | 30,58 | 31,04 | 32,82 |
| `a4f35349` | pass | 64 | 30,23 | 30,88 | 33,01 |
| `a4f35349` | mix | 64 | 71,81 | 73,25 | 13,93 |
| `a4f35349` | human | 64 | 74,53 | 75,94 | 13,45 |
| `5e00efd9`, `run4` | bezpośrednio Mini 2.0 | 32 | 30,32 | 31,00 | 33,01 |
| `5e00efd9` | pass | 32 | 30,43 | 31,08 | 32,96 |
| `5e00efd9` | mix | 32 | 72,12 | 73,10 | 13,89 |
| `5e00efd9` | human | 32 | 74,29 | 75,92 | 13,47 |

Kolejność pierwszych procesów to `base1 group1 group2 base2`. Późniejsze wersje
mierzono osobno po poprawkach terminów i walidacji. W końcowej serii różnica
median pass i wywołania bezpośredniego wyniosła 0,10 ms przed zaokrągleniem.
Jedna seria nie wyznacza stałego narzutu routingu.

**Ograniczenia.** Modele i progi dobrano do pokazania różnych ścieżek wykonania.
Brak oceny trafności, certyfikatu ryzyka całej kaskady i pomiaru dla ruchu
produkcyjnego. Nie badano replik, trzech lub czterech poziomów, awarii sprzętu
ani rozproszonej obsługi. Przekazanie do człowieka oznacza flagę dla aplikacji.

## Cortex Edge na RTX 6000 Ada

Karta była współdzielona, z 14 246 MiB wolnej pamięci na początku sesji.
Zegarów nie blokowano. Model `Remek/basal-cortex-1.0-edge` miał rewizję
`568140b05c78e3a6af7da278cef1ac6e8c147c1e`. Wszystkie warianty używały
BF16, `BASAL_U1_GEMM=fused`, `BASAL_GEMMA_FP8=row`, jednego porządku,
`--gemm-table none` i wag na GPU. Dla Rayon i OpenMP ustawiono po cztery
wątki, dla OpenBLAS jeden.

| Symbol | Wersja | Zmiana |
|---|---|---|
| base | `69f5549a` | punkt odniesienia |
| v | `6abed2c7` | pominięcie mieszania wejścia V i jego normalizacji w P2, gdy V korzysta z K i brak projekcji V |
| rope | `43e557da` | ponowne użycie tablic RoPE dla pełnych promptów tej samej długości w jednym wywołaniu |
| both | `cce1139e` | obie zmiany razem |

### Zgodność obliczeń

Wejście i referencja FP32 pochodzą z `refs/edge-stream` w
[archiwum Basal 3.0.5](../upstream-305-2026-12-12/README.md), upstream
`88d44344`. Eksport `--upstream --batching tree` obejmował cztery pozycje
`bench.jsonl` i jeden wniosek z dwoma pytaniami w `systemone.jsonl`.
Łącznie porównano sześć porządków i 19 logitów.

- Dla każdego z trzech wariantów oba pliki JSONL były bajtowo identyczne
  z bazą. Również w próbie P2 baza i wariant V dały identyczne pliki.
  Manifesty zawierają czasy, więc nie podlegają temu porównaniu.
- W porównaniu bazy z FP32 tokeny były zgodne. Argmax zgadzał się w 4/4
  pozycjach benchmarku oraz 2/2 pytaniach. Maksymalna bezwzględna różnica
  logitu wyniosła 1,16366, maksymalna odległość TV uśrednionych rozkładów
  w benchmarku 0,01843, a największa różnica prawdopodobieństwa w odpowiedziach
  0,00106144. W zwykłym profilu zastosowano temperatury dla FP8 bez
  certyfikatów. Wyniki liczbowe odbiegają od FP32.

### Koszt drugiego przebiegu VarLoop

Profilowano cały eksport bazy i V poleceniami
`nsys profile -t cuda --sample=none --cpuctxsw=none` i
`nsys stats --report cuda_gpu_kern_sum --format csv`.
Domyślnie licznik `gemma_scale_bf16` wynosił 384, czyli 8 × 48 warstw.
Aby zaobserwować P2, zmieniono `default_exit_tau` z 0,8 na 1,0 w osobnej
kopii `varloop.json` i użyto `--no-calibration`. Wtedy licznik wyniósł
576, czyli 8 × 72 warstwy. Wnioski o P2 opierają się na liczniku, bo sam
próg 1,0 dopuszcza wcześniejsze zakończenie przy dokładnej pewności 1.

| Profil eksportu | Wywołania kerneli, baza | Wywołania, V | Suma czasów bazy w ms | Suma czasów V w ms |
|---|---:|---:|---:|---:|
| domyślny | 12 870 | 12 870 | 316,65 | 316,25 |
| diagnostyczny P2 | 58 150 | 57 030 | 566,59 | 566,86 |

W P2 zniknęło 1120 wywołań. Suma czasów kerneli wzrosła o 0,26 ms
przed zaokrągleniem. To pojedyncze profile, a sumy nie mierzą czasu HTTP.

### Czas HTTP

Jeden klient wysyłał `POST /v1/basal` na trwałym połączeniu, z FIFO,
`--no-prefix-cache --long-tokens 0`. Każdy wariant wejścia miał pięć
rozgrzewek i 24 mierzone wywołania na proces. W każdej komórce poniżej
jest 48 obserwacji z dwóch procesów. Podano kolejno **p50 ms / p95 ms / żądania/s**.

| Wariant | one, 104 tokeny | two, 104 i 91 | equal, 104 i 104 |
|---|---:|---:|---:|
| base | 39,71 / 40,12 / 25,17 | 77,74 / 78,05 / 12,87 | 78,40 / 78,71 / 12,76 |
| v | 39,61 / 39,85 / 25,28 | 77,64 / 77,91 / 12,88 | 78,18 / 78,49 / 12,79 |
| rope | 39,59 / 40,10 / 25,27 | 78,00 / 78,17 / 12,83 | 78,33 / 78,70 / 12,76 |
| both | 40,02 / 40,21 / 25,10 | 77,80 / 78,29 / 12,85 | 78,13 / 78,69 / 12,80 |
| base P2 | 76,81 / 77,17 / 13,02 | 150,69 / 151,57 / 6,64 | 152,10 / 153,03 / 6,57 |
| v P2 | 76,21 / 76,60 / 13,13 | 149,94 / 150,93 / 6,66 | 151,33 / 152,20 / 6,60 |

Serie domyślne wykonano w kolejności
`base-3 v-1 both-1 rope-1 rope-2 both-2 v-2 base-4`, a diagnostyczne
w kolejności `base-p2-1 v-p2-1 v-p2-2 base-p2-2`.
`one` zawiera `dept`, a `two` także `received`. W `equal` powtórzono
to samo pytanie `dept` z różnymi identyfikatorami. Pilotaż z długościami
104 i 103 pominięto, ponieważ nie spełniał warunku równej długości.
W każdym profilu odpowiadające sobie żądania i odpowiedzi JSON zgadzały się
po pominięciu `usage.latency_ms`.

**Decyzja.** Do osobnej gałęzi Cortex wybrano samo V ze względu na mniej
wywołań w P2 i identyczne eksporty. Różnice median P2 wyniosły 0,61–0,77 ms
na korzyść V w warunkach diagnostycznych. Dla RoPE mediana przy równych
długościach zmalała o 0,07 ms, a przy różnych wzrosła o 0,26 ms.
Tak małe zmiany na współdzielonej karcie nie uzasadniają włączenia RoPE.
Brak pomiaru szczytu VRAM i kwalifikacji Max, Compact oraz ścieżki WorkSet.

## Dane i odtworzenie

Publiczne archiwum ma 105 249 bajtów. Przy pobraniu z autoryzacją i anonimowo
potwierdzono sumę archiwum i wszystkie 52 pozycje `SHA256SUMS`.

- URI `hf://buckets/itsoltech/basal-rs/measurements/cascade-edge-2026-12-12/f85d6a96251e2ba6b09213daaea4a45353fe967f5ae4f63837c38de21949986e/measurement-data.tar.gz`
- SHA-256 `f85d6a96251e2ba6b09213daaea4a45353fe967f5ae4f63837c38de21949986e`

Wykonaj polecenia w nowym katalogu, z `basal` dostępnym w PATH.

```bash
sha=f85d6a96251e2ba6b09213daaea4a45353fe967f5ae4f63837c38de21949986e
uri=hf://buckets/itsoltech/basal-rs/measurements/cascade-edge-2026-12-12
hf buckets cp "$uri/$sha/measurement-data.tar.gz" measurement-data.tar.gz
echo "$sha  measurement-data.tar.gz" | sha256sum -c -
tar -xzf measurement-data.tar.gz
sha256sum -c SHA256SUMS
d=reports/cascade-edge-2026-12-12
basal compare --a "$d/edge/base-exp" --b "$d/edge/v-exp" --out v.json
basal compare --a "$d/edge/base-p2-kexp" --b "$d/edge/v-p2-kexp" --out p2.json
```

- `reports/cascade-edge-2026-12-12/edge/` zawiera katalogi eksportów,
  porównania `*-exp.json` i `p2-compare.json`, zestawienia Nsight
  `*-kernels.json` oraz serie HTTP z polami `body`, `answer` i `ms`.
  `base-exp.json` porównuje bazę z FP32. Pozostałe porównania używają
  właściwej bazy Rust.
- `reports/cascade-edge-2026-12-12/routing/` zawiera konfigurację samych aliasów
  i limitów routingu, wejście oraz serie z tabeli. Dodatkowe pliki `probe2`,
  `probe3`, `probesample3` i `probe4` zawierają próby graniczne. Ostatni
  pochodzi z końcowej kompilacji. Serie do `probe2` włącznie mogą pomijać
  `usage.latency_ms` podczas porównywania odpowiedzi. Tabele HTTP korzystają
  z czasów klienta w `latency`. Z dzienników zachowano liczności według modelu.
  Dla timeoutu pominięto tekst komunikatu, zachowując kod i status HTTP.
