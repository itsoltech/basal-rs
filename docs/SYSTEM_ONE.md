# Zgodność API

Serwer domyślnie udostępnia dwa kontrakty decyzji:

- `POST /v1/systemone`: kontrakt TypeSafe System One. Na nim opiera się
  integracja z aplikacjami.
- `POST /v1/basal`: konwencje `Server.decide` upstream basal 3.0.7, dla
  klientów napisanych pod serwer upstream.

`basal serve --systemone-dialect upstream` (globalna flaga) lub YAML
`systemone_dialect: upstream` przełącza `/v1/systemone` na rzeczywisty alias
`/v1/basal`: ten sam handler, natywne formaty danych, limity i koperta błędów.
Oficjalny klient i most upstream mogą pominąć `model`; wybierany jest
`default_model`, domyślnie pierwszy skonfigurowany model. Jawne `model`
wybiera model fizyczny lub skonfigurowaną [kaskadę](ROUTING.md).
Dialekt nie zależy od treści.
Flaga CLI ma pierwszeństwo nad YAML. Domyślne `typesafe` zachowuje kontrakt
opisany poniżej, w tym dekodowanie kompresji i multipart.
Modele fizyczne przyjmują natywny JSON oraz multipart z częściami `request`
i `media`. Limit wynosi 2 MiB, a gdy serwer udostępnia media, wzrasta do
256 MiB ze wspólnym limitem liczby dużych żądań. Kaskady przyjmują wyłącznie
JSON do 2 MiB. Adapter kompresji i `assets` działa tylko w dialekcie TypeSafe.
Metryki zachowują faktyczną ścieżkę endpointu oraz rozwiązany model.
Wybór dotyczy online HTTP; zapisany kontrakt rekordów Batch API nie zmienia się.
Tryb `upstream` jest dla klientów natywnych. Klienci używający kontraktu
TypeSafe wymagają serwera w trybie `typesafe`.

`POST /v1/decisions` przyjmuje kontrakt OpenAI Decisions API, tłumaczy go na
`/v1/systemone` (TypeSafe) i zwraca odpowiedź w kształcie OpenAI. Endpoint działa
niezależnie od dialektu: [OPENAI_DECISIONS.md](OPENAI_DECISIONS.md).

`POST /v1beta/decisions` przyjmuje pytania z [Gemini Decisions API](GEMINI_DECISIONS.md).
Korzysta z natywnej ścieżki Basala niezależnie od ustawienia `systemone_dialect`.

Opcjonalne MCP (`basal serve --mcp on`) i most `basal mcp` używają
natywnego kontraktu oraz tego samego domyślnego modelu, niezależnie od
`systemone_dialect`. Nie wymagają przełączenia TypeSafe. Narzędzia,
mapowanie body/wyników, limity i dostęp: [MCP.md](MCP.md).

Opcjonalne [natywne thinking](THINKING.md) przyjmuje `think: off|auto|force`
i boolean `think_text` w obu dialektach. Brak wybiera default serwera,
`null` jest błędem. Aktywny tryb wymaga osobnego opublikowanego checkpointu;
serwer odrzuca nieobsługiwane kombinacje przed obliczeniami.
P2 zachowuje formuły confidence dialektu. Każda odpowiedź enabled serwera ma
`meta.think`; sukces dodatkowo `think` z liczbą tokenów, czasem, etykietą
osobnej kalibracji i rozkładem P1, a tekst tylko na jawne żądanie.

Opcjonalne [wytrenowane early-exit](EARLY_EXIT.md) przyjmuje top-level
`early_exit`: brak/null wybiera default backendu; jawny string musi być
dostępny. Plain backend odmawia również `"off"`. TypeSafe wymaga string/null,
native stosuje string coercion. Media odmawiają jawnego override. Aktywne
plany mają izolowane units/chunks, także w kolejnych rundach.

`GET /v1/models` zwraca listę TypeSafe `ModelMetadataList` (`name`,
`description`, `release_date`) z polami upstream `mode` i `early_exit`
(pusta lista: plain backend). Po opt-in `early_exit` zawiera inventory
polityk i `off`, a `early_exit_default` pokazuje default. `release_date` ustawia
`basal serve --release-date`.

Przy skonfigurowanym routingu opcjonalna tablica `cascades` obok `models`
podaje `name`, `routes`, `available` i `signature_sha256` dla każdego aliasu.
Tablica `models` nadal zawiera wyłącznie modele fizyczne, w tej samej kolejności.
TypeSafe wybiera tylko modele fizyczne.

Metadane zawierają również `prompt_format`, efektywne `orders`,
`temperature_per_prim` (puste `{}` przy wyłączonej kalibracji), `layout` tylko
gdy niekanoniczny oraz `calibration_warning`, gdy kalibracja jest niezgodna.
Ostrzeżenie jest logowane przed udostępnieniem modelu, przy każdym ładowaniu
(preflight i każda replika, więc może się powtarzać); lokalny log podaje też
model/rewizję dopasowania i serwowaną tożsamość. API nie ujawnia pełnej
ścieżki pliku kalibracji ani lokalnej tożsamości modelu. Mismatch jawnego pliku
z modelem/rewizją ostrzega i zachowuje certyfikaty; `--strict-calibration`
odmawia startu. Niezgodność layoutu/porządku usuwa certyfikaty i dopasowane
fallbacki. Opcje i pierwszeństwo: [README](../README.md#serwer).

## /v1/systemone

Ta sekcja dotyczy domyślnego dialektu `typesafe`. Po przełączeniu na
`upstream` obowiązuje [kontrakt natywny](#v1basal).

### Wejście

| Pole | Kontrakt |
|---|---|
| `model` | wymagany; nazwa serwowanego modelu, inna: 400 `Unknown model: …` |
| `state` | string, obiekt lub tablica; wewnątrz dowolny JSON; `null` jak brak pola |
| `questions` | mapa ID pytania na pytanie, co najmniej jedno; ID wiąże odpowiedź i nie trafia do promptu |
| `instructions` | string, obiekt, tablica albo brak/null |
| `type` | `choice`, `noul`, `score`; z basal-1.5 także `multi`, `act`; brak: 422, inny: 400 |

- `choice.criteria`: mapa klucz → opis (string, obiekt, tablica lub null;
  null oznacza opcję opisaną kluczem), 1–255 opcji. Przy jednej opcji
  odpowiedź bez modelu: prawdopodobieństwo 1, confidence 1.
- `noul.criteria`: opcjonalne `true` i `false`; puste wartości (`""`, `{}`,
  `[]`) są zachowane, nie zastępowane domyślnymi. Noul bez `instructions` i
  bez `criteria` (brak lub null) to błąd 400.
- `score.criteria` to uporządkowana tablica poziomów 0..n-1. Model przyjmuje
  do 10 lub 255 poziomów. Dla jednego poziomu odpowiedź bez uruchamiania
  modelu ma score 0 i confidence 1. Możesz też podać mapę nazwa → opis
  (odpowiedź po nazwach) i użyć aliasu `levels`.

### Obrazy TypeSafe

`/v1/systemone` przyjmuje `assets` zgodnie z kontraktem obrazów TypeSafe.
Każdy obraz ma niepustą referencję, używaną w wartościach `state`,
`instructions` lub `criteria`, także w środku zdania i w zagnieżdżonym JSON.
Klucze obiektów pozostają tekstem. Każde wystąpienie referencji umieszcza
obraz w danym miejscu promptu; asset użyty tylko w jednym pytaniu nie
trafia do pozostałych. Permutacja kryteriów zachowuje powiązania obrazów.
Legenda score zawiera oryginalne referencje.

Wymagany jest nagłówek `TypeSafe-Danger-Zone-Images: true`. Można wysłać:

- JSON z `assets: {"photo-id": {"type": "image", "format": "png",
  "data_base64": "..."}}`. `type` jest opcjonalne; `format` to png/jpg/jpeg.
  Base64 ma standardowy alfabet i padding, bez białych znaków i prefiksu `data:`.
- Multipart: pierwsza część `request` ma typ `application/json`; asset
  wskazuje plik przez `part`. Nazwy części muszą być unikatowe, a każda
  część obrazu musi należeć do jednego assetu. `part` ma pierwszeństwo
  przed `data_base64`.

```sh
curl localhost:8000/v1/systemone \
  -H 'TypeSafe-Danger-Zone-Images: true' \
  -F 'request={"model":"basal-omni-1.0-mini","state":{"photo":"camera-frame-01"},"assets":{"camera-frame-01":{"type":"image","part":"photo"}},"questions":{"visible":{"type":"noul","instructions":"Czy na zdjęciu jest człowiek?"}}};type=application/json' \
  -F 'photo=@photo.png;type=image/png'
```

Wybierz nazwę modelu serwowanego przez tę instancję. Obrazy wymagają backendu
Omni z włączonymi mediami. Model tekstowy lub backend bez vision zwraca
`422 {"error":"unsupported","detail":[...]}`. Tak samo odpowiada każdy
obecny model na rozpoznany typ `box`: basal-rs nie implementuje odczytu
współrzędnych. Żądanie jest odrzucane w całości, bez częściowych odpowiedzi.

Obecne ograniczenia adaptera:

- Statyczne PNG/JPEG, plik do 16 MiB, każdy bok 280–1568 pikseli.
  Format jest sprawdzany na podstawie bajtów; animowane PNG są odrzucane.
- Do ośmiu różnych obrazów. Budżet rozwinięcia wynosi 32 MiB tekstu
  i bajtów źródłowych obrazów po dekodowaniu base64, z powtórzeniami
  i użyciem wspólnego stanu przez każde pytanie. Przekroczenie możliwości
  runtime'u zwraca `422 unsupported`; nie dopasowujemy obrazu przez obcięcie
  lub pominięcie referencji. TypeSafe stosuje własne przetwarzanie obrazów,
  więc nie deklarujemy identycznych granic jego rozmiaru po przetworzeniu.
- Z assetami obsługiwane są `choice`, `noul` i `score`. `evidence` oraz
  łączenie `assets` z natywnym `media` zwracają
  `422 unsupported`. Natywny kontrakt mediów nadal działa przez `/v1/basal`.
- Obrazy przechodzą istniejący procesor Omni z budżetem `default`.
  Odpowiedzi zachowują `calibration: "text"` (lub `unvalidated`) oraz
  `usage.media`; nie oznacza to potwierdzonej kalibracji obrazów.

Całe ciało `/v1/systemone` ma limit 32 MiB, także po dekompresji.
Obsługiwane jest jedno `Content-Encoding`: gzip/x-gzip lub zstd z oknem
do 8 MiB. Za duże ciało daje 413, niepoprawna kompresja lub multipart 400,
a nieobsługiwane kodowanie 415. Obowiązują też skończone liczby JSON
i maksymalnie 64 poziomy obiektów/tablic w treści stanu i pytań.
Nagłówek długiego kontekstu TypeSafe nie zwiększa limitu pozycji modelu;
przekroczenie tego limitu nadal daje `422 unsupported`.

Adapter obrazów umożliwia przesłanie danych z klienta TypeSafe.
Zgodność wyników różnych modeli z Jev wymaga odrębnych pomiarów.

Błędy mają postać i statusy API TypeSafe (sprawdzone na 38 przypadkach
brzegowych, [raport](../reports/typesafe-api-edge-cases/README.md)):

- 422, błąd schematu: `{"detail": [{"type", "loc", "msg", "input", "ctx"}]}`
  jak w pydantic. `loc` zawiera typ pytania po jego ID
  (`["body", "questions", "q", "score", "criteria", 1, "str"]`), wartość
  spoza unii string/obiekt/tablica daje trzy błędy (`string_type`,
  `dict_type`, `list_type`), niepoprawny JSON daje `json_invalid`.
- 400, poprawny schemat, ale żądanie odrzucone: `{"detail": "komunikat"}`
  (choice bez opcji lub z ponad 255, score ponad limit modelu, noul bez
  instrukcji i kryteriów) albo `{"detail": {"error_type": "api_usage_error",
  "message": ...}}` (nieznany model lub typ pytania). Przy błędach obu
  rodzajów odpowiedzią jest 422.
- 529 z `Retry-After: 1`, gdy w toku jest więcej niż `max_inflight` żądań
  (TypeSafe odpowiada 529, gdy jest przeciążone). SDK TypeSafe ponawia 408,
  429 i 5xx z wykładniczym odczekiwaniem.
- 422 `{"error": "unsupported", "detail": [...]}`: żądanie poprawne, którego
  ten runtime nie obsługuje (np. `evidence` w modelu bez głowicy dowodów), w
  tym prompt dłuższy niż limit pozycji modelu (`context_length_exceeded`,
  komunikat zawiera „maximum context length”; sprawdzane przed forwardem).
  `/v1/basal` zwraca wtedy 422 z kodem `INVALID_REQUEST` i tym samym komunikatem w `error`.

### Długi kontekst

CLI `--context-overflow refuse|truncate` i per-model YAML `context_overflow`
wybierają politykę przed inferencją. **Domyślnie `refuse`**, w odróżnieniu od
domyślnego `truncate` upstream. `--truncate-head` / YAML `truncate_head`
to skończona liczba w [0,1], domyślnie 1/3. Jawne CLI nadpisuje odpowiednie
pole każdego modelu YAML. Opcje działają również w lokalnym kliencie,
prepare/check-prompts, eksporcie i poleceniach z opcjami GPU.

Planer CPU sprawdza rzeczywisty najdłuższy prompt przygotowanych gałęzi, również
możliwy odwrócony porządek `orders: auto` i obie kopie `state_twice`.
W trybie `truncate` dla grupowego `choice` dodatkowo wybiera do `MAX_OPTIONS`
opcji o największych indywidualnych długościach tokenowych, zachowuje ich
pierwotną kolejność i sprawdza oba porządki. Sonda jest uwzględniana również
w obu próbach cięcia. To ograniczona heurystyka BPE, nie ścisłe maksimum
wszystkich kombinacji zależnych od wyników; margines nie ma kwalifikacji pomiarowej.
Po przekroczeniu limitu `truncate` zachowuje początek i koniec **oryginalnego**
stanu, wstawiając `\n[…]\n`. Odejmowane są nadmiar i margines 32 tokenów;
musi pozostać co najmniej 32 tokeny. Udział początku jest zaokrąglany jak
Python `round` (remisy do parzystej). Granica wewnątrz wielotokenowego znaku
Unicode jest przesuwana do środka, aby nie dekodować części znaku; liczniki
podają faktycznie zachowane tokeny. Najwyżej dwie próby CPU za każdym razem
tną oryginał z narastającym nadmiarem i ponownie tokenizują pełne prompty.
Jeśli wynik się nie mieści, odpowiedź to zwykła odmowa kontekstu 422; długie
pytania/opcje lub zbyt mały stan mogą uniemożliwić skrócenie. Nie ma retry GPU.
W obu politykach rzeczywiste przygotowane porządki późniejszych rund są
sprawdzane przed ich forwardem. Przekroczenie limitu daje odmowę kontekstu 422
całego planu i pomija jego pozostałe pytania.
Inne plany we wspólnej mikroserii zachowują swoje wyniki. Taka odmowa może
nastąpić po wykonaniu wcześniejszych rund; nie oznacza sprawdzenia wszystkich
rund zależnych przed pierwszym GPU.

Pytania, opcje, ich kolejność i język wykryty z całego stanu pozostają zachowane.
Media/TypeSafe assets zachowują odmowę kontekstu również w trybie `truncate`,
tak jak ścieżka mediów upstream; placeholdery nie są przycinane. Evidence
z faktycznie skracanym stanem otrzymuje 422 **przed forwardem**, bez przesuniętych
spanów. Stan mieszczący się w limicie zachowuje dotychczasową obsługę evidence.
Planowanie offline i forki long/tła używają tych samych efektywnych opcji;
budżet hosta i anulowanie nadal mogą odmówić planowania.
Biblioteczne `plan_items` wymaga jednego wspólnego stanu, gdy konieczne jest
skrócenie; dla różnych stanów należy planować osobne żądania. Niskopoziomowe
`prepare(Item)` / `prepare_orders` przygotowują surowy protokół diagnostyczny,
bez polityki całego żądania (dotyczy też części bench surowego eksportu).

Tylko po faktycznym skróceniu pojawia się `usage.truncated` z polami
`state_tokens`, `head_tokens`, `tail_tokens`, `dropped_tokens`, `head_share`.
Tokeny markera nie są zachowanymi tokenami stanu; `input_tokens` liczy pełne
wykonane prompty po skróceniu. Brak skrócenia oznacza brak tego pola.

### Odpowiedź

| Typ | Pola |
|---|---|
| `noul` | `type`, `noul` = P(true) |
| `choice` | `type`, `choice`, `probabilities` po kluczach opcji, `confidence` |
| `score` | `type`, `score` = Σ i·p[i], `probabilities` i `legend` po indeksach, `confidence` |
| koperta | `model`, `answers` po ID pytań, `usage` |

`legend` zachowuje oryginalne wartości JSON kryteriów. `usage` zawiera
`input_tokens` (tokeny promptów obu porządków), `output_tokens` (0 bez thinking),
`questions`, `branches` i `latency_ms` (czas żądania w serwerze).
`longest_prompt_tokens` podaje najdłuższy prompt w obu formatach modelu,
łącznie z drugim porządkiem `orders: auto` i kolejnymi rundami grupowego `choice`.
`branches` liczy początkowe gałęzie logiczne (jedną na etykietę `multi`),
bez mnożenia przez liczbę porządków; `second_order_branches` przy `orders: auto`
liczy dodatkowy drugi porządek. Przy aktywnym torze długich żądań
`usage.lane` to `main` lub `long` według toru, który faktycznie wykonał żądanie,
także po fallbacku do głównego toru i na replikach. Pola czasu pozostają dostępne.
Przy enabled thinking `think_questions` liczy udane P2, a `output_tokens`
faktycznie wygenerowane tokeny. Pozostałe liczniki zachowują powyższe znaczenie
przebiegu bazowego. Model metadata dodaje `think` tylko po aktywacji, z default,
available, limits i etykietą/hashem kalibracji bez lokalnych ścieżek.

Confidence według TypeSafe, liczone z końcowego rozkładu po kalibracji:

```text
choice:  (max(p) - 1/n) / (1 - 1/n)
score:   m = indeks najbardziej prawdopodobnego poziomu
         uniform_mad = Σ |i - (n-1)/2| / n
         max(0, 1 - Σ p[i]·|i - m| / uniform_mad)
```

Remisy rozstrzyga pierwszy klucz (jak `max` w Pythonie). TypeSafe zaokrągla
prawdopodobieństwa, score i confidence do dwóch miejsc po przecinku, a
basal-rs zwraca pełną precyzję.

Rozszerzenia przyjmowane przez basal-rs, które API TypeSafe odrzuca: typy
`multi` i `act`, pola `evidence` i `option_keys`,
kryteria choice jako lista nazw, kryteria score jako mapa. Klient pisany pod
TypeSafe ich nie wysyła, więc nie zmieniają odpowiedzi na jego żądania.

### Różnice względem upstream

| Przypadek | Upstream | /v1/systemone |
|---|---|---|
| `instructions: null` | tekst `null` w prompcie | brak instrukcji |
| Noul z pustym opisem | domyślne Tak/Nie | podana wartość |
| Brak `type` | `choice` | 422 |
| Nieznany `type` | 422 | 400 |
| Choice/Score z jedną opcją | 422 | prawdopodobieństwo 1, jak TypeSafe |
| Choice 11–255 opcji | format 1 odrzuca, format 2 obsługuje | dla formatu 1 strategia grupowa ([opis](ARCHITECTURE.md#choice-11255)) |
| Confidence | `max(p)` dla choice, noul i score | wzory TypeSafe; Noul bez confidence |
| Legenda Score | tekst | oryginalne wartości JSON |

### Rozszerzenia basal-1.5

Nie są częścią TypeSafe System One; odpowiedzi mają format upstream.

- `multi`: dla każdej etykiety pytanie tak/nie (`"{instructions}\nCzy
  dotyczy: „{label}”?"` lub `"...\nDoes this apply: \"{label}\"?"`).
  Odpowiedź `{type, selected, probabilities, threshold, set_confidence}`;
  `threshold` (domyślnie 0,5), `max` i `min` sterują wyborem.
- `act`: odczyt jak `noul` (kryteria `true`/`false` lub `base: "noul"`) albo
  `choice`, następnie akcja o najmniejszym oczekiwanym koszcie (`costs` w
  pełnej postaci lub `{wrong, defer}`). Z `max_error` akcja poniżej
  certyfikowanego progu z `CALIBRATION.json` zostaje zastąpiona odroczeniem.
  Odpowiedź `{type, action, expected_costs, answer, probabilities,
  confidence, [max_error|refused], calibration}`.
- `evidence` (w pytaniu): do 3 fragmentów stanu z offsetami znakowymi i
  prawdopodobieństwem.
  `multi` z `evidence` to błąd walidacji; model bez głowicy dowodów zwraca
  błąd `unsupported`.

## /v1/basal

`POST /v1/basal` przyjmuje `state` i niepustą mapę `questions`. Klucz pytania
identyfikuje wynik w `answers`. Opcjonalne `model` wybiera dokładną nazwę z
`GET /v1/models`. Bez niej basal-rs używa fizycznego `default_model`. Oryginalny serwer
upstream ignoruje `model`. Identycznego kontraktu używa `/v1/systemone` tylko
przy `systemone_dialect: upstream`.

`GET /v1/capabilities` opisuje obsługiwane endpointy i typy pytań, zakres
`options.min`–`options.max`, dostępne opcje `request` i limity `limits`.
Zarówno dla modelu, jak i dla kaskady pole `version` podaje wersję API
(`3.0.7`), a `engine_version` wskazuje wersję basal-rs.
Aby sprawdzić inny model, podaj jego nazwę jako parametr zapytania, np.
`GET /v1/capabilities?model=basal-2.0-mini`. Przed wysłaniem pliku sprawdź
`request.media` i `request.media_upload`. `request.coverage` i
`request.max_error` podają poziomy dostępne w kalibracji. Konkretny próg
zależy też od typu pytania.

W [Omni 2.0 Nano i Mini](EDGE.md) tryb wykonania wybiera administrator serwera.
Przy `mode: "edge"` w `GET /v1/models` pola `model_content` i `gguf` identyfikują
lokalny plik wag. `model_weights` ma wartość `null`, a `revision` może wskazywać
rewizję repozytorium z metadanymi. `device` podaje urządzenie wybrane
przez bibliotekę. Dla Mini w trybie `int8` pole `quant` wskazuje `int8_w8a16`.

### Kaskady w natywnym HTTP

Podanie dokładnego aliasu z `cascades` wybiera [profil `review` v1](ROUTING.md).
Sprawdź `GET /v1/capabilities?model=…` dla tego aliasu. Wymagaj
`mode: "cascade"` oraz zgodnej wersji, polityki i skrótu w `router`.
Profil przyjmuje od 1 do 64 niezależnych pytań tekstowych `choice`, `noul`
i `score`. Poniższe rozszerzenia dla modeli fizycznych, m.in. warunki,
ranking, media, `decision_rule`, `coverage` i `max_error`, są w nim niedostępne.

**Przy aliasie HTTP 200 może zawierać propozycję do oceny przez człowieka.**
Najpierw [sprawdź pełną odpowiedź](ROUTING.md#kiedy-wolno-użyć-wyniku),
w tym alias w `model` i `cascade.signature_sha256`. Dla poprawnej odpowiedzi
na pytanie automatyzacja wymaga jednocześnie `automated: true` i `abstain: false`.
`review: true` oznacza wyłącznie wylosowanie do kontroli.

### Pytania i decyzje

Brak `type` oznacza `choice`. Nieznany typ jest błędem. `instructions: null`
trafia do promptu jako tekst `"null"`. W pytaniu `noul` można opisać obie
odpowiedzi lub tylko jedną, np. `"criteria":{"true":"Dokument jest fakturą"}`.
Dla każdego brakującego lub pustego opisu w `criteria.true` i `criteria.false`
serwer stosuje odpowiednio „Tak” i „Nie” albo „Yes” i „No” według `lang`.
Opisy zmieniają tekst w prompcie. Klucze rozkładu pozostają takie same.
Dla `choice` i `score` format promptu 1 przyjmuje 2–10 opcji, format 2
przyjmuje 2–255. Zachowaj kolejność kryteriów.

| Typ | Wynik |
|---|---|
| `choice` | Klucz `choice` i rozkład prawdopodobieństw. |
| `noul` | `noul` to P(tak). Rozkład ma klucze `true` i `false`. |
| `score` | `score` to wartość oczekiwana indeksu poziomu, licząc od zera. `legend` przechowuje teksty poziomów. |
| `multi` | `selected` zawiera wybrane etykiety, `set_confidence` dotyczy całego zbioru. Można wybrać `objective` równy `threshold`, `iou`, `f1` lub `exact`. |
| `act` | `action` minimalizuje oczekiwany koszt. Przy `max_error` może zostać zastąpiona akcją odroczenia. |
| `tool` | `tool` lub `tools` oraz `call` opisują wybór. Serwer nie wykonuje narzędzi. Pole `rank` w tym pytaniu ogranicza ranking narzędzi. |
| `rank` | `ranking` porządkuje kandydatów, `top` podaje klucz zwycięzcy. |

W `choice`, `multi` i `act` opartym na `choice` można podać mapę opisów albo
listę kluczy, np. `"criteria":[2,false,null,"inne"]`. Lista zachowuje typ
każdego klucza w `choice`, jego `answer_set`, `multi.selected` i `act.answer`.
W skróconym zapisie kosztów (`"costs":{"wrong":1,"defer":0.2}`) dotyczy to
także `action` i `refused`, z wyjątkiem akcji `"defer"`. W pełnej macierzy
nazwy akcji są tekstem. Klucze map `probabilities` i `expected_costs` zawsze
są tekstem. Serwer odrzuca kolizje kluczy, np. `[1,"1"]` i `[1,true]`.

W `multi` podaj w `exclusive` i `fallback` klucze etykiet z zachowaniem typu.
`fallback: null` wyłącza etykietę zastępczą. W `score` lista zawiera opisy
poziomów, a kluczami są tekstowe indeksy od `"0"`. W `noul` i `score` elementy
`answer_set` są zawsze tekstowe. Pominięte pytanie ma wynik `null`, podczas
gdy wybrany klucz `null` znajduje się wewnątrz obiektu odpowiedzi.

Dla `choice`, `noul` i `score` pole `confidence` wynosi `max(probabilities)`.
W tych pytaniach można podać dwa niezależne parametry liczbowe z przedziału
otwartego (0, 1).

- `coverage` dodaje `answer_set` z kluczami od najbardziej prawdopodobnego
  oraz żądane `coverage`. Zbiór zawiera przynajmniej najlepszą opcję. Bez progu
  konformalnego dla danego poziomu i typu zawiera wszystkie, z `coverage_note`.
- `max_error` dodaje `abstain`. Wartość `true` oznacza, że decyzja nie
  kwalifikuje się do automatyzacji. Bez certyfikowanego progu wynik zawiera
  również wyjaśnienie w polu `max_error`. Dla `score` próg dotyczy
  najbardziej prawdopodobnego poziomu. Zaokrąglenie średniej nie ma tej gwarancji.

Eksperymentalne `decision_rule` przyjmuje identyfikator reguły dla tekstowych
pytań `noul` i `score`. `builtin:argmax-v1` działa bez pliku reguł. Wynik
`decision` podaje `key`, `index`, `method`, `probability` wybranego klucza,
`rule_id`, `rules_id`, `rules_sha256`, `certification` i `experimental`.
Pierwotny rozkład pozostaje dostępny. Przy `max_error` reguła bez certyfikatu
powoduje wstrzymanie decyzji. Przy odmowie użycia reguły sprawdź
`decision_rules_code`.

### Warunki, błędy i ślad decyzji

```json
{
  "state": "Zamówienie dotarło z pękniętym ekranem. Proszę o wymianę.",
  "errors": "per_question",
  "trace": true,
  "questions": {
    "szkoda": {
      "type": "noul",
      "instructions": "Czy produkt był uszkodzony?",
      "decision_rule": "builtin:argmax-v1"
    },
    "cel": {
      "type": "choice",
      "instructions": "Czego chce klient?",
      "criteria": {"wymiana": "Nowy produkt", "zwrot": "Zwrot pieniędzy", "inne": "Inna prośba"},
      "ask_if": {"szkoda": ["yes"]},
      "coverage": 0.9,
      "max_error": 0.05
    }
  }
}
```

`ask_if` wymaga spełnienia wszystkich warunków. Wystarczy jedna wartość
z każdej niepustej listy. Użyj klucza `choice`, `yes`/`no` lub `true`/`false`
dla `noul` albo klucza lub jednoznacznego tekstu poziomu `score`. Reguła
decyzyjna dostarcza `decision.key`. Gdy warunek zawiedzie lub pytanie,
do którego się odwołuje, pominięto, wynik to `null` i nazwa w `usage.skipped`.
`depends_on` to lista nazw pytań. Serwer sprawdza nazwy oraz cykle łącznie
z `ask_if`. Nie wstawia wyników do treści kolejnych pytań.

Domyślnie `errors: "request"` oznacza błąd całego żądania przy niepoprawnym
pytaniu. `errors: "per_question"` pozwala otrzymać HTTP 200 z odpowiedziami
na poprawne pytania. Błędne pytanie ma w `answers` obiekt
`{"error":"…","code":"INVALID_REQUEST"}`. Sprawdź również listę nazw
`usage.errors`. Błąd pytania obejmuje też pytania zależne od niego.
Błędy wspólne, np. niepoprawne ciało lub cykl zależności, dotyczą całego żądania.

`trace: true` dodaje obok `answers` mapę `trace` pod tymi samymi kluczami.
`action` opisuje wynik (`answer`, `abstain`, `defer`, `act`, `select`,
`skip` lub `error`), a `reason` go uzasadnia. Zależnie od pytania występują
`candidates`, `probabilities`, `chosen` i `threshold`, które mogą być `null`.
Przy włączonym próbkowaniu (`--review-sample`) serwer oznacza `review: true` w automatycznych
odpowiedziach wybranych do ręcznej kontroli. To pole wyniku, nie opcja żądania.

### Ranking kandydatów

```json
{
  "state": "Jak odesłać uszkodzony produkt?",
  "questions": {
    "artykuly": {
      "type": "rank",
      "instructions": "Czy {candidate} odpowiada na pytanie?",
      "candidates": [
        {"key": "zwrot", "text": "Procedura zwrotu towaru", "group": "Po zakupie"},
        {"key": "status", "text": "Śledzenie przesyłki"}
      ],
      "top": 2
    }
  }
}
```

Eksperymentalny `rank` wymaga `{candidate}` w instrukcji i niepustej mapy
klucz → treść albo listy kandydatów. Elementem listy może być sam tekst.
Domyślnym kluczem jest indeks od zera. Klucze muszą być unikatowe.
`limits.rank_max_candidates` obejmuje wszystkie rankingi w żądaniu.

`chunk` (domyślnie 50, zero dla automatycznego podziału) steruje wielkością
grup pytań tak/nie. `score` to P(tak) pomnożone przez wagę `prior`
(domyślnie 1). Przy wagach `yes` podaje wartość przed mnożeniem.
`top` wybiera do finału `choice` od 2 kandydatów do limitu opcji modelu
(domyślnie do 20). `top: 0` pomija finał. `choice` w pozycji rankingu
to prawdopodobieństwo w finale. `limit` ogranicza liczbę zwróconych pozycji.
Odpowiedź zawiera też liczbę kandydatów `candidates` i żądań `requests`.
Nie łącz `rank` z mediami. W samym pytaniu `rank` pomiń `ask_if`,
`depends_on`, `coverage`, `max_error`, `decision_rule` i `evidence`.

### Natywne media multipart

Na obu natywnych trasach modele fizyczne przyjmują `multipart/form-data`. Dodaj jedną
część `request` z JSON-em i części `media` z typami `image/*` lub `audio/*`.
Pliki trafiają po elementach `media` z JSON-u, w kolejności wysłania.
Obowiązują wspólne [limity mediów](OMNI.md), w tym osiem elementów łącznie
i 20 MiB na element.

```sh
curl -fsS http://127.0.0.1:8000/v1/basal   -F 'request={"state":"","questions":{"paragon":{"type":"noul","instructions":"Czy to paragon?"}}};type=application/json'   -F 'media=@paragon.jpg;type=image/jpeg'
```

Batch przyjmuje rekordy JSONL. Nie obsługuje `rank`, złożonych reguł ani
multipart w treści decyzji.

### Błędy natywnego HTTP

Przy błędzie decyzji serwer zwraca komunikat `error` i kod `code`.
Dotyczy to `/v1/basal` oraz `/v1/systemone` w dialekcie upstream.

| HTTP | `code` | Znaczenie |
|---|---|---|
| 422 | `INVALID_REQUEST` | Błąd walidacji, np. niepoprawny JSON lub nieznany model. Lista `detail` zawiera wpisy z `loc`, `msg` i `type`. |
| 503 | `OVERLOADED` | Osiągnięto limit równoczesnych żądań. Przed ponowieniem odczekaj czas z nagłówka `Retry-After`. |
| 503 | `OUT_OF_MEMORY` | Silnikowi zabrakło pamięci. |
| 503 | `ROUTE_UNAVAILABLE` | Kaskada nie może przekazać pracy wymaganemu modelowi albo serwer kończy przyjmowanie kaskad. |
| 504 | `ROUTE_TIMEOUT` | Minął termin poziomu lub całej kaskady. Brak częściowych decyzji. |
| 500 | `INTERNAL_ERROR` | Inny błąd wewnętrzny silnika. |

W dialekcie TypeSafe przeciążenie nadal zwraca 529 z `Retry-After`.

[OpenAPI 0.6.0](../contracts/basal/openapi.json) · [Migracja starszych integracji](TASKS.md)

### Zakres wcześniejszych pomiarów

Na 34 żądaniach referencji basal-1.5 błędy występują w tych samych miejscach
co w upstream, a 55/55 pytań ma te same pola i decyzje (maks. różnica
liczbowa 0,0016, FP16 wobec FP32 upstream). `basal export` zapisuje odpowiedź
tego endpointu jako `answer_upstream`, a `basal compare` zestawia ją z
odpowiedzią upstream.

SDK tego endpointu dla Python, TypeScript/JavaScript, C# i Rust:
[SDK natywnego API](SDK.md).

## Layout, evidence i cache

`--layout canonical|qfirst|state_twice` lub per-model YAML `layout` nadpisuje
deklarację modelu; bez deklaracji używane jest canonical. Niekanoniczne layouty
obsługują PL/EN w prompt format 2. Media z niekanonicznym layoutem są odrzucane
z 422. Evidence nadal używa własnego promptu canonical. Dla bounded batch
evidence z niekanonicznym layoutem ma status `unmodelled` i jest odrzucane,
zamiast przyjmować nieudowodniony budżet pamięci.

Cache stanu może działać również dla innych layoutów: ponowne użycie wymaga
identycznego prefiksu tokenów. Skuteczności i wydajności cache w tych layoutach
nie zmierzono. Domyślne auto tau/band pozostają `0.6` i `[0.2, 0.8]`;
walidacja jest ściślejsza od upstream: skończone liczby w `[0,1]`, LO ≤ HI.

## Źródła

- [TypeSafe HTTP API](https://docs.typesafe.ai/api), [OpenAPI](https://api.typesafe.ai/openapi.json);
  migawka w [contracts/typesafe/openapi.json](../contracts/typesafe/openapi.json)
  (`info.version` 0.2.0, aktualizacja 2026-10-19,
  SHA-256 `ee599512…5c057c3`; [opis migawki](../contracts/typesafe/README.md)).
- [Obrazy](https://docs.typesafe.ai/images), [Box](https://docs.typesafe.ai/primitives/box).
- [Confidence](https://docs.typesafe.ai/confidence), [Score](https://docs.typesafe.ai/primitives/score).
- [basal 3.0.7](https://github.com/rkinas/basal/tree/f871378959c4dbe8c72fdc4af035fcb4ed73fafc)
  obejmuje `docs/API.md`, `docs/QUESTION_TYPES.md`, `basal/server.py`,
  `basal/rank.py`, `basal/trace.py` i `basal/decision_rules.py`.
