# Kaskady modeli w `basal serve`

Kaskada odpowiada na niezależne pytania o wspólny tekst. Pierwszy model
dostaje wszystkie pytania. Na kolejny poziom trafiają razem tylko pytania,
dla których poprzedni model nie osiągnął progu lub odmówił automatyzacji.
Jeśli ostatni model nie rozstrzygnie pytania, klient dostaje propozycję
do oceny przez człowieka.

**HTTP 200 może zawierać propozycje, błędy pytań i decyzje automatyczne
w tej samej odpowiedzi.** Przed użyciem wyniku sprawdź
[całą odpowiedź i oba znaczniki każdego pytania](#kiedy-wolno-użyć-wyniku).
Serwer nie zakłada sprawy w kolejce recenzentów.

Jeśli masz oznaczone pytania i czasy odczytów, [`basal optimize-policy`](OPTIMIZE_POLICY.md)
dobierze progi dla zadanej kolejności modeli, dziennego limitu ręcznych ocen,
ryzyka i czasu. Przed włączeniem polityki sprawdź jej działanie przez HTTP.

[Pomiary na RTX 4060](../reports/cascade-edge-2026-12-12/README.md#natywny-routing-v1)
pokazują koszt drugiego poziomu, wyniki częściowe i zachowanie przy przeciążeniu.

## Konfiguracja

Poniższy `serve-routing.yml` pokazuje dwa modele w jednym procesie na dwóch
kartach CUDA. Numery urządzeń uwzględniają `CUDA_VISIBLE_DEVICES`. Wszystkie
modele i ich repliki muszą się zmieścić w pamięci jednocześnie. Podane czasy
i progi ilustrują składnię. Przed automatyzacją oceń ryzyko błędów i liczbę
spraw do ręcznej obsługi na odłożonych danych dla całej kaskady.

```yaml
addr: "127.0.0.1:8000"
systemone_dialect: typesafe
default_model: basal-3.0-mini
max_inflight: 32
max_large_inflight: 4
models:
  - repo: Remek/basal-3.0-mini
    revision: a05d0ba2b6da4ba370a0f95c9a51c2dcb8db3a5d
    device: 0
    state_cache_mb: 0
    context_overflow: refuse
  - repo: Remek/basal-cortex-1.0-max
    revision: bfe9c840488f5faba16757440012a66891a6959e
    device: 1
    state_cache_mb: 0
    context_overflow: refuse
routing:
  max_inflight: 8
  shutdown_grace_ms: 30000
  cascades:
    cascade-zgloszenia-v1:
      policy: review
      deadline_ms: 10000
      levels:
        - model: basal-3.0-mini
          timeout_ms: 3000
          escalate_below: 0.92
        - model: basal-cortex-1.0-max
          timeout_ms: 9000
          review_below: 0.90
```

```sh
basal doctor --config serve-routing.yml
basal serve --config serve-routing.yml
```

`doctor` korzysta z lokalnie dostępnych manifestów. Serwer przy starcie
sprawdza nazwy i efektywne ustawienia. Zmiany wymagają restartu. Aby
wyłączyć kaskady, pomiń całą sekcję `routing`. Pusta sekcja jest błędem.

| Pole | Warunki |
|---|---|
| `routing.cascades` | Od 1 do 32 aliasów. Nazwa pasuje do `^cascade-[a-z0-9][a-z0-9_-]{0,54}$`. Wykluczone są kolizje z nazwami modeli i ich skrótami. |
| `policy`, `levels` | Wersja 1 obsługuje `review`. Podaj od 2 do 4 różnych modeli w kolejności wykonania. Użyj dokładnych nazw z `basal.json`. Skróty, inne kaskady i adresy URL są niedozwolone. |
| `escalate_below`, `review_below` | Jeden skończony próg z przedziału (0, 1] na poziom. Na ostatnim wymagany jest `review_below`, na każdym wcześniejszym `escalate_below`. |
| `deadline_ms`, `timeout_ms` | Całkowite wartości od 1 do 600000 ms. Pierwsza ogranicza całe żądanie, druga pojedynczy poziom. |
| `routing.max_inflight` | Wspólny limit dla wszystkich kaskad, od 1 do globalnego `max_inflight`. Jedna kaskada zajmuje jedno miejsce w każdym z tych limitów przez kolejne poziomy. |
| `routing.shutdown_grace_ms` | Od 1000 do 600000 ms na zakończenie obsługi HTTP przy zamykaniu serwera. |

Ustaw `context_overflow: refuse` dla każdego poziomu. Wyłącz na nich media,
thinking i wytrenowane early-exit. Kaskady wykluczają też globalne
[opcje serwera](../README.md#serwer) `--media` i `--reread`.
Jeśli model ma kilka replik, skonfiguruj je raz w `models` przez
`replica_devices` zamiast `device`. Jedna dostępna replika obsługuje cały
podzbiór pytań danego poziomu. Każdy model sam tokenizuje wejście.

## Wybór kaskady przez HTTP

Wyślij dokładny alias w polu `model` do `POST /v1/basal`. Druga trasa
`POST /v1/systemone` obsługuje taki sam JSON wyłącznie przy
`systemone_dialect: upstream`. W przykładzie zachowuje domyślny kontrakt
TypeSafe. OpenAI Decisions, Gemini Decisions, czat, wbudowane HTTP MCP, Batch/Files i lokalna
inferencja nie wybierają kaskad. [Router Python](TOOLS.md#router-i-kaskady)
ma własną politykę błędów i eskalacji.

Pominięcie `model` wybiera fizyczny `default_model` (domyślnie pierwszy
model). Alias nie może być domyślny. Podanie nazwy fizycznej daje bezpośrednią
odpowiedź tego modelu. Nieznana nazwa w natywnym API daje 422.

```sh
url=http://127.0.0.1:8000
curl -fsS "$url/v1/models"
curl -fsS "$url/v1/capabilities?model=cascade-zgloszenia-v1"
```

Przy włączonym [uwierzytelnianiu](AUTH.md) użyj klucza z zakresem
`inference` także do obu odczytów. Przed wysłaniem danych sprawdź wyniki
w zaufanym wdrożeniu.

1. W `GET /v1/models` tablica `models` zachowuje kolejność i liczbę modeli
   fizycznych. W opcjonalnej tablicy `cascades` znajdź dokładne `name`,
   wybraną trasę w `routes`, `available: true` i oczekiwany `signature_sha256`.
   Sam prefiks `cascade-` nie identyfikuje usługi.
2. W `GET /v1/capabilities?model=…` sprawdź alias w `model`, `mode: "cascade"`
   i trasę w `endpoints`. W obiekcie `router` wymagaj `version: 1`,
   `policy: "review"`, `available: true` i oczekiwanej liczby poziomów
   `levels`. Znajdziesz tu też `signature_sha256`, `deadline_ms` i
   `max_questions: 64`. Bez parametru `model` otrzymasz możliwości modelu domyślnego.
3. Porównaj oba skróty z wartością zapisaną dla zaakceptowanej konfiguracji.
   Skrót identyfikuje m.in. kolejność modeli, ich ustawienia, progi i limity.
   Po zmianie modeli lub progów nadaj nowy alias i ponownie oceń całą politykę.
   Brak obsługi aliasu lub niezgodność oznacza przerwanie operacji. Serwer
   upstream może zignorować `model` i zwrócić 200.

Dostępność wymaga działającej repliki każdego poziomu. `GET /health` zwraca
stan kaskad w `cascades` i HTTP 503 po utracie wszystkich replik wymaganego
modelu. Pozostałe modele fizyczne mogą nadal działać. Odczyt stanu nie
rezerwuje zasobów.

## Żądanie

Używaj unikalnych kluczy w każdym obiekcie JSON. Kaskada odrzuca m.in.
dwa pytania z tym samym identyfikatorem, również przy `errors: "per_question"`.
Jeśli biblioteka klienta nadpisze klucz przed wysłaniem, serwer zobaczy
wyłącznie ostatnią wartość.

Po rozpoznaniu aliasu użyj schematów `CascadeRequest` i `CascadeResponse`
z [OpenAPI](../contracts/basal/openapi.json). Ogólne schematy decyzji
dopuszczają również odpowiedź pojedynczego modelu bez pola `cascade`.

Wyślij `application/json` z tekstowym lub strukturalnym `state` i mapą
od 1 do 64 niezależnych pytań. Obowiązuje [natywna składnia](SYSTEM_ONE.md#v1basal)
`choice` (też bez `type`), `noul` i `score`. Zachowaj kolejność pytań i opcji.
Progi i cele kolejnych poziomów ustala operator serwera.

```sh
curl --fail-with-body -sS http://127.0.0.1:8000/v1/basal \
  -H 'Content-Type: application/json' --data-binary @- <<'JSON'
{
  "model": "cascade-zgloszenia-v1",
  "id": "zgloszenie-42",
  "lang": "pl",
  "state": "Zamówienie dotarło z pękniętym ekranem. Mogę je odesłać?",
  "questions": {
    "szkoda": {"type": "noul", "instructions": "Czy produkt jest uszkodzony?"},
    "cel": {
      "instructions": "Jaki jest cel zgłoszenia?",
      "criteria": {"zwrot": "Odesłanie produktu", "inne": "Inny cel"}
    },
    "wymiana": {"type": "noul", "instructions": "Czy klient prosi o wymianę?"}
  }
}
JSON
```

- Obok `model`, `state` i `questions` możesz podać tylko `lang`, `id`, `group`,
  `trace` i `errors`. W pytaniach dozwolone są `type`, `instructions`,
  `criteria`, `levels`, `option_keys` i `evidence: false`.
- Kaskada odrzuca multipart, media (również `images`), `assets`, `multi`, `act`,
  `tool`, `rank`, `ask_if`, `depends_on`, `think`, `think_text`, `early_exit`
  i inne pola spoza powyższej listy. Obecność `decision_rule` daje
  `decision_rules_code: "unsupported_routing"`. Pomiń też `coverage`
  i `max_error`. Kalibracja jednego modelu nie obejmuje kaskady.
- Zakres `options.min`–`options.max` wynika ze wspólnych możliwości modeli.
  `limits.context_tokens` podaje najmniejszy limit. Różne tokenizery mogą
  wyznaczyć różne długości tego samego tekstu. Serwer nie skraca stanu.
- Limit surowego JSON (`limits.max_body_bytes`) wynosi 2 MiB także na serwerze
  obsługującym media. Obowiązuje również limit 4096 gałęzi i 32 MiB tekstu po
  rozwinięciu obu porządków opcji. Powyżej 128 KiB surowego lub rozwiniętego
  wejścia działa wspólny limit `max_large_inflight`. Budżet odpowiedzi JSON
  (`limits.max_response_bytes`) wynosi 8 MiB.

## Odpowiedź i progi

Dla każdego pytania serwer porównuje `max(probabilities)` z progiem bez
zaokrąglania. Równość wystarcza, o ile sam model nie odmówił automatyzacji.
Dla `noul` liczy się większa z wartości P(tak) i P(nie). Dla `score` próg
dotyczy najbardziej prawdopodobnego poziomu. Pole `score` nadal zawiera
wartość oczekiwaną. Wynik poniżej progu i odmowa modelu prowadzą do
eskalacji. Na ostatnim poziomie oznaczają abstencję z `routing_reason`
równym odpowiednio `below_review_threshold` lub `model_abstained`.

W przykładzie prawdopodobieństwa, liczniki i skrót są umowne. Dla pytania
`szkoda` Mini osiągnął dokładnie próg 0,92. Pozostałe dwa pytania trafiły
do modelu Max. Odpowiedź na `cel` spełnia próg automatyzacji. Propozycja
dla `wymiana` wymaga oceny przez człowieka.

```json
{
  "model": "cascade-zgloszenia-v1",
  "answers": {
    "szkoda": {
      "type": "noul", "noul": 0.92,
      "probabilities": {"true": 0.92, "false": 0.08}, "confidence": 0.92,
      "model": "basal-3.0-mini", "level": 1, "answered_by": "first",
      "automated": true, "abstain": false
    },
    "cel": {
      "type": "choice", "choice": "zwrot",
      "probabilities": {"zwrot": 0.94, "inne": 0.06}, "confidence": 0.94,
      "model": "basal-cortex-1.0-max", "level": 2, "answered_by": "escalated",
      "automated": true, "abstain": false
    },
    "wymiana": {
      "type": "noul", "noul": 0.37,
      "probabilities": {"true": 0.37, "false": 0.63}, "confidence": 0.63,
      "model": "basal-cortex-1.0-max", "level": 2, "answered_by": "escalated",
      "automated": false, "abstain": true,
      "routing_reason": "below_review_threshold"
    }
  },
  "cascade": {
    "version": 1, "policy": "review",
    "signature_sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
    "below": [0.92], "review_below": 0.90,
    "escalated": ["cel", "wymiana"], "human": ["wymiana"]
  },
  "usage": {
    "questions": 3, "branches": 3, "cascade_calls": 2,
    "input_tokens": 420, "output_tokens": 0, "longest_prompt_tokens": 91,
    "latency_ms": 150.0
  }
}
```

### Kiedy wolno użyć wyniku

1. Wymagaj HTTP 200 i pełnej odpowiedzi. Porównaj `model` z wybranym aliasem,
   `cascade.version` i `cascade.policy` z obsługiwanym kontraktem oraz
   `cascade.signature_sha256` z oczekiwanym skrótem i z `router.signature_sha256`.
   `cascade.below` to tablica wszystkich progów między modelami,
   również w kaskadzie dwupoziomowej. Ostatni próg podaje `review_below`.
2. Sprawdź, czy `answers` zawiera dokładnie raz każde żądane ID. Wykryj błędy
   pytań oraz pominięcia przed odczytem wartości. Obiekt `{error, code}` i
   `answers[id] = null` nie są decyzjami. Profil v1 nie ma pytań warunkowych,
   więc pominięcie oznacza niespójny wynik. Wewnątrz poprawnej odpowiedzi
   `choice: null` może oznaczać wybrany klucz JSON.
3. Dla każdej udanej odpowiedzi sprawdź typ pytania i pochodzenie. Wewnętrzne
   `model` wskazuje model fizyczny, `level` numer od 1, `answered_by` przyjmuje
   `first` na pierwszym poziomie i `escalated` na dalszych. Lista `escalated`
   zawiera ID odpowiedzi z dalszych poziomów, `human` wszystkie ID z abstencją.
   Obie listy zachowują kolejność pytań, bez błędów i powtórzeń.
4. **Automatyzuj tylko przy `automated == true` i `abstain == false`.**
   Przy `automated: false` i `abstain: true` przekaż propozycję recenzentowi.
   `review: true` oznacza losową kontrolę decyzji automatycznej.
   Odrzuć odpowiedź ze skróconym wejściem (`usage.truncated`), sprzecznym
   odroczeniem (`deferred: true` przy `automated: true`) lub legendą oceny
   niezgodną z żądaniem. Przy odczycie surowego JSON wykrywaj powtórzone
   klucze przed zamianą obiektów na mapy.
   Brak wymaganego pola, niezgodny skrót lub sprzeczne dane w odpowiedzi
   zatrzymują automatyzację. Zachowaj pełny wynik do końca tych kontroli.

Aplikacja odpowiada za zapisanie i rozstrzygnięcie sprawy. Przy ponowieniach
powiąż ją np. z klientem, trwałym identyfikatorem zadania, ID pytania
i skrótem polityki. Nagłówek `X-Request-Id` pomaga znaleźć żądanie w logach,
ale może się powtórzyć.

## Błędy i czas obsługi

W domyślnym trybie `errors: "request"` niepoprawne pytanie przerywa żądanie.
Przy `errors: "per_question"` izolowany błąd pytania kończy jego obsługę.
Sprawdź obiekt błędu w `answers` i nazwę w `usage.errors`. Pozostałe pytania
mogą otrzymać odpowiedzi. Naruszenie ograniczeń profilu i awaria wymaganego
poziomu zawsze dotyczą całego żądania. Serwer nie zwraca wtedy częściowych
decyzji ani propozycji z poprzedniego modelu.

Obowiązują [kody błędów natywnego HTTP](SYSTEM_ONE.md#błędy-natywnego-http).
Przy 422 `INVALID_REQUEST` sprawdź `detail`. Jeśli odpowiedź byłaby za duża,
zmniejsz liczbę pytań lub wyłącz ślad. 503 `ROUTE_UNAVAILABLE` oznacza brak
dostępnej repliki przed przyjęciem pracy lub zamykanie serwera. Przy
przeciążeniu 503 `OVERLOADED` uwzględnij `Retry-After: 1`. Niespójny wynik
poziomu i błąd zapisu decyzji dają 500 `INTERNAL_ERROR`. Uwierzytelnianie
(401/403) i limit transportu (413) działają przed rozpoznaniem aliasu w JSON.

`deadline_ms` biegnie od odebrania ciała, przed dekodowaniem JSON. Obejmuje
także końcowe przygotowanie wyniku i oczekiwanie na zapis decyzji. Na każdym
poziomie serwer czeka najwyżej `timeout_ms` i tylko do wyczerpania wspólnego
budżetu. Do limitu wliczają się kolejka, planowanie i obliczenia.
Przekroczenie terminu daje 504 `ROUTE_TIMEOUT`. Ustaw dłuższy
limit po stronie klienta z zapasem na przesłanie danych. Ponowienie HTTP
uruchamia całe żądanie. Po przekroczeniu czasu lub rozłączeniu rozpoczęte
obliczenia albo zapis logu mogą jeszcze trwać.

## Ślad i eksploatacja

- `trace: true` dodaje ślad końcowej odpowiedzi każdego pytania. Przy abstencji
  `trace[id].action` to `abstain`. W `cascade.steps` sprawdzisz wywołane
  poziomy, modele, liczby pytań, tor (`lane`) i dostępne czasy kolejki
  (`queue_ms`) oraz obliczeń partii (`compute_ms`, wraz z oczekiwaniem na urządzenie).
  `trace[id].routing_threshold` wskazuje próg poziomu, z którego pochodzi
  odpowiedź. Pole `threshold` dotyczy odrębnych reguł decyzji.
- `usage.cascade_calls` liczy wywołane poziomy. `questions` i `branches`
  pochodzą z pierwszego planu. Serwer sumuje `input_tokens`, `output_tokens`
  i obecne `second_order_branches`, a dla `longest_prompt_tokens` bierze maksimum.
  `latency_ms` dotyczy całej obsługi. Brak wspólnego `usage.lane` i nagłówków
  czasu jednej partii.
- Kaskady pomijają cache odpowiedzi. Przy `--log-decisions` serwer zapisuje
  jeden końcowy wynik wraz z pochodzeniem odpowiedzi. Wartość
  `serving.signature_sha256` w logu jest równa `cascade.signature_sha256`
  w odpowiedzi. `review_p` dla abstencji wynosi 1, a dla decyzji automatycznej
  odpowiada częstości `--review-sample` lub wynosi 0 bez próbkowania.
  Wpis nie potwierdza dostarczenia odpowiedzi klientowi. Chroń logi,
  zwłaszcza gdy `--log-requests` dołącza treść wejścia.

Przy `metrics: true` na `GET /metrics` rozróżnij żądania HTTP,
wywołania poziomów i zwrócone odpowiedzi.

| Metryka | Co mierzy |
|---|---|
| `basal_cascade_inflight_requests` | Zajęte miejsca wszystkich kaskad, także podczas kończenia pracy po rozłączeniu klienta. |
| `basal_cascade_calls_total`, `basal_cascade_level_duration_seconds` | Liczbę wywołań i czas oczekiwania na wynik każdego poziomu. |
| `basal_cascade_answers_total` | Końcowe rozstrzygnięcia `automated` i `human` według poziomu. |
| `basal_cascade_unanswered_total`, `basal_cascade_events_total` | Odpowiednio pytania bez decyzji oraz zdarzenia dotyczące całego żądania, w tym odmowy i przekroczenia czasu. |

Przy zamykaniu `routing.shutdown_grace_ms` dotyczy całego serwera HTTP,
także połączeń z modelami fizycznymi. Z włączonym Batch obowiązuje krótszy
z tego limitu i `batches.leases.shutdown_grace_ms`. Pozostaw czas na
zakończenie pracy urządzeń i zapisu po zamknięciu połączeń.

Aby wycofać kaskadę, zatrzymaj wybór aliasu w klientach, pozwól zakończyć
się przyjętym żądaniom i zrestartuj serwer bez tego aliasu. Nie zastępuj
go automatycznie nazwą fizycznego modelu.
