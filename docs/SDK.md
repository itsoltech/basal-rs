# SDK natywnego API Basala

Cztery klienty HTTP obsługują **`POST /v1/basal`** oraz **Batch/Files API**.
Nie korzystają z kontraktu TypeSafe System One. Nie wymagają GPU ani wag
modelu po stronie aplikacji. Serwer uruchamiasz osobno przez `basal serve`.

W upstreamie 3.0.7 wybór [Edge lub W8A16](EDGE.md) należy do konfiguracji
serwera. Aplikacja nadal wysyła żądania w formacie API 3.0.6.
Wersje SDK pozostają bez zmian. Python, npm i C# mają wersję **0.8.0**,
Rust **0.9.0**. [Natywny kontrakt OpenAPI](../contracts/basal/openapi.json)
ma wersję **0.6.0**. Wersje w repozytorium mogą wyprzedzać publikację paczek.
Przed aktualizacją sprawdź [zmiany w odpowiedziach](#api-307) i
[przewodnik migracji](TASKS.md).

Opcjonalne [natywne thinking](THINKING.md) dodaje pola `think` i `think_text`
w żądaniu, `think` oraz `meta.think` w odpowiedzi. Serwer raportuje liczbę
drugich odczytów w `usage.think_questions`, a wygenerowane tokeny uwzględnia
w `usage.output_tokens`.

Serwer obsługuje też [trained early-exit](EARLY_EXIT.md): `early_exit`
missing/null wybiera default, jawny string wymaga head-capable backendu
(również `off`). Discovery dodaje rzeczywiste available i `early_exit_default`.
Opcje ergonomiczne pomijają nieustawione wartości, bez materializowania defaults.
`think` przyjmuje `off`/`auto`/`force`, `think_text` boolean; wire null dla obu
jest błędem. `early_exit` jest otwartym stringiem, nie enumem odpowiedzi.
Python używa keywordów `think`, `think_text`, `early_exit` we wszystkich sync/async
wariantach; TS tych samych kluczy w `DecisionOptions`/`buildRequest`; C# właściwości
init `Think`, `ThinkText`, `EarlyExit`; Rust `DecisionOptions::{think,think_text,early_exit}`
z `ThinkMode`. None/null w opcjach ergonomicznych early-exit oznacza pominięcie.
Jawne wire `early_exit: null` można zapisać w raw request (Rust: `DecisionRequest.extra`).
Jawne `off` wymaga głowic. Nie dodano override request dla orders/layout/tau/overflow.

Usage zachowuje opcjonalne `lane`, surowy `truncated` z `state_tokens`, `head_tokens`,
`tail_tokens`, `dropped_tokens`, `head_share` oraz `think_questions`; brak pola nie
staje się false, zerem ani pustym obiektem. Pozostają `longest_prompt_tokens` i
`second_order_branches`. `branches` nie mnoży się przez orders. `output_tokens`
może uwzględniać notes/stop/EOS również przy pominiętym drugim promptcie i nie
wyznacza samodzielnie `meta.think.used`.

Discovery zachowuje opcjonalne `layout`, `calibration_warning`, `think`
(`default`, `available`, `limits`, `calibration` z `content_sha256` i `status`),
inventory `early_exit` i `early_exit_default`. Klient nie syntetyzuje tych pól.
Udana odpowiedź na pytanie może zawierać dodatkowe pola `think` i `meta`.
Raw `think` zawiera `{skipped:"context"}` albo `{tokens,ms,calibration,no_think:{probabilities,confidence},text?}`;
Przy włączonej obsłudze thinking serwer dodaje `meta.think` z polami `used`
i `tokens` również w trybie `off` oraz dla pytań bez drugiego odczytu.
Kalibracja thinking ma własny identyfikator, niezależny od oznaczenia
odpowiedzi `validated`/`unvalidated`/`text`.

W Pythonie odczytaj dodatki z `response.raw["answers"][id]`, w TS również
z odpowiedzi typowanej. W C# sprawdź `response.Raw.Answers[id]?.Extra`.
Rust udostępnia dodatkowe pola udanej odpowiedzi w
`response.raw().answers[id].required()?.extra`. Przed odczytem uwzględnij
[pominięcia i błędy pytań](#api-307).

Zmiany pól opcji i obiektów wynikowych mogą wymagać dostosowania wywołań
konstruktorów C# oraz pełnych literałów struktur Rust. W Rust i C# pola
`lane`, `truncated`, `think_questions`, `layout`, `calibration_warning`,
`think`, `early_exit` i `early_exit_default` odczytuj z typowanych struktur
użycia oraz metadanych modelu.

Hosty agentów mogą też użyć narzędzi `decide`/`decide_many` przez opcjonalne
HTTP `/mcp` lub `basal mcp` (most stdio do `/v1/basal`). Transporty i schematy
MCP dostarcza CLI z oficjalnym `rmcp`; cztery SDK HTTP zachowują własne
kontrakty. Ustawienia, przykłady i limity: [MCP.md](MCP.md).

Pierwsze wydanie każdego SDK ma wersję `0.1.0`. Kolejne wersje i wydania
są niezależne dla każdej paczki. Paczki instaluje się z rejestrów poniższymi
poleceniami; samo zbudowanie repozytorium nie publikuje paczek.

| Język | Rejestr / paczka | Instalacja po publikacji | Kod |
|---|---|---|---|
| Python 3.11+ | PyPI: `basal-client` | `pip install basal-client` | [sdk/python](../sdk/python/README.md) |
| TypeScript / JavaScript | npm: `@itsoltech/basal-client` | `npm i @itsoltech/basal-client` | [sdk/typescript](../sdk/typescript/README.md) |
| C# / .NET 8+ | NuGet: `ITSOL.Basal.Client` | `dotnet add package ITSOL.Basal.Client` | [sdk/csharp](../sdk/csharp/README.md) |
| Rust 1.95+ | crates.io: `basal-client` | `cargo add basal-client` | [sdk/rust](../sdk/rust/README.md) |

Każde SDK ma niezależną wersję w swoim manifeście. Poprawka TypeScriptu może
wydać tylko npm 0.1.1, gdy Python, C# i Rust pozostają na 0.1.0.
Wersja opisu kontraktu `contracts/basal/openapi.json` oraz wersja silnika są
oddzielne od wersji paczek. Rust SDK jest osobnym, publikowalnym crate'em;
nie zależy od `basal-core`, `basal-gpu` ani `basal-cli`.

| SDK | Źródło wersji | Tag wydania | Changelog |
|---|---|---|---|
| Python | `sdk/python/pyproject.toml` | `sdk-python-vX.Y.Z` | [Python](../sdk/python/CHANGELOG.md) |
| TypeScript/JavaScript | `sdk/typescript/package.json` | `sdk-typescript-vX.Y.Z` | [npm](../sdk/typescript/CHANGELOG.md) |
| C# | `sdk/csharp/ITSOL.Basal.Client/ITSOL.Basal.Client.csproj` | `sdk-csharp-vX.Y.Z` | [NuGet](../sdk/csharp/CHANGELOG.md) |
| Rust | `sdk/rust/Cargo.toml` | `sdk-rust-vX.Y.Z` | [crates.io](../sdk/rust/CHANGELOG.md) |

## Batch i Files API

### Dwie ścieżki tworzenia batcha

Nowe zasoby `client.files` i `client.batches` udostępniają przepływ podobny do OpenAI
oraz uproszczone `create` z listą requestów. Dotychczasowe metody pozostają dostępne.
Ta warstwa wymaga SDK Python, TypeScript/JavaScript lub C# **0.5.0+**, albo Rust **0.6.0+**.
Zgodność dotyczy nazw zasobów i przepływu: `body` nadal ma format
Basala, a nie Chat Completions ani Responses API OpenAI.

Przykład TypeScript/JavaScript — wspólne przygotowanie zwykłych payloadów Basala:

```typescript
import { BasalClient, batchInput, buildRequest, choice } from "@itsoltech/basal-client";

const client = new BasalClient({
  baseUrl: "http://127.0.0.1:8000",
});
const questions = {
  department: choice("Dział?", { returns: "Zwroty", support: "Wsparcie" }),
};
const requests = [
  { custom_id: "ticket-1", body: buildRequest("Chcę zwrócić telefon.", questions, {}) },
  { custom_id: "ticket-2", body: buildRequest("Nie mogę się zalogować.", questions, {}) },
];
```

Wybierz jedną ze ścieżek. Pierwsza daje jawny dostęp do pliku:

```typescript
const file = await client.files.create({
  file: batchInput(requests), filename: "tickets.jsonl", purpose: "batch",
});
const batch = await client.batches.create({ input_file_id: file.id });
const current = await client.batches.retrieve(batch.id);
if (current.output_file_id) {
  const bytes = await client.files.content(current.output_file_id);
}
```

Druga sama przygotowuje JSONL, przesyła plik i tworzy batch:

```typescript
const batch = await client.batches.create({ requests });
console.log(batch.id); // zachowaj, aby wznowić odczyt po restarcie aplikacji
```

Obie ścieżki przyjmują metadane i retencję wyników. Domyślne i obecnie jedyne wartości
endpointu/okna to `/v1/basal` i `24h`. Podaj **dokładnie jedno** z pól `input_file_id`
albo `requests`. Wspólne, opcjonalne oczekiwanie i parsowanie wyników:

```typescript
const done = await client.batches.wait(batch.id, {
  timeoutMs: 10 * 60_000, pollIntervalMs: 5_000,
});
console.log(done.status, done.request_counts, done.errors);

for await (const record of client.batches.results(batch.id, {
  maxBytes: 64 * 1024 * 1024,
})) {
  console.log(record.custom_id, record.response?.body, record.error);
}
```

`create` zwraca przyjęte zadanie i nie czeka na inferencję. `wait` domyślnie czeka
600 sekund, odpytując co 5 sekund; zwraca także terminalne `failed`, `expired`
i `cancelled`. Timeout lub przerwanie oczekiwania nie anuluje zadania na serwerze.
Błąd timeoutu zawiera ID i ostatni zaobserwowany stan. Błędy HTTP nie są automatycznie
ponawiane. `cancel` pozostaje jawną operacją.

`results` wymaga stanu terminalnego i samo nie czeka. Odczytuje najpierw plik wyników,
potem plik błędów, także po wygaśnięciu/anulowaniu; identyczne ID plików odczytuje raz.
Wyniki kojarz po `custom_id`, bez zakładania kolejności. Błędy walidacji całego batcha
pozostają w `done.errors`; brak plików oznacza pustą iterację.

Każdy plik jest **buforowany z limitem** (domyślnie 8 MiB lub limit klienta), a następnie
parsowany po jednym wierszu. To nie jest pobieranie pliku dowolnej wielkości w stałej
pamięci. Limit można jawnie zmienić. Błędny UTF-8, JSON lub koperta wyniku przerywa
iterację błędem z ID pliku i numerem wiersza. Uproszczone `create` również buforuje
wejście: do 50 000 rekordów i 200 000 000 bajtów JSONL; serwer może mieć niższe limity.

Przy błędzie tworzenia **po udanym uploadzie** błąd zgłoszenia zachowuje ID pliku,
klucz idempotencji i przyczynę. Wznów tworzenie przez `input_file_id` z tym samym
kluczem, metadanymi i retencją. Ponowne `create({requests})` przesłałoby kolejny plik.
SDK nie usuwa pliku po niepewnym wyniku operacji i nie ponawia tworzenia automatycznie.

| SDK | Zasoby | Oczekiwanie | Odczyt rekordów |
|---|---|---|---|
| Python sync/async | `client.files`, `client.batches` | `wait(id, timeout=600, poll_interval=5)` | `results(id)`; `for` / `async for` |
| TypeScript/JavaScript | `client.files`, `client.batches` | `wait(id, {timeoutMs, pollIntervalMs})` | `results(id)`; `for await` |
| C# | `client.Files`, `client.Batches` | `WaitAsync(id, timeout, pollInterval)` | `ResultsAsync(id)`; `await foreach` |
| Rust | `client.files()`, `client.batches()` | `wait(id, BatchWaitOptions)` | `results(id)`; `cursor.next().await` |

W Rust `create` przyjmuje `CreateBatchRequest` albo `CreateBatchFromRequests` przez
konwersje typów. W C# `CreateAsync` ma przeciążenia dla `CreateBatchRequest` i listy
`BatchInputLine`. Szczegóły, typy błędów i przykłady znajdują się w README każdego SDK.

### Wcześniejsze metody i wymagania serwera

Obsługa wymaga serwera basal-rs **0.1.12+** z włączonymi batchami oraz SDK:
Python, TypeScript/JavaScript i C# **0.4.0+**, Rust **0.5.0+**.
SDK Python/npm/C# **0.6.0** i Rust **0.7.0** usunęły parametry `api_key`/`apiKey`
i nie obsługują Batch/Files starszego serwera wymagającego tokenu w starym formacie.
Od wersji **0.7.0** Python/npm/C# i **0.8.0** Rust ponownie obsługują opcjonalny klucz
dla serwera z `auth.enabled` ([Klucze API](#klucze-api)). Bez `auth.enabled` klienci
korzystają z tej samej przestrzeni plików i batchy serwera bez klucza.

Przepływ aplikacji jest taki sam w każdym języku:

1. Przygotuj bajty pliku JSONL: każda linia zawiera `custom_id`, `method: POST`,
   `url: /v1/basal` i natywne `body`.
2. Wyślij plik przez Files API. Zachowaj zwrócony identyfikator pliku.
3. Utwórz batch z tym identyfikatorem i oknem `24h`. Opcjonalny
   `Idempotency-Key` chroni przed podwójnym utworzeniem po ponowieniu.
4. Odczytuj status w odstępach wybranych przez aplikację.
5. Pobierz pliki wskazane przez `output_file_id` oraz `error_file_id`.
   Także wygaśnięty lub anulowany batch może mieć częściowe wyniki.

SDK udostępniają upload, listowanie, odczyt metadanych, usuwanie i pobieranie
plików oraz tworzenie, listowanie, odczyt i anulowanie batchy. DTO obejmują
statusy, liczniki, metadane, błędy walidacji i opcje retencji. Python ma
wariant synchroniczny i asynchroniczny. Transport zachowuje opcjonalny klucz API, prefiks
proxy, limity odpowiedzi, timeouty, status HTTP i `Retry-After`; dotychczasowe metody nie
ponawiają żądań ani nie odpytują statusu automatycznie. Nowe `wait` jawnie uruchamia
odpytywanie ograniczone czasowo.

Pobieranie zwraca surowe bajty JSONL, z jawnym limitem wielkości odpowiedzi.
Dla metod zwracających bufor zwiększaj limit świadomie: odpowiedź jest
przechowywana w pamięci. C# udostępnia również pobieranie do strumienia
z jawnym limitem bajtów. Biblioteka nie pobiera adresów URL podanych w rekordach. Batch API
obsługuje obecnie wyłącznie format `/v1/basal`; System One nie jest formatem
rekordów batchowych. Batch nie wykonuje `rank` ani złożonych reguł decyzyjnych.
Rekordy zawierają JSON. Multipart służy tu do wysłania pliku JSONL przez Files API.
Aby dołączyć media do samej decyzji jako pliki, użyj wywołania online.
Online ma pierwszeństwo, a okno `24h` jest terminem
wygaśnięcia, nie gwarancją ukończenia.

Przykłady dla każdego języka: [Python](../sdk/python/README.md),
[TypeScript](../sdk/typescript/README.md), [C#](../sdk/csharp/README.md),
[Rust](../sdk/rust/README.md). Kontrakt: [Batch OpenAPI](../contracts/batches/openapi.json).
Konfiguracja serwera i format JSONL: [BATCHES.md](BATCHES.md).

## Basal 2.0 i Omni

SDK obsługują typowane `tool`, 2–255 opcji choice/score/act (zależnie od modelu),
cele multi `threshold`/`exact`/`iou`/`f1` i ograniczenia `exclusive`/`fallback`.
Przy celach innych niż threshold odpowiedź nie wymaga `threshold`; zwraca
`objective`, `expected_score` i diagnostykę ograniczeń. Tool zwraca decyzję,
ranking albo zbiór narzędzi i odroczenie; SDK nie wykonuje narzędzi.
Pominięte `extra` zostawia domyślne opcje serwera: `answer_directly`, `ask_user`
i `none` dla jednego narzędzia, brak w trybie multi. Pusta lista je wyłącza.
`description_chars` (`DescriptionChars` w .NET) steruje skracaniem opisów narzędzi
po normalizacji białych znaków. Pominięcie zachowuje limit serwera 300 punktów
kodowych Unicode; `0` wyłącza skracanie. Dodatni limit skraca na granicy słowa,
gdy jest to możliwe, i dopisuje wielokropek. SDK przekazuje oryginalne definicje.

Opcje żądania obejmują `lang`, `media` i `detail`. Pomocniki dla `media` kodują
bajty do base64. Obraz i audio wymagają serwera
Omni z CUDA i włączonymi mediami. Status kalibracji `text` jest akceptowany,
ale nie oznacza potwierdzonej kalibracji mediów. Typowane usage i metadane
obejmują liczbę tokenów/mediów, kolejności oraz format promptu.

<a id="zadania-basal-21"></a>
<a id="api-305"></a>
<a id="api-306"></a>

## API 3.0.7

Przed wysłaniem decyzji sprawdź `GET /v1/capabilities`. Opcjonalne
`?model=` wybiera dokładną nazwę z `/v1/models`. Gdy sprawdzasz inny model
niż domyślny, podaj tę samą nazwę również przy decyzji. Odczytaj `question_types`,
`options`, `request` i `limits`, w tym `rank_max_candidates`.

| SDK | Możliwości domyślnego modelu | Ranking | Pliki w opcjach decyzji online |
|---|---|---|---|
| Python | `client.capabilities()` | `rank(...)` | `files`, np. `["paragon.jpg"]` |
| TypeScript / JavaScript | `await client.capabilities()` | `rank(...)` | `files`, lista `Blob` lub `File` |
| C# | `await client.CapabilitiesAsync()` | `q.Rank(...)` | `DecisionOptions.Files` z obiektami `MediaFile` |
| Rust | `client.capabilities(None).await?` | `rank(...)` lub `rank_with_options(...)` | `DecisionOptions.files` z wycinkiem `MediaFile` |

`rank` przyjmuje instrukcję z symbolem `{candidate}` i mapę lub listę
kandydatów. Wynik zawiera `ranking` oraz klucz `top`. Liczba `top`
w pytaniu określa rozmiar finału `choice`, a `limit` ogranicza liczbę pozycji
wyniku. To osobny typ pytania. Pole `rank` w `tool` nadal dotyczy narzędzi.

```python
from basal_client import BasalClient, QuestionError, RankAnswer, rank

with BasalClient() as client:
    result = client.decide(
        "Jak odesłać uszkodzony produkt?",
        {"artykuly": rank("Czy {candidate} odpowiada na pytanie?",
                          {"zwrot": "Procedura zwrotu", "status": "Śledzenie paczki"})},
        trace=True, errors="per_question",
    )
    answer = result.answers["artykuly"]
    if isinstance(answer, QuestionError):
        print(answer.code, answer.error)
    elif isinstance(answer, RankAnswer):
        print(answer.top, answer.ranking)
    print(result.trace)
```

`ask_if` filtruje wynik na podstawie odpowiedzi na wskazane pytania.
`depends_on` deklaruje zależności bez dopisywania odpowiedzi do promptu.
Przy `errors: "per_question"` sprawdź błędy również po HTTP 200.
`usage.errors` podaje identyfikatory błędnych pytań, `usage.skipped` pominiętych.
Przy `trace: true` mapa `trace` podaje m.in. `action` i `reason` dla każdego ID.
`review: true` w odpowiedzi oznacza, że serwer wybrał ją do kontroli przez człowieka.

| SDK | Pominięte pytanie | Błąd pytania |
|---|---|---|
| Python | `None` | `isinstance(answer, QuestionError)` |
| TypeScript / JavaScript | `answer === null` | `isQuestionError(answer)` |
| C# | `field.Skipped` | `field.Error`. Sprawdź przed odczytem `field.Result` |
| Rust | `AnswerResult::Skipped` | `AnswerResult::Error(_)`. Odczytaj pojedynczy wynik przez `response.answer(id)?` |

Dla `choice`, `noul` i `score` podaj `coverage`, aby dostać `answer_set`.
`max_error` to jedna liczba z przedziału (0, 1). W odpowiedzi sprawdź
`abstain` przed automatycznym wykorzystaniem wyniku. `noul` i `score`
przyjmują też `decision_rule`. Odczytaj `decision.key`, aby uzyskać wynik
reguły. Dla `score` wartość oczekiwana poziomu nadal jest w polu `score`.

```typescript
import { BasalClient, choice, isQuestionError, noul } from "@itsoltech/basal-client";

const client = new BasalClient();
const result = await client.decide("Przesyłka dotarła uszkodzona. Proszę o wymianę.", {
  damage: noul("Czy produkt był uszkodzony?", { decision_rule: "builtin:argmax-v1" }),
  remedy: choice("Czego chce klient?", { refund: "Zwrot pieniędzy", replace: "Wymiana" },
                 { ask_if: { damage: ["yes"] }, coverage: 0.9, max_error: 0.05 }),
}, { trace: true, errors: "per_question" });

const answer = result.answers.remedy;
if (answer === null) console.log("Pominięto pytanie");
else if (isQuestionError(answer)) console.error(answer.error);
else if (answer.abstain || answer.review) console.log("Do sprawdzenia", answer.answer_set);
else console.log(answer.choice);
```

Dla modelu z `multipart` w `request.media_upload` dołącz pliki przez
`files`. SDK wyśle JSON w części `request` i powtarzane części `media`.
Elementy `media` z JSON-u poprzedzają pliki. Łącznie obowiązuje limit
ośmiu elementów. Wysyłaj media osobno od `rank` i `decision_rule`.
Dla [kaskad z polityką review](ROUTING.md) użyj surowej odpowiedzi. Przed automatyzacją
sprawdź nazwę usługi, wersję, sygnaturę polityki oraz pola `automated` i `abstain` każdego pytania.
Przykłady znajdziesz w README poszczególnych SDK.

Szczegóły oraz przykłady HTTP zawiera [opis API](SYSTEM_ONE.md#v1basal).

Przy migracji C# sprawdź argumenty pozycyjne i dekonstrukcję `DecisionOptions`.
Pole `Question.MaxError` ma teraz typ `double?`. Surowy wynik rankingu
kandydatów odczytaj z `Answer.CandidateRanking`, a narzędzi z `Answer.Ranking`.
W Rust wartości w `DecisionResponse.answers` mają typ `AnswerOutcome`.
Warianty `Ranking::Candidates` i `Ranking::Tools` rozróżniają oba rodzaje rankingu.

## Python

Wariant klasy daje dokładne typy nazwanych pól, bez osobnej klasy odpowiedzi:

```python
from basal_client import BasalClient, ChoiceAnswer, NoulAnswer, Questions, choice, noul

routing = choice("Do którego działu skierować zgłoszenie?", {"returns": "Zwroty", "support": "Wsparcie techniczne"})

class TicketQuestions(Questions):
    department = routing
    second_department = routing
    urgent = noul("Czy sprawa jest pilna?")

with BasalClient("http://127.0.0.1:8000") as client:
    response = client.decide("Klient prosi o zwrot pieniędzy za uszkodzony telefon.", TicketQuestions)
    for field in (response.answers.department, response.answers.second_department):
        if isinstance(field, ChoiceAnswer):
            print(field.choice)
    urgent = response.answers.urgent
    if isinstance(urgent, NoulAnswer):
        print(urgent.noul)
```

Można też przekazać zwykły słownik z tymi samymi fabrykami:

```python
with BasalClient() as client:
    response = client.decide("Telefon jest uszkodzony.", {
        "department": routing,
        "second_department": routing,
    })
    print(response.answers["department"])
    print(response.answer("second_department"))
```

Wariant słownika zwraca wartości typu `AnswerResult` pod kluczami żądania.
Klasa zawęża typ poprawnej odpowiedzi do typu pytania. W obu wariantach
uwzględnij `None` i `QuestionError`. Klasę przekaż bez `()`. Pola
można dziedziczyć, a nazwy zaczynające się od `_` są zarezerwowane. SDK nie wywołuje
konstruktorów użytkownika przy tworzeniu odpowiedzi. Nazwy opcji choice pozostają
w Pythonie typu `str`. Nie są wywnioskowanym literal union.
`AsyncBasalClient` obsługuje oba warianty z `await` i `async with`.

Dla zgodności z mypy i Pyright nadpisuj odziedziczone pole pytaniem tego samego rodzaju.
Mypy nie pozwala zmienić rodzaju ani usunąć pola przez `None`. Kolejność pól wynika
z odwróconego MRO Pythona: w `class D(M1, M2)` pola `M2` poprzedzają pola `M1`,
a nadpisane pole zachowuje pierwotną pozycję. Definicje można też przechowywać
w zwykłych klasach i dataclasses; poza `Questions` nadal są definicjami.
Typowane kontenery odpowiedzi nie obsługują protokołów copy/pickle. Do cache
i przekazywania wyniku między procesami serializuj `response.raw` jako JSON;
`copy.deepcopy(response.raw)` daje niezależną kopię natywnego wyniku.

## TypeScript / JavaScript

```typescript
import { BasalClient, choice, noul } from "@itsoltech/basal-client";

const client = new BasalClient({ baseUrl: "http://127.0.0.1:8000" });
const response = await client.decide("Klient prosi o zwrot pieniędzy za uszkodzony telefon.", {
  department: choice("Do którego działu skierować zgłoszenie?", { returns: "Zwroty", support: "Wsparcie techniczne" }),
  urgent: noul("Czy sprawa jest pilna?"),
});
console.log(response.answers.department.choice); // "returns" | "support"
console.log(response.answers.urgent.noul);        // number
```

Paczka zawiera ESM, CommonJS i deklaracje typów. CommonJS:
`const { BasalClient } = require("@itsoltech/basal-client")`.
Wymaga Node.js 22+ albo przeglądarki z `fetch` i `AbortController`.
Transport można wstrzyknąć przez `fetch: adapter`, zachowując kontrakt Web Fetch API:
`(input: RequestInput, init?: RequestInit) => Promise<Response>`, gdzie
`RequestInput = string | URL | Request`. Adapter innego klienta HTTP zwraca standardowy
`Response` z body i nagłówkami; musi respektować `signal`, `redirect: "error"`,
`credentials: "omit"` i weryfikację TLS. SDK nie instaluje dodatkowego klienta HTTP.
Przykład: [README npm](../sdk/typescript/README.md).
Bezpośrednie wywołanie z przeglądarki wymaga CORS w reverse proxy; basal-rs
domyślnie nie włącza CORS. Klucze API trzymaj po stronie serwera aplikacji.

## C#

```csharp
using ITSOL.Basal;

using var client = new BasalClient();
// These criteria may be loaded asynchronously from a database before preparation.
var criteria = new Dictionary<string, string> { ["returns"] = "Zwroty", ["support"] = "Wsparcie techniczne" };
var questions = QuestionBuilder.Prepare(q => new
{
    Department = q.Choice("Do którego działu skierować zgłoszenie?", criteria),
    Urgent = q.Noul("Czy sprawa jest pilna?"),
});
var response = await client.DecideAsync("Klient prosi o zwrot pieniędzy za uszkodzony telefon.",
    new { questions.Department, questions.Urgent });
Console.WriteLine($"Dział: {response.Answers.Department.Choice}, P(tak): {response.Answers.Urgent.Noul}");
```

`QuestionBuilder.Prepare` pozwala przygotować pytania wcześniej, po asynchronicznym
odczycie enumów/kryteriów z bazy. Gotowy obiekt jest szablonem, który można współdzielić.
Wywołanie `client.DecideAsync(state, new { Department = questions.Department })` wybiera
pole i tworzy nowy, dokładnie typowany obiekt odpowiedzi. Można przekazać cały anonimowy
szablon, zmienić nazwę pola lub przypisać tę samą definicję pod kilkoma nazwami.
Każde wywołanie ma niezależne pola odpowiedzi; szablon nie przechowuje wyników.

Przeciążenie obiektowe jest metodą rozszerzającą w `ITSOL.Basal`. Dla nazwanych kształtów
wymaga publicznego konstruktora z parametrami odpowiadającymi publicznym polom odpowiedzi,
np. positional record. Inną klasę przygotowanych pytań można przekazać przez wybór jej
pól do anonimowego obiektu. Konstruktor odpowiedzi uruchamia się przed HTTP, a kolejność
pytań odpowiada parametrom konstruktora wybranego kształtu. Konstruktor musi zachować
otrzymane pola pod odpowiadającymi im nazwami; zamiana pól jest odrzucana przed HTTP.
Przekaż konkretny typ szablonu; zmienna typu bazowego/interfejsu jest odrzucana, aby
nie zgubić pytań z typu pochodnego. Jawnego ID z `q.Add` nie można powtórzyć przez aliasy.
Token anulowania przekazuj jako `cancellationToken: token`. Przykłady i zakres kopiowania:
[README .NET](../sdk/csharp/README.md). Nadal dostępna jest fabryka inline:

```csharp
var response = await client.DecideAsync(state, q => new
{
    Department = q.Choice("Do którego działu skierować zgłoszenie?", criteria),
    Urgent = q.Noul("Czy sprawa jest pilna?"),
});
```

Fabryka uruchamia się raz i może zwracać anonimowy obiekt albo własną klasę.
Musi działać synchronicznie; przygotowanie asynchroniczne wykonaj przed `DecideAsync`.
Fabryki zwracające `Task` albo `ValueTask` są odrzucane przez kompilator.
Klucze requestu wynikają z nazw pól: tutaj `Department` i `Urgent`, z zachowaniem wielkości liter.
Nie trzeba powtarzać nazwy w osobnym stringu. Fabryki `q.Choice`, `q.Noul`, `q.Score`,
`q.Multi`, `q.Act`, `q.Tool` i `q.Rank` zwracają dokładnie typowane pola. Pola czyta się po `await`;
wszystkie stają się dostępne dopiero po poprawnej walidacji całej odpowiedzi.
Tę samą definicję można przypisać przez `Department = q.Choice(routing)` i
`SecondDepartment = q.Choice(routing)`; każde wywołanie tworzy odrębne pole odpowiedzi. Wariant słownika przez
`Create(...)` albo `IReadOnlyDictionary<string, QuestionSpec>` daje
`response.Answers["department"]` / `response.Answer("department")` typu `AnswerResult?`,
który można zawęzić przez pattern matching. Przykład własnej klasy i zasady
lifecycle buildera: [README .NET](../sdk/csharp/README.md).
W fabryce inline współdziel definicje pytań, ale twórz pola odpowiedzi od nowa przy każdym wywołaniu.
SDK przed HTTP odrzuca pola z innej fabryki oraz jedno pole użyte pod dwiema różnymi nazwami.
Nazwy odczytywane są przez wbudowaną refleksję .NET z publicznych pól/właściwości zwracanego typu;
nie dodano zależności ani generatora. Kolejność pytań wynika z tworzenia pól w fabryce.
`q.Add("custom_id", definition)` pozostaje opcją dla jawnego ID. Opcje decyzji i CancellationToken
są dostępne zarówno dla słownika, jak i fabryki obiektu.
Jawne ID z `q.Add` ma pierwszeństwo przed nazwą pola. Dla automatycznych nazw
użyj anonimowego obiektu, record, klasy albo struct. Krotki z automatycznymi ID
są odrzucane, ponieważ aliasy ich elementów nie są dostępne w runtime.
Obsługiwane są publiczne pola i właściwości klas bazowych; odziedziczone właściwości
interfejsów i ukryte pola o powtórzonych nazwach nie są obsługiwane.

Klient przyjmuje też zewnętrzny `HttpClient`, np. z `IHttpClientFactory`,
i nie przejmuje jego ownership. Ustaw `AllowAutoRedirect=false` w jego handlerze.
Stan obiektowy, kryteria i macierz kosztów tworzysz przez `JsonObject` / `JsonArray`.
Przeciążenie `DecideAsync(JsonObject)` pozwala wysłać pełny natywny JSON, także
jawne `instructions: null`; null w opcjonalnych polach DTO oznacza ich pominięcie.
Przykład do kompilacji: [Decide](../sdk/csharp/examples/Decide/Program.cs).

## Rust

```rust,no_run
use basal_client::{choice, noul, questions, Client};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let client = Client::new("http://127.0.0.1:8000")?;
    let department = choice(
        "Do którego działu skierować zgłoszenie?",
        &[("returns", "Zwroty"), ("support", "Wsparcie techniczne")],
    )?;
    let urgent = noul("Czy sprawa jest pilna?")?;
    let questions = questions! {
        department: &department,
        second_department: &department,
        urgent: &urgent,
    }?;
    let response = client.decide("Klient prosi o zwrot pieniędzy za uszkodzony telefon.", &questions).await?;
    let answers = response.answers()?;
    println!("Dział: {}, P(tak): {}", answers.department.choice, answers.urgent.noul);
    println!("Drugie pytanie: {}", answers.second_department.choice);
    Ok(())
}
```

Makro jest dostępne od Rust SDK **0.2.0**. Dodaj runtime: `cargo add tokio --features macros,rt-multi-thread`.
Makro `questions!` wyprowadza typy pól odpowiedzi; nazwy pól stają się kluczami requestu.
Dla dynamicznych kluczy użyj `Questions::new().with("department", &department)?` i
`response.choice("department")?.choice` albo dopasuj enum z `response.answer("department")?`.
`Question.criteria` przyjmuje obiekt/tablicę JSON; `Question.extra` i
`DecisionRequest.extra` obsługują pola rozszerzeń. Nie powtarzaj w `extra`
pól nazwanych w strukturze. Przykład do kompilacji:
[decide.rs](../sdk/rust/examples/decide.rs).

## Typowane pytania i odpowiedzi

Fabryki mają wspólny schemat: instrukcja, wymagane kryteria/poziomy/koszty oraz opcje
konkretnego typu. Odpowiadają im klasy/typy ChoiceQuestion, NoulQuestion, ScoreQuestion,
MultiQuestion, ActQuestion, ToolQuestion i RankQuestion. Choice/score wymaga 2–255 opcji (limity starszych
modeli sprawdza serwer); multi co najmniej jednej.
Opcje multi nie zawierają evidence. Act przyjmuje pełną macierz kosztów z wierszem
na każdą akcję i kosztem dla każdego outcome; bez criteria używa true/false.
TypeScript wyprowadza klucze outcomes z criteria (domyślnie true/false), wymaga
ich w każdym wierszu kosztów i ogranicza defer_action do kluczy akcji.
Helpery obejmują tekstowe instrukcje i opisy; pełny JSON nadal obsługuje natywne rozszerzenia.

Każdy typ pytania określa typ udanego wyniku. W TS `response.answers.department.choice` jest
wywnioskowany jako union kluczy kryteriów, a `response.answers.urgent.noul` jako number.
Python obsługuje dwa warianty: klasa `Questions` daje nazwane, dokładnie typowane
pola w `response.answers`, a słownik daje mapę sprawdzonych odpowiedzi z typem-union.
C# zachowuje kształt obiektu z fabryki i daje np. `response.Answers.Department.Choice`;
pola wiążą się z kluczami, nie z tożsamością definicji. Rust od 0.2.0 zachowuje nazwane
pola przez `questions!`: `response.answers()?.department.choice`. Dynamiczna mapa daje enum
z `response.answer("department")?` lub sprawdzony widok z `response.choice("department")?`.
Warianty udanych odpowiedzi mają wymagane pola odpowiedniego typu. W Rust końcowe `?`
propaguje błąd walidacji lub nieznanego klucza; nie jest unwrapem opcjonalnego pola.
W Python wyniki są dataclass, w C# record, w Rust pożyczonymi widokami.
Evidence w obsługujących je wynikach ma pustą kolekcję zamiast null, gdy nie zwrócono spanów.
Wyniki act w Python/C# udostępniają też opcjonalne `refused`/`max_error`
(`Refused`/`MaxError`): komunikaty serwera o odmowie lub niedostępnym certyfikowanym progu.
Wymagane pola wyniku pozostają nieopcjonalne. Dodatkowe pola pozostają w odpowiedzi raw;
TS zachowuje ją w `response.raw`.

Typowana ścieżka waliduje wymagane pola udanych odpowiedzi. Brak pola,
zły typ pytania albo nieznana choice/akcja daje błąd SDK. Nie zastępuje to walidacji
capabilities, kalibracji ani jakości decyzji po stronie modelu. Nie zmienia liczb ani
kolejności kryteriów. Wszystkie SDK (Rust od 0.2.0) pozwalają użyć jednej definicji pod
kilkoma kluczami; odpowiedzi rozróżnia klucz. `answer()` / `Answer()` przyjmuje klucz
(C# udostępnia tę metodę w wariancie słownika). Rust 0.1.0 odrzucał ponowne użycie
tej samej definicji; migracja do 0.2.0 wymaga zastąpienia `answer(&question)` odczytem
po kluczu lub przez nazwane pola z `questions!`.
Obiekty przechowują kopię wejścia, a mapę pytań utrwala się przed wysłaniem.
Klas pytań nie należy modyfikować podczas oczekiwania na odpowiedź. Nie dodano zależności.

Pełny request: `decide(request)` w Python/TS, `DecideAsync(request)` w C#,
`decide_request(&request)` w Rust. Namespace C#: `ITSOL.Basal`.

## Klucze API

Klucze API są opcjonalne i domyślnie wyłączone po stronie serwera. Serwer z
`auth.enabled: true` wymaga nagłówka `Authorization: Bearer <klucz>` na każdej
trasie poza `/health` i `/health/batches` (oraz domyślnie `/metrics`). Klucz tworzy
`basal keys create`. Bez `auth.enabled` serwer ignoruje ten nagłówek, więc klient
bez klucza działa jak dotychczas.

Klucz przekaż jawnie przez `api_key` w Pythonie (`BasalClient` i `AsyncBasalClient`),
`apiKey` w `BasalClientOptions` TypeScriptu, nazwany parametr `apiKey` obu konstruktorów C#
lub `ClientOptions::api_key` w Rust. Klient dodaje go do żądań decyzji,
metadanych i Batch/Files. SDK traktują klucz jako nieprzezroczysty napis: odrzucają
tylko pustą wartość lub znaki nowej linii (Rust także bajty niedozwolone w nagłówku)
i nie sprawdzają formatu. SDK nie czytają zmiennych środowiskowych; przykłady w
README pobierają klucz jawnie z `BASAL_API_KEY`:

```python
import os
from basal_client import BasalClient

client = BasalClient("https://basal.example.com", api_key=os.environ.get("BASAL_API_KEY"))
```

Brakujący, nieznany, odwołany lub wygasły klucz daje 401 z kodem `invalid_api_key`
i nagłówkiem `WWW-Authenticate: Bearer`; klucz bez uprawnienia do trasy daje 403 z
kodem `insufficient_scope`. Niedostępna baza kluczy daje 503. SDK zgłaszają te
odpowiedzi istniejącymi typami błędów HTTP (`BasalHTTPError`, `BasalHttpException`,
`Error::Http`) z komunikatem wskazującym brak klucza lub uprawnienia. Klucz nie trafia
do komunikatów błędów ani reprezentacji tekstowej klienta. Kontrakt Batch OpenAPI
**0.3.0** opisuje schemat `bearerAuth` jako opcjonalny oraz odpowiedzi 401 i 403.

Obsługa została sprawdzona kompilacją i lintami klientów. Zachowanie z serwerem z
włączonymi kluczami nie zostało zmierzone w ramach tej zmiany SDK.

## Kontrakt i zachowanie klientów

[contracts/basal/openapi.json](../contracts/basal/openapi.json) opisuje natywny
kontrakt na podstawie handlerów basal-rs, parsera i budowania odpowiedzi.
Jest utrzymywanym opisem kanonicznych pól, z dopuszczeniem rozszerzeń, a nie
schematem wygenerowanym z OpenAPI TypeSafe. Przy zmianie natywnego API
aktualizuj kontrakt i DTO we wszystkich czterech SDK.

- `decide` / `DecideAsync`: `POST /v1/basal`, pełna odpowiedź `model`, `answers`, `usage`.
- `models` / `ModelsAsync`: `GET /v1/models`.
- `capabilities` / `CapabilitiesAsync` obsługuje `GET /v1/capabilities`.
- Wymagane jest HTTPS. HTTP jest dopuszczalne dla loopback, np. lokalnego serwera lub
  tunelu SSH. URL nie może zawierać danych logowania, query ani fragmentu.
- URL to root serwera, opcjonalnie z prefiksem proxy, np. `https://example.com/basal`.
  Pomiń końcowe `/v1`. SDK dopisuje ścieżkę zasobu, np. `v1/basal` lub `v1/capabilities`.
- `model` jest opcjonalny. W basal-rs wybiera model po dokładnej nazwie z `/v1/models`;
  bez niego działa `default_model`. Oryginalny serwer upstream ignoruje to pole.
- SDK wysyła stan jako JSON; renderowanie stanu, kalibracja i decyzje należą do serwera.
- Dostępne typy pytań to `choice`, `noul`, `score`, `multi`, `act`, `tool` i `rank`.
  Natywne choice/score przyjmuje 2–255 opcji w formacie 2; limity starszych modeli sprawdza
  serwer. `multi` i `rank` nie obsługują `evidence`.
- SDK zachowuje natywne prawdopodobieństwa i confidence. Dla choice/noul/score/act
  `confidence = max(p)`. Multi ma niezależne P(tak) i `set_confidence`.
- Kolejność kryteriów wpływa na obliczenia. Nie sortuj kluczy. W JS numeryczne klucze
  obiektu są enumerowane rosnąco; używaj nazw tekstowych lub uporządkowanej tablicy score.
- `evidence.start/end` liczą znaki Unicode. Nie są offsetami UTF-8 ani UTF-16.
  Najłatwiej korzystać z gotowego `evidence.text`.
  Krótki tekst może dać pusty span z prawdopodobieństwem 0 i `end < start`;
  SDK zachowuje go zgodnie z natywną odpowiedzią.
- Klient nie wykonuje akcji wskazanej przez `act`.

Domyślny timeout wynosi 120 sekund. JS, C# i Rust obejmują nim całe żądanie
wraz z odczytem odpowiedzi. Python stosuje timeout dla faz connect/read/write/pool
HTTPX ([semantyka timeoutów](https://www.python-httpx.org/advanced/timeouts/)).
JS przyjmuje `AbortSignal`, C# `CancellationToken`; w Rust anulowanie polega na
porzuceniu future, a w Pythonie async na anulowaniu zadania. Anulowanie po stronie
klienta nie gwarantuje przerwania inferencji na serwerze.

Błędy zachowują status HTTP, body oraz surowe `Retry-After`; dla body bez JSON
zachowują tekst. Natywna walidacja/usage/unsupported daje 422, Internal 500,
brak pamięci GPU 503 `OUT_OF_MEMORY`, a przeciążenie 503 `OVERLOADED`
z `Retry-After: 1`. Natywne odpowiedzi zawierają `error` i `code`. Przy 422
pole `detail` opisuje błąd. TypeSafe zachowuje 529 przy przeciążeniu. Durable Internal pozostaje retry z końcowym
`execution_failed`, a nie online 503. Limit body HTTP nadal daje 413.
Brak połączenia, timeout i niepoprawna odpowiedź JSON są oddzielone od błędów
HTTP. Nie ma automatycznych retry: ponowienie może uruchomić kolejną inferencję.
Domyślne transporty nie podążają za przekierowaniami. Opcjonalny klucz API opisuje
sekcja [Klucze API](#klucze-api); 401 i 403 są zwykłymi błędami HTTP z zachowanym body.

Domyślny limit odpowiedzi wynosi 8 MiB i obejmuje również body błędów. Klienty
liczą rzeczywiste bajty strumienia; parametr limitu opisują README paczek.
Python żąda `Accept-Encoding: identity` i odrzuca skompresowane odpowiedzi przed
uruchomieniem dekompresora. Proxy musi zwracać temu klientowi nieskompresowany JSON.
Python ignoruje konfigurację proxy/certyfikatów ze środowiska (`trust_env=False`);
włączenie jej wymaga `trust_env=True`. Domyślny C# nie używa proxy środowiskowego.
Rust używa Hyper HTTP/1, Rustls z ring i platformowej weryfikacji certyfikatów,
bez proxy środowiskowego, AWS-LC ani CMake. Nie instaluje globalnego providera kryptografii.
TS używa ustawień sieciowych środowiska Fetch; żądania pomijają cookies i cache.

Python i TS zachowują odpowiedź jako obiekt JSON i sprawdzają tylko taki kształt
koperty. Rust i C# deserializują DTO. Wszystkie klienty zachowują dodatkowe pola
odpowiedzi; surowa ścieżka TypeScript/Python nie wykonuje pełnej walidacji schematu runtime.
Typowana ścieżka dodatkowo sprawdza wymagane pola wyników zgodnie z pytaniami.

## Lokalne budowanie paczek

```sh
python tools/sdk/check-versions.py
python -m pip install --require-hashes --only-binary=:all: -r tools/sdk/requirements-build.txt
python tools/sdk/build-python.py
python tools/sdk/audit-locks.py
npm --prefix sdk/typescript ci --ignore-scripts
npm --prefix sdk/typescript pack --pack-destination "$PWD/sdk/typescript/dist"
dotnet restore sdk/csharp/examples/Decide/Decide.csproj --locked-mode --configfile sdk/csharp/nuget.config
dotnet pack sdk/csharp/ITSOL.Basal.Client/ITSOL.Basal.Client.csproj --no-restore --configuration Release -p:ContinuousIntegrationBuild=true --output sdk/csharp/dist
cargo package --locked -p basal-client
```

Python można zainstalować lokalnie przez `pip install ./sdk/python`.
C#: dodaj `sdk/csharp/dist` jako lokalne źródło NuGet.
Rust: użyj zależności ścieżkowej na `sdk/rust` przed publikacją.

Lokalna instalacja npm wybiera archiwum na podstawie wersji paczki:

```sh
npm_sdk_version=$(python tools/sdk/check-versions.py --sdk typescript --version-only)
npm i "./sdk/typescript/dist/itsoltech-basal-client-$npm_sdk_version.tgz"
```

Po zbudowaniu `.crate` zależności samego SDK można sprawdzić przez
poniższe polecenia:

```sh
rust_sdk_version=$(python tools/sdk/check-versions.py --sdk rust --version-only)
cargo deny --manifest-path "target/package/basal-client-$rust_sdk_version/Cargo.toml" --locked check --config sdk/rust/deny.toml
```

Ta konfiguracja zachowuje reguły workspace bez wyjątku `paste`, którego graf SDK nie potrzebuje.

CI kompiluje SDK i przykłady, sprawdza wersje i metadane dystrybucji. Rust SDK
dziedziczy politykę lintów workspace. Projekt nie dodaje testów, frameworków
testowych ani bramek testowych. Kompilacja i pakowanie nie potwierdzają jakości
decyzji modelu, działania GPU ani udanej publikacji do rejestrów.
Wyniki pierwszej kontroli lokalnej opisuje [raport SDK](../reports/sdk-native-api-2026-10-13/README.md).
Porównanie z działającym natywnym API, weryfikację przeglądarki i poprawki bezpieczeństwa
opisuje [raport live](../reports/sdk-live-and-hardening-2026-10-13/README.md).

## Zależności i granice audytu

| Paczka | Zewnętrzne zależności runtime / rozwiązanego grafu | Budowanie dystrybucji |
|---|---|---|
| npm | 0 | jeden kompilator TypeScript 6.0.3; brak hooków instalacyjnych |
| NuGet | 0 | SDK .NET; brak skryptów i assetów build/buildTransitive w paczce |
| Python | HTTPX i jego graf: 7 paczek dla przypiętego Python 3.11 | jeden hash-locked backend Flit Core 4.1.0 |
| Rust | 56 Linux / 59 macOS / 56 Windows, z makrami i build dependencies | Hyper HTTP/1, Rustls i ring; bez Reqwest, AWS-LC, CMake, silnika i GPU |

Liczby Rust dotyczą niezależnie spakowanego locka, bez crate'a SDK i zależności dev.
Rozwiązanie grafu dla macOS/Windows nie oznacza wykonania na tych platformach.
Rust SDK włącza `serde_json/{preserve_order,float_roundtrip,arbitrary_precision}`;
`float_roundtrip` zachowuje liczby binary64, a raw JSON zachowuje zapis liczb.
Grafy, wersje i ograniczenia audytu są zapisane w raporcie live. Aplikacje powinny utrzymywać
własne locki: audyt przypiętego grafu nie obejmuje wszystkich przyszłych wersji dopuszczonych
przez zakresy bibliotek. Mniejsza liczba zależności ogranicza powierzchnię ataku,
ale nie zastępuje ochrony kont, runnerów i review aktualizacji.

Wyniki dla typowanych fabryk i odpowiedzi:
[raport typed SDK](../reports/sdk-typed-builders-2026-10-13/README.md),
[poprawki po review Opusa](../reports/sdk-typed-builders-2026-10-13/post-review/README.md).
Obsługę słownika i deklaratywnej klasy Python oraz odczytu po kluczu Python/TS
opisuje [raport dict/class](../reports/sdk-dict-class-2026-10-13/README.md).
Zakończenie review Opusa i poprawkę definicji w zwykłych klasach opisuje
[uzupełnienie raportu](../reports/sdk-dict-class-2026-10-13/post-review/README.md).
Odpowiedzi .NET po kluczach oraz przez typowany obiekt/klasę opisuje
[raport .NET](../reports/sdk-dotnet-keyed-2026-10-13/README.md).
Zakończenie review Opusa i zabezpieczenia fabryk opisuje
[uzupełnienie .NET](../reports/sdk-dotnet-keyed-2026-10-13/post-review/README.md).
Uproszczone fabryki .NET z nazwami pól jako ID, review i pomiar aktualnej paczki opisuje
[raport automatycznych ID](../reports/sdk-dotnet-inferred-2026-10-13/README.md).
Przygotowywane wcześniej szablony, wybór pól i walidację konstruktorów opisuje
[raport przygotowanych pytań](../reports/sdk-dotnet-prepared-2026-10-14/README.md).

## Przygotowanie kont i pierwsze wydanie

[sdk-release.yml](../.github/workflows/sdk-release.yml) wybiera jedno SDK z tagu.
Buduje tylko jego paczkę w jobie bez sekretów i uprawnień OIDC. Publikujący job
zależy wyłącznie od metadata i właściwego joba budowania; pominięte inne SDK
nie blokują publikacji. Python/npm audytują wyłącznie własny przypięty graf.
Zwykłe CI pull requestów nadal sprawdza wszystkie SDK i ich niezależne wersje.

Publisher pobiera swój artefakt po niezmiennym ID zwróconym przez job budowania
(przez `needs`), a następnie weryfikuje SHA-256. Podmiana artefaktu o tej samej nazwie
nie zmienia zapisanego ID; usunięcie oryginału blokuje publikację. npm i NuGet
publikują gotowe archiwa, PyPI korzysta z obrazu przypiętego digestem.
Cargo w jobie OIDC przepakowuje bez kompilacji (`--no-verify`) i porównuje
archiwum z już skompilowanym artefaktem; nie uruchamia kodu zależności.

Tagi `sdk-python-vX.Y.Z`, `sdk-typescript-vX.Y.Z`, `sdk-csharp-vX.Y.Z` i
`sdk-rust-vX.Y.Z` publikują odpowiednią paczkę. Tagi `vX.Y.Z` pozostają wydaniami
silnika. Stare wspólne tagi `sdk-vX.Y.Z` nie uruchamiają tego workflow.
Obecna wersja procesu obsługuje stabilne `X.Y.Z`; tagi prerelease są odrzucane.

Ręczny `workflow_dispatch` domyślnie tylko buduje. Wybierz jedno wejście `sdk`:
`python`, `typescript`, `csharp` albo `rust`. Publikacja ręczna wymaga `publish=true`
i uruchomienia na pasującym tagu. SDK wybrane ręcznie musi odpowiadać SDK z tagu,
a wersja tagu musi dokładnie zgadzać się z manifestem. Publikacja z gałęzi oraz
rozbieżności są odrzucane przed budowaniem i uzyskaniem uprawnień publikacji.

W GitHub utwórz środowiska `sdk-npm`, `sdk-pypi`, `sdk-nuget`, `sdk-crates`.
Skonfiguruj trusted publishers na właściciela `itsoltech`, repozytorium
`basal-rs`, workflow **`sdk-release.yml`** i odpowiednie środowisko.
Konta, rezerwację nazw i dostęp do organizacji przygotowuje się poza kodem.

| Środowisko | Dozwolone tagi |
|---|---|
| `sdk-npm` | `sdk-typescript-v*` |
| `sdk-pypi` | `sdk-python-v*` |
| `sdk-nuget` | `sdk-csharp-v*` |
| `sdk-crates` | `sdk-rust-v*` |

Chroń tworzenie, zmianę i usuwanie tych tagów rulesetem. Chroń workflow i skrypty
wydawnicze przez review zmian. Taguj zatwierdzony commit z głównej gałęzi.
Skonfiguruj 2FA i minimalne uprawnienia w rejestrach. Ustawienia ochrony repo,
środowisk i kont nie są zmieniane przez workflow.

1. **npm:** zapewnij dostęp do scope `@itsoltech`. Pierwszą paczkę opublikuj
   tokenem z prawem tworzenia publicznej paczki, ustawionym jako `NPM_TOKEN`
   w środowisku `sdk-npm`, albo lokalnie przez `npm publish --access public`.
   Następnie skonfiguruj [trusted publisher](https://docs.npmjs.com/trusted-publishers/)
   dla paczki z uprawnieniem bezpośredniej publikacji i usuń bootstrap token.
   Workflow używa Node 24 / npm obsługującego OIDC.
2. **PyPI:** dla nowej paczki `basal-client` skonfiguruj
   [pending publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/).
   Wskaż środowisko `sdk-pypi`. Pierwsze i kolejne wydania użyją OIDC bez tokenu PyPI.
3. **NuGet:** skonfiguruj [trusted publishing](https://learn.microsoft.com/en-us/nuget/nuget-org/trusted-publishing)
   z prawem publikowania `ITSOL.Basal.Client`, również tworzenia nowej paczki.
   Ustaw w środowisku `sdk-nuget` sekret `NUGET_USER` z nazwą profilu NuGet,
   nie adresem e-mail. `NuGet/login` pobiera krótkotrwały klucz przez OIDC.
4. **crates.io:** zapewnij właściciela nowej paczki `basal-client`. Pierwszą
   publikację można wykonać tokenem jako `CARGO_REGISTRY_TOKEN` w `sdk-crates`
   albo lokalnie przez `cargo publish -p basal-client`. Następnie skonfiguruj
   [trusted publishing](https://crates.io/docs/trusted-publishing) dla paczki,
   usuń bootstrap token i korzystaj z
   [crates-io-auth-action](https://github.com/rust-lang/crates-io-auth-action).

## Wydanie jednej paczki

W PR wydania zmień wyłącznie wersję odpowiedniego manifestu i jego changelog.
Dla npm zaktualizuj też oba pola wersji w `sdk/typescript/package-lock.json`
(np. `npm version 0.1.1 --no-git-tag-version --ignore-scripts` w katalogu npm).
Dla Rust odśwież wpis paczki w głównym `Cargo.lock` po zmianie manifestu.
Pozostałe wersje paczek, wersja silnika i wersja opisu kontraktu pozostają niezależne.
Jeśli zmienia się wspólny kontrakt, sprawdź wszystkie SDK; publikuj tylko te,
które wymagają zmian.

Po merge uruchom `SDK release` przez `workflow_dispatch` dla tego SDK z
`publish=false`, na głównej gałęzi. Poczekaj na udane budowanie i weryfikację
artefaktu. Taguj ten sam sprawdzony commit. Ten przebieg obejmuje również
kontrole pakowania i grafu spakowanego Rust SDK wykonywane w workflow wydawniczym.

Przykład wydania poprawki TypeScriptu po merge PR z wersją 0.1.1:

```sh
python tools/sdk/check-versions.py --sdk typescript --tag sdk-typescript-v0.1.1
git tag sdk-typescript-v0.1.1
git push origin sdk-typescript-v0.1.1
```

Każdy tag SDK wysyłaj w osobnym `git push` i potwierdź rozpoczęcie jego workflow.
Nie używaj zbiorczego `git push --tags` przy wydawaniu czterech SDK:
GitHub nie tworzy zdarzeń tagów, gdy jednocześnie wysyłane są więcej niż trzy.
[Ograniczenie zdarzenia push](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#push).
Jeśli przebieg nie wystartował, można uruchomić go ręcznie na właściwym tagu,
wybierając pasujące `sdk` i `publish=true`.

`python tools/sdk/check-versions.py` sprawdza wszystkie manifesty niezależnie,
bez wymogu równych numerów, oraz poprawny format wersji opisu kontraktu.
`--sdk` sprawdza tylko wybraną paczkę i jej lock. `--tag` może sam wybrać SDK;
`--version-only` zwraca jego wersję dla skryptów budowania. Pakowanie artefaktów
również odczytuje wersję z właściwego manifestu.

W fazie 0.x używaj patch dla zgodnych poprawek, minor dla nowych funkcji i zmian
niezgodnych. Od 1.0 stosuj SemVer: patch dla poprawek, minor dla zgodnych nowych
funkcji, major dla zmian niezgodnych. Opublikowana wersja pozostaje niezmienna.

Gdy publikacja się nie powiedzie, ponów tylko jej job w istniejącym runie;
pobierze ten sam artefakt po ID. Nie ponawiaj udanej publikacji tej samej wersji.
Nowy `workflow_dispatch` z tym samym tagiem, odpowiednim `sdk` i `publish=true`
buduje nowy artefakt: nie jest wznowieniem z oryginalnego runu. Wydanie danej
paczki jest zakończone dopiero po potwierdzeniu dostępności wersji w jej rejestrze.

Jeśli PyPI przyjęło tylko część plików wheel/sdist, ponowienie może zostać
odrzucone z powodu już istniejącego pliku. Nie włączaj pomijania istniejących
plików bez sprawdzenia zgodności ich hashów z pierwotnym artefaktem. Najpierw
ustal stan publikacji; do rejestru należy przesłać tylko brakujące pliki
z tego samego zweryfikowanego artefaktu. Ten przypadek wymaga obsługi operatora.

## Weryfikacja Basal 2.0 i Omni

[Raport SDK z 2026-10-17](../reports/sdk-basal2-omni-2026-10-17/README.md)
obejmuje rzeczywiste wywołania czterech SDK na GPU, zgodność pól odpowiedzi
z bezpośrednim API oraz archiwum danych i instrukcje odtworzenia.
