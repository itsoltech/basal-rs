# MCP: decyzje jako narzędzia agenta

`basal serve --mcp on` udostępnia `/mcp` na tym samym porcie co HTTP.
Równoważne ustawienie YAML to `mcp: "on"`; domyślne `"off"` nie tworzy
transportu ani jego zadań. Jawne `--mcp on|off` zastępuje YAML.
Oficjalny Rust SDK `rmcp` obsługuje streamable HTTP, stateless,
odpowiedzi JSON i starszy handshake `initialize`/`notifications/initialized`,
bez wymagania nowych pól `_meta`.

```sh
basal serve --model pico --addr 127.0.0.1:8000 --mcp on
claude mcp add --transport http basal http://127.0.0.1:8000/mcp
```

## Decyzje

- `decide(state, question, type="choice", options=null, lang=null)` zadaje
  jedno pytanie o tekst lub obiekt JSON. Typ to `choice`, `noul`, `score` lub
  `multi`. Opcje można podać jako mapę klucz → opis tekstowy/null albo listę
  napisów. Narzędzie zachowuje kolejność opcji i tworzy `questions.answer`
  z polami `type`, `instructions` i opcjonalnym `criteria`. Zwraca `model`
  i pola `answers.answer`, bez `usage`.
- `decide_many(state, questions, lang=null)` przyjmuje mapę nazw na natywne
  obiekty pytań HTTP. Obsługuje `choice`, `noul`, `score`, `multi`, `act`,
  `tool` i `rank`. Zwraca pełną odpowiedź HTTP, w tym `model`, `answers`,
  `usage` i przy `trace: true` także `trace`. Opcja `errors` przyjmuje
  `request` (domyślnie) lub `per_question`. W tym drugim trybie błędy
  poszczególnych pytań można odczytać w odpowiedziach oraz w `usage.errors`.
  Narzędzie przekazuje również natywne `media` (base64) i `detail`.

W `decide_many` pola specyficzne dla typu należą do obiektu danego pytania.
Przykładowo `decision_rule` w `noul` i `score` dodaje do odpowiedzi pole
`decision`. W pytaniu `rank` szablon `instructions` musi zawierać
`{candidate}`. Przykładowe argumenty narzędzia

```json
{
  "state": "Klient pyta o zwrot produktu.",
  "questions": {
    "zwrot": {"type": "noul", "instructions": "Czy chodzi o zwrot?", "decision_rule": "builtin:argmax-v1"},
    "pomoc": {
      "type": "rank",
      "instructions": "Czy {candidate} odpowiada na pytanie klienta?",
      "candidates": {"a": "Warunki zwrotu", "b": "Sposoby płatności"},
      "top": 2
    }
  },
  "trace": true,
  "errors": "per_question"
}
```

Oba narzędzia przyjmują `lang` (`pl`, `en` lub null dla automatycznego
wykrywania), `think` (`off`, `auto`, `force`), `think_text` (boolean)
i `early_exit` (nazwa polityki lub null). Dostępność opcji zależy od modelu
i konfiguracji serwera. Opisy zawierają [SYSTEM_ONE.md](SYSTEM_ONE.md),
[THINKING.md](THINKING.md) i [EARLY_EXIT.md](EARLY_EXIT.md).

Gdy serwer HTTP obsługuje kilka modeli, `list_models()` zwraca ich identyfikatory
w tablicy `models`. Wtedy `decide`, `decide_many` i `navigate` przyjmują także
`model`. Brak identyfikatora wybiera model domyślny serwera. W stdio model
dla wszystkich wywołań można ustalić przez `--model`.

## Wyszukiwanie w dokumentach

Najpierw zbuduj drzewo, potem wskaż jego plik procesowi MCP. Serwer HTTP
i most stdio odczytują niezależnie swoje lokalne drzewa.

```sh
basal navigate build docs/ -o tree.jsonl
basal serve --model pico --mcp on --mcp-tree tree.jsonl \
  --mcp-navigate '{"levels":[{"keep":5}],"final":{"top":5}}'
```

Most stdio może użyć tego samego pliku przy działającym API HTTP.

```sh
basal mcp --url http://127.0.0.1:8000 --tree tree.jsonl \
  --navigate '{"levels":[{"keep":5}],"final":{"top":5}}'
```

Bez drzewa MCP nie udostępnia poniższych dwóch narzędzi. Ustawienia wymagają
drzewa, a w `serve` drzewo wymaga włączonego MCP. Przy starcie Rust wczytuje
JSONL (UTF-8 lub UTF-16 z BOM), sprawdza typy pól, unikalność `id`, istnienie
rodziców, brak cykli i poprawność ustawień. Każdy węzeł wymaga tekstowych
`id` i `text`. Opcjonalne `parent`, `kind`, `title` i `path` są napisami albo
null. Łańcuch nagłówków może zajmować do 64 KiB. Zmiana drzewa wymaga
restartu procesu MCP.

- `navigate` przyjmuje dokładnie jedno z pól `query` (pytanie) lub `turns`
  (niepusta lista wypowiedzi od najstarszej, napisy lub obiekty z `text`
  i opcjonalnym `role`, np. `user` lub `agent`). `k` wynosi od 1 do 100,
  domyślnie 10. Lista `pin` wskazuje węzły do zachowania na ich poziomie,
  `extra` dodaje identyfikatory fragmentów do końcowego rankingu.
  Odpowiedź zawiera `passages` od najlepszego wyniku z polami `id`, `text`,
  `score`, `page`, `group` i opcjonalnymi `choice`, `path`. Pole `requests`
  sumuje żądania rankingu według `usage.requests`, a `latency_ms` podaje czas
  wyszukiwania. Przykład wywołania to `{"query":"Jak ustawić język?","k":3}`.
- `read_page` wymaga `id` dowolnego węzła, np. wartości `page` z wyniku.
  Zwraca jego metadane, tekst, pierwsze 100 dzieci (`children_total` przy
  większej liczbie) i `passages` w kolejności czytania. `max_chars` wynosi
  od 100 do 1 000 000, domyślnie 20 000. Ten sam limit znaków obowiązuje
  osobno dla tekstu węzła i łącznie dla fragmentów. Gdy pierwszy fragment
  przekracza limit, narzędzie zwraca jego początek. Kolejne fragmenty
  zwraca w całości do wyczerpania budżetu. Pole `truncated` sygnalizuje
  skrócenie tekstu lub pominięcie fragmentów. Budżet danych odpowiedzi
  wraz z metadanymi wynosi 32 MiB. Jeśli go przekroczysz, zmniejsz
  `max_chars` albo wskaż węzeł niżej w drzewie.

Ustawienia `--mcp-navigate` i `--navigate` mają postać obiektu JSON.

| Pole | Działanie |
| --- | --- |
| `levels` | Lista budżetów kolejnych głębokości. Ostatni budżet powtarza się. `keep` domyślnie 10, `min_p` odrzuca słabsze wyniki z zachowaniem najlepszego, `sure` zostawia tylko zwycięzcę po przekroczeniu lub osiągnięciu progu. Opcjonalny `chunk` zastępuje globalny na danym poziomie. |
| `chunk`, `split_at` | Domyślnie 50 kandydatów na porcję rankingu. `split_at` (domyślnie 0, wyłączony) dzieli duże poziomy na osobne żądania na granicach porcji. Etap z wyborem końcowym lub `chunk: 0` musi zmieścić się w jednym żądaniu. |
| `final` | Domyślnie `{"top":20,"chunk":0,"multiply":false,"choice_context":"auto"}`. Dostosuj `top` do limitu opcji modelu albo ustaw 0, by wyłączyć wybór. `multiply` uwzględnia wynik najbliższego ocenionego przodka. `per_page`, np. `[[3,0],[10,5]]`, zachowuje wszystkie fragmenty pierwszych trzech stron i po pięć kolejnych siedmiu. |
| `style`, `lang`, `turns` | Styl `question` lub `dialog` domyślnie zależy od wejścia. Język `pl` lub `en` domyślnie zależy od treści. Do modelu trafia ostatnich 6 wypowiedzi, chyba że podasz inną liczbę. |
| `wording`, `order` | Mapa rodzaju węzła na szablon z `{candidate}` (dla `choice` wystarczy tekst). Kolejność to `state_first` lub `candidates_first`. |

**Dostęp do treści.** Każdy klient z dostępem do tych narzędzi może odczytać
całe wskazane drzewo. Udostępniaj tylko przeznaczony dla niego zbiór, w tym
identyfikatory i nagłówki. Pole `path` zawiera ciąg nagłówków z drzewa.
Narzędzia nie otwierają plików na podstawie argumentów, nie uruchamiają
Pythona ani nie pobierają dokumentów. `read_page` działa lokalnie bez modelu.
`navigate` wysyła zapytanie i treść kandydatów do skonfigurowanego modelu.
Dotyczy to także zdalnego API w stdio.

## Wyniki MCP

Narzędzia deklarują `readOnlyHint=true`, `destructiveHint=false`,
`idempotentHint=true` i `openWorldHint=false`. SDK zwraca obiekt
`structuredContent` oraz tekstowy JSON dla starszych klientów. Błędy
argumentów, walidacji, inferencji i przeciążenia dają `isError=true`
i przyczynę API, w tym 503/`Retry-After`. Błędy protokołu pozostają
błędami MCP/JSON-RPC.

## Most stdio

`basal mcp` łączy hosta MCP z już uruchomionym serwerem:

```json
{"mcpServers":{"basal":{"command":"/absolute/path/to/basal","args":["mcp","--url","http://127.0.0.1:8000","--timeout","60"]}}}
```

Domyślny URL to `http://127.0.0.1:8000`, timeout decyzji 60 sekund.
`--timeout` musi być skończony i dodatni. Most dopisuje `/v1/basal`
i `/v1/models` do ścieżki `--url`, zachowując jej segmenty (także
percent-encoded); `http://proxy/basal/` daje `http://proxy/basal/v1/basal`.
Most rozpoznaje też końcowe `/v1/basal` lub `/v1/systemone`. URL z query,
fragmentem lub danymi logowania jest odrzucany przy starcie. Most nie podąża
za przekierowaniami. Wysyła natywne żądania do `/v1/basal`, niezależnie od `systemone_dialect`. Nie wymaga
`--mcp on` na zdalnym serwerze. Nie ładuje wag, nie uruchamia serwera i nie
deleguje wykonania do binarki CUDA ani procesu sidecar.

### Kaskada w stdio

Na serwerze z włączonym routingiem możesz jawnie wybrać alias kaskady.

```sh
basal mcp --url http://127.0.0.1:8000 --model cascade-zgloszenia-v1
```

Dla nazw z prefiksem `cascade-` most odróżnia modele fizyczne od aliasów
na podstawie `/v1/models`. Przy starcie potwierdza alias, tryb, wersję,
politykę i skrót w `/v1/capabilities?model=…`. Brak potwierdzenia lub
połączenie aliasu z `--tree` uniemożliwia uruchomienie mostu. Zwykłe
nazwy podane przez `--model` nie wymagają dodatkowych żądań. Wbudowany
endpoint HTTP `/mcp` i jego `list_models` obsługują wyłącznie modele fizyczne.

Profil `review` v1 przyjmuje do 64 niezależnych pytań `choice`, `noul`
lub `score` bez mediów. Oba narzędzia sprawdzają tożsamość kaskady,
skrót polityki i kompletność wyniku przy każdym wywołaniu. Niespójność daje
`isError=true`, także po odpowiedzi HTTP 200. W stdio nadal obowiązuje limit
2 MiB na odpowiedź API. Jeśli wynik go przekroczy, zmniejsz liczbę pytań
lub wyłącz `trace`.

- `decide_many` zachowuje pełną odpowiedź z aliasem w `model`, obiektem
  `cascade` i nazwami modeli fizycznych w poszczególnych odpowiedziach.
- `decide` zwraca alias w `model`, nazwę modelu fizycznego w `answered_model`,
  obiekt `cascade` i pola odpowiedzi, w tym `level`, `answered_by`, `automated`
  i `abstain`.

Automatyczne działanie wymaga poprawnej odpowiedzi na pytanie oraz
`automated: true` i `abstain: false`. Przy `abstain: true` wynik jest
propozycją do oceny przez człowieka. Aplikacja organizuje tę ocenę.
Pole `review: true` oznacza losową kontrolę decyzji automatycznej.

### Wybór domyślny i zamykanie

Bez `--model` most próbuje odczytać `/v1/models` z limitem 5 sekund.
W razie błędu używa nazwy `basal`.
Pierwsza nazwa modelu służy tylko instrukcjom MCP i nie zmienia żądania ani
wyboru domyślnego modelu. Stdout zawiera wyłącznie protokół; komunikaty CLI
trafiają na stderr. Ctrl-C i SIGTERM zamykają transport i anulują
oczekujące wywołania HTTP. EOF stdin kończy tylko odbiór: SDK przez najwyżej
5 sekund wysyła odpowiedzi trwających wywołań, potem anuluje pozostałe
i zamyka transport. Linux używa nieblokujących potoków stdio SDK;
fallback odczytu terminala ma ograniczony czas zamykania runtime.

## Limity, lifecycle i dostęp

HTTP `/mcp` ma limit body 2 MiB egzekwowany przez SDK przed parsowaniem JSON.
Współdzieli z TypeSafe permit dekodowania (`max_inflight`) i z online
permit dużego body (`max_large_inflight`): dla MCP już ponad 128 KiB albo
przy braku Content-Length. Odmowa admission to HTTP 503 z `Retry-After: 1`.
Permity żyją również w kontekście zadania SDK, a duże dane przekazane do
silnika zachowują permit do końca pracy. Odłączenie klienta anuluje odbiornik
wyniku; rozpoczęty forward kończy się według istniejącego lifecycle silnika.
Jednocześnie trwa najwyżej 16 wywołań nawigacji, pozostałe oczekują.
Każdy etap `navigate` używa tego samego modelu i kontekstu. Anulowanie
przerywa oczekiwanie na wynik i dalsze etapy. Tekst kandydatów z zapytaniem
jest ograniczony do 32 MiB na żądanie, obowiązują też limity serwera.
Decyzje i rankingi używają wspólnej kolejki, `/health`, limitów, metryk modelu
i finalnego rejestru decyzji. `decide` rejestruje jeden pełny wynik przed
wybraniem pojedynczej odpowiedzi. Shutdown anuluje transport SDK, zwalnia
nadawców, a writer decyzji kończy drain/join poza executorem.

Most stdio ogranicza pojedynczą linię protokołu oraz odpowiedź API do 2 MiB,
discovery do 64 KiB i najwyżej cztery oczekujące żądania/odpowiedzi. Ma jeden
parser; także zadania powiadomień są ograniczone. Przeciążone wywołanie
narzędzia dostaje błąd narzędzia, inne żądanie błąd protokołu. Zablokowany
stdout stosuje backpressure, bez nieograniczonej kolejki odpowiedzi.

Bez [kluczy API](AUTH.md) endpoint nie ma uwierzytelniania. Z `auth.enabled: true`
wymaga klucza z zakresem `mcp`, także dla `read_page`. Z kolei `basal mcp`
używa dla żądań API klucza z zakresem `inference` z `BASAL_API_KEY`
(`--key-env` zmienia nazwę zmiennej). Jawne `--api-key` ma pierwszeństwo,
ale może ujawnić klucz na liście procesów. Lokalny dostęp przez stdio
kontroluje host uruchamiający proces.
SDK sprawdza Host oraz obecny Origin
przeciw jawnym allowlistom, bez zaufania do `X-Forwarded-*`. Dopuszczone są
`localhost`, `127.0.0.1`, `[::1]` oraz konkretny adres bind, z faktycznym
portem nasłuchu. Origin wymaga schematu `http` i dozwolonego hosta/portu;
brak Origin jest dopuszczony dla klientów MCP, brak Host (i authority URI)
jest błędem. Obcy/null Origin, obcy Host i zły port są odrzucane. Host musi
zawierać port także przy nasłuchu na porcie 80.

Wildcard bind `0.0.0.0`/`[::]` nie dodaje dowolnych nazw ani adresów do
allowlisty i nie wyłącza ochrony. Dla bezpośredniego dostępu zdalnego binduj
konkretny adres IP. Gateway powinien zapewniać własne uwierzytelnianie,
weryfikować zewnętrzne Host/Origin i przekazywać zatwierdzone żądania
z wewnętrznym Host/Origin odpowiadającym bind serwera. Same nagłówki
forwarded nie zmieniają allowlisty. Dla agentów lokalnych używaj loopback.
