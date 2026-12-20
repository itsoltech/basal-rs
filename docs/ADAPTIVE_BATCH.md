# Adaptacyjne wykonywanie Batch API w tle

Jeśli jeden serwer obsługuje bieżące zapytania i przetwarza archiwum, ustaw
`batches.online_p99_ms` na docelowy czas odpowiedzi online w milisekundach.
Po przekroczeniu celu serwer wstrzymuje wysyłanie kolejnych mikroserii
Batch API na GPU. Wznawia je po spadku opóźnień lub wygaśnięciu próbek.
Cel pomaga decydować, kiedy uruchamiać pracę w tle. Nie gwarantuje czasu
odpowiedzi i nie przerywa żądań online.

## Konfiguracja

W istniejącej sekcji `batches` wystarczy dopisać `online_p99_ms: 100`.
Przy włączonym Batch API serwer przyjmuje liczby całkowite od 1 do 600 000.
Walidacja odbywa się przed pobraniem wag. Pominięcie pola lub `null` zachowuje
dotychczasowe planowanie i format `/health/batches`. Samo podanie celu nie
włącza Batch API. Zmiana wymaga restartu.

Poniższy plik `adaptive.yml` pozwala obserwować reakcję na ruch online
jeszcze przed kwalifikacją modelu do pracy w tle.

```yaml
addr: 127.0.0.1:8000
models:
  - repo: Remek/basal-2.0-mini
    revision: cb81b32ce89b0b87e62fcdad28f0435e25c953f3
batches:
  enabled: true
  profile: local
  online_p99_ms: 100
```

W nowym katalogu poza repozytorium uruchom serwer na obsługiwanym GPU.
Przykład korzysta z osobnej lokalnej bazy SQLite i katalogu artefaktów.

```sh
BASAL_HOME="$PWD/adaptive-data" basal serve --config adaptive.yml
```

**Wykonywanie zleceń na GPU wymaga osobnej [kwalifikacji modelu](BATCHES.md#wykonanie-i-kwalifikacja-gpu).**
Użyj zmierzonego `models[].batch_profile` dla danego modelu, sprzętu,
precyzji i sposobu grupowania. Cel p99 nie zastępuje tych pomiarów.
Nie zmienia odcisku profilu, limitów pamięci, grupowania ani wersji planera.
W powyższym przykładzie `execution.configured_lanes` wynosi 0.

## Obserwacja online

W drugim terminalu z `curl` i `jq` sprawdź stan. Poczekaj, aż
`status` przyjmie wartość `ok`. Przy pierwszym starcie wyliczenie odcisku
modelu może potrwać dłużej niż uruchomienie HTTP.

```sh
base=http://127.0.0.1:8000
curl -sS "$base/health/batches" | jq '{status, lanes: .execution.configured_lanes, adaptive}'
```

Wyślij żądanie i odczytaj wartości przed wygaśnięciem próbki oraz po nim.

```sh
body='{"state":"Klient prosi o zwrot pieniędzy.","questions":{"dzial":{"type":"choice","instructions":"Dokąd skierować zgłoszenie?","criteria":{"zwrot":"Zwroty","pomoc":"Wsparcie techniczne"}}}}'
curl -fsS "$base/v1/basal" -H 'Content-Type: application/json' -d "$body" | jq .answers
curl -fsS "$base/health/batches" | jq .adaptive
sleep 6
curl -fsS "$base/health/batches" | jq .adaptive
```

Po pojedynczej udanej odpowiedzi `p99_ms` jest jej czasem. Jeśli przekroczyła
100 ms, pojawią się `state: "paused"` i `reason: "p99"`. Żeby łatwiej zobaczyć
pauzę na szybkim sprzęcie, w osobnej próbie ustaw cel na 1 ms i zrestartuj
serwer. Po 6 sekundach bez ruchu okno jest puste, `p99_ms` wynosi `null`,
stan wraca do `open`, a liczniki w `totals` pozostają.

### Co wchodzi do pomiaru

- Dla `POST /v1/basal`, `/v1/systemone`, `/v1/decisions`, `/v1beta/decisions` i lokalnego
  `/v1/chat/completions` z `--chat-classify on` czas biegnie od końca odbioru
  treści HTTP do zbudowania odpowiedzi. Obejmuje dekodowanie, planowanie,
  kolejkę i inferencję. Pomija transfer w obu kierunkach i uwierzytelnianie.
  Regulator obserwuje oryginalny strumień bez dodatkowego buforowania, także
  gdy najpierw czyta go UI lub pamięć odpowiedzi. Kaskada lub ranking w jednym
  żądaniu HTTP daje jedną obserwację.
- W [MCP](MCP.md) serwer mierzy każde wywołanie lokalnego mechanizmu decyzji,
  od przekazania mu danych do otrzymania wyniku. Dotyczy to także wywołań
  z nawigacji. Odrzucenie transportu przed rozpoznaniem narzędzia nie trafia
  do tych statystyk.
- p99 obejmuje udane odpowiedzi z pominięciem trafień w pamięci odpowiedzi
  HTTP. Status sukcesu może obejmować błędy poszczególnych pytań w trybie
  `errors: per_question`. Odmowy przyjęcia i błędy są zliczane również przed
  odczytem treści, o ile żądanie przeszło uwierzytelnianie. Nie zaniżają p99.
- Serwer pomija ruch zewnętrznego czatu (`sidecar`), odczyty stanu, listy
  modeli, administrację, Files API i samą pracę batchy. Obserwacja działa
  bez UI, Prometheusa i dziennika dostępu.

W przykładzie lokalnym można wysłać treść z dwusekundową przerwą. Gdy okno
jest puste przed próbą, `p99_ms` pokaże czas obsługi jednego żądania od
zakończenia odbioru. Przerwa w wysyłaniu nie wchodzi do tej wartości.

```sh
{ printf ' '; sleep 2; printf '%s' "$body"; } |
  curl -fsS --http1.1 -X POST -H 'Content-Type: application/json' -H 'Expect:' \
    --upload-file - "$base/v1/basal" | jq .answers
curl -fsS "$base/health/batches" | jq '.adaptive | {samples, p99_ms, state}'
```

## Kiedy serwer wstrzymuje i wznawia pracę

Jeden proces ma wspólne okno dla wszystkich modeli, urządzeń i replik.
Mieści do 256 najnowszych udanych odpowiedzi z ostatnich 5 sekund.
Przy `n` próbkach p99 to wartość na pozycji `ceil(0,99 × n)` po uporządkowaniu
rosnąco od pozycji 1. Przy mniej niż 100 próbkach decyduje najdłuższa.

1. Po dodaniu lub wygaśnięciu próbek regulator sprawdza, czy p99 przekracza
   cel. Jeśli tak, wstrzymuje nowe mikroserie. Przy 100 próbkach p99 jest
   drugim najdłuższym czasem. Jeśli tylko najdłuższy przekracza cel,
   wygaśnięcie jednej krótszej próbki podnosi p99 do tej wartości i uruchamia
   pauzę.
   Przeciążenie (HTTP 429, 529 lub 503 z `Retry-After`) i pozostałe błędy
   serwera 5xx działają natychmiast, również przy pustym oknie. Analogicznie
   działają odmowa przyjęcia i wewnętrzny błąd decyzji MCP.
2. Przerwa trwa co najmniej 2 sekundy. Kolejne przeciążenie, błąd serwera
   lub nowa odpowiedź powyżej celu przy przekroczonym p99 ponawia ten okres.
   Szybkie odpowiedzi i kolejne odczyty tego samego okna nie wydłużają go.
3. Po tym czasie praca może wrócić, gdy p99 spadnie do 90% celu lub niżej
   (90 ms przy celu 100 ms), albo okno się opróżni. Ten zapas ogranicza
   częste przełączanie. Przy stałym ruchu blisko celu pauza może trwać dłużej.
   Podczas pauzy wykonawca sprawdza warunki co 250 ms, także bez nowych
   żądań. Nie wymaga to odpytywania `/health/batches` przez operatora.
   Jeżeli dopiero ubytek próbek uruchomił pauzę, minimalna przerwa może
   potrwać jeszcze do 2 sekund po opróżnieniu okna.

Regulator sprawdza zgodę przed pobraniem nowej porcji rekordów i przed
wysłaniem kolejnej mikroserii na GPU. Już przekazaną pracą sterują istniejące
bramki urządzeń z pierwszeństwem ruchu online i limitem
`batches.execution.pause_limit_ms`. Serwer zapisuje otrzymane wyniki.
Jeżeli pauza nastąpiła w trakcie obsługi porcji, serwer zwalnia dzierżawę
i zwraca pozostałe rekordy do kolejki z rozliczeniem kosztu. Obowiązuje
dotychczasowe [odroczenie ponowienia](BATCHES.md#wykonanie-i-kwalifikacja-gpu)
o 1–30 sekund, bez naliczania błędu wykonania. Otwarcie regulatora nie
przyspiesza tego terminu.

Upload, walidacja, anulowanie, rozliczenia i finalizacja działają dalej.
`batches.accepting` oraz `batches.processing` zachowują swoje znaczenie.
Inne procesy używające tej samej bazy podejmują własne decyzje o obciążeniu.
Nie zmienia się 24-godzinny termin batcha. Przy ciągłym obciążeniu online
zlecenie może wygasnąć z częściowymi wynikami.

## Jak czytać `GET /health/batches`

Pole `adaptive` występuje tylko po ustawieniu celu. Domyślnie zawiera dane
zbiorcze procesu. Przy włączonym uwierzytelnianiu i ochronie metryk publicznie
widać w nim wyłącznie `state`. Sama pauza nie zmienia statusu HTTP ani gotowości
serwera.

| Pole w `adaptive` | Znaczenie |
|---|---|
| `state`, `reason` | Przy `open` regulator dopuszcza pracę i zwraca `reason: null`. Przy `paused` podaje ostatnią przyczynę pauzy (`p99`, `overload` albo `server_error`). Stan `open` sam nie potwierdza pracy GPU. |
| `online_p99_ms`, `resume_p99_ms` | Cel administratora i próg wznowienia. |
| `window_ms`, `capacity`, `samples`, `p99_ms` | Długość okna, limit i bieżąca liczba próbek oraz ich p99. |
| `cooldown_ms`, `cooldown_remaining_ms` | Minimalna przerwa i pozostała jej część. Wartość 0 pozwala wznowić pracę po spełnieniu warunku p99. |
| `totals.successes`, `totals.over_target` | Wszystkie próbki przyjęte do pomiaru i liczba pojedynczych przekroczeń celu. |
| `totals.overloads`, `totals.server_errors` | Przeciążenia i pozostałe błędy serwera, liczone oddzielnie. |
| `totals.client_errors`, `totals.cancelled`, `totals.cache_hits` | Błędy żądań klienta poza przeciążeniem, przerwane żądania i trafienia w pamięci odpowiedzi. Nie uruchamiają pauzy. |
| `totals.pauses`, `totals.resumes` | Liczby przejść do pauzy i powrotów do `open`. |
| `totals.background_outputs` | Pomyślne rekordy wynikowe Batch API z potwierdzeniem zapisu przez bazę. Pomija końcowe błędy, odroczenia i odrzucone zapisy. |

Liczniki w `totals` zerują się przy restarcie. Liczba wyników dotyczy procesu,
również gdy inne serwery pracują na tej samej kolejce. W `execution` można
dodatkowo odczytać `device_ns` (czas posiadania bramek), `interruptions`
oraz `abandoned_requeued` (zwrócone rekordy ze wszystkich przyczyn).

### Ochrona metryk

Żeby ograniczyć dostęp do szczegółów, dodaj do konfiguracji serwera
[uwierzytelnianie](AUTH.md) i włącz ochronę metryk.

```yaml
auth:
  enabled: true
  protect_metrics: true
```

W tej konfiguracji `GET /health/batches` pozostaje publiczny i zwraca
`adaptive` w postaci `{"state":"open"}` lub `{"state":"paused"}`, także dla
administratora. `GET /metrics/batches` zwraca wszystkie pola z tabeli
bezpośrednio w głównym obiekcie JSON. Ta trasa istnieje tylko przy aktywnej
ochronie metryk i ustawionym celu. Nie wymaga opcji `--metrics`.
Wymaga klucza z zakresem `metrics` albo sesji administratora
[UI](UI.md) z nagłówkiem `X-Basal-UI: 1`. Brak poświadczeń daje HTTP 401,
a klucz bez wymaganego zakresu daje HTTP 403.

Wczytaj klucz z menedżera sekretów do zmiennej `BASAL_API_KEY`. Poniższe
polecenia odczytują stan publiczny i szczegóły na tym samym serwerze.

```sh
curl -sS "$base/health/batches" | jq .adaptive
printf 'Authorization: Bearer %s\n' "$BASAL_API_KEY" |
  curl -fsS -H @- "$base/metrics/batches" | jq .
```

## Przykład z zakwalifikowanym profilem

Na lokalnym serwerze bez uwierzytelniania z zakwalifikowanym domyślnym
modelem tekstowym sprawdź, czy `processing` i `accepting` mają wartość
`true`, a `execution.configured_lanes` jest dodatnie. Wykorzystaj zmienne
`base` i `body` z wcześniejszego przykładu. Poniższe polecenia przesyłają
64 rekordy JSONL i tworzą jedno zlecenie.

```sh
before=$(curl -fsS "$base/health/batches" | jq -er .adaptive.totals.background_outputs)
file_id=$(
  jq -cn --argjson body "$body" 'range(64) | {
    custom_id: ("zwrot-" + tostring), method: "POST", url: "/v1/basal", body: $body
  }' |
  curl -fsS "$base/v1/files" -F purpose=batch -F 'file=@-;filename=adaptive.jsonl' |
  jq -er .id
)
batch_id=$(
  jq -cn --arg file "$file_id" '{input_file_id:$file, endpoint:"/v1/basal", completion_window:"24h"}' |
  curl -fsS "$base/v1/batches" -H 'Content-Type: application/json' \
    -H "Idempotency-Key: demo-$file_id" --data-binary @- |
  jq -er .id
)
curl -fsS "$base/v1/batches/$batch_id" | jq '{id, status, request_counts}'
```

W trakcie pracy ponów wywołanie online i sprawdź przyrost licznika. Odczyt
można powtarzać do zakończenia zlecenia.

```sh
curl -fsS "$base/v1/basal" -H 'Content-Type: application/json' -d "$body" | jq .answers
curl -fsS "$base/health/batches" | jq --argjson before "$before" \
  '{adaptive, przyrost: (.adaptive.totals.background_outputs - $before)}'
curl -fsS "$base/v1/batches/$batch_id" | jq '{status, request_counts, output_file_id, error_file_id}'
```

Przyrost obejmuje wszystkie zlecenia procesu w danym przedziale. Do oceny
konkretnego zlecenia służy `request_counts`. Do oceny wpływu regulatora
porównaj na tym samym profilu i wejściach ruch online bez tła, z tłem
bez celu oraz z ustawionym celem. Zmierz czasy po stronie klienta, odmowy
i liczbę poprawnych wyników na godzinę. Sprawdź zgodność bitową z poprzednią
wersją. [Wcześniejszy pomiar Mini](../reports/batches-mini-gpu-2026-10-19/README.md)
zawiera FAIL dla p99 przy granicy tokenów i nie ocenia tego regulatora.
