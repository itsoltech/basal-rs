# Porównanie modeli i wersji silnika

`basal migration` odpowiada na dwa osobne pytania. Czy zmieniła się wybrana odpowiedź?
Czy przy tej samej polityce aplikacja przekazałaby sprawę człowiekowi? Przykładowo
wzrost pewności z 89,76% do 91,07% przy niezmienionym wyborze wystarczy do przekroczenia
progu 90%. Jeżeli kandydat odmówi automatyzacji, sprawa nadal trafi do człowieka.

Porównanie plików działa lokalnie, bez wag i GPU. Tylko `--candidate-url` włącza wysyłanie
żądań. Polecenie nie zmienia konfiguracji serwera ani kierunku ruchu aplikacji.

## Pierwsze porównanie bez serwera

W terminalu z powłoką zgodną z POSIX utwórz prywatny katalog. Każdy wiersz JSONL
zawiera jedno żądanie i obie odpowiedzi. Poniższe dane są przykładowe.

```sh
umask 077
d=$(mktemp -d)
cat > "$d/pary.jsonl" <<'JSONL'
{"id":"z-17","request":{"state":"Proszę o zwrot. To pilne.","questions":{"dzial":{"type":"choice","instructions":"Wybierz dział","criteria":{"zwroty":"Zwroty","pomoc":"Pomoc techniczna"}},"pilne":{"type":"noul","instructions":"Czy to pilna sprawa?","max_error":0.05}}},"baseline":{"model":"a","answers":{"dzial":{"type":"choice","choice":"pomoc","confidence":0.89,"probabilities":{"zwroty":0.11,"pomoc":0.89}},"pilne":{"type":"noul","noul":0.96,"probabilities":{"true":0.96,"false":0.04},"confidence":0.96,"abstain":false}},"usage":{"latency_ms":40}},"candidate":{"model":"b","answers":{"dzial":{"type":"choice","choice":"zwroty","confidence":0.9,"probabilities":{"zwroty":0.9,"pomoc":0.1}},"pilne":{"type":"noul","noul":0.97,"probabilities":{"true":0.97,"false":0.03},"confidence":0.97,"abstain":true}},"usage":{"latency_ms":35}}}
JSONL
printf '%s\n' '{"id":"z-17","gold":{"dzial":"zwroty","pilne":true}}' > "$d/etykiety.jsonl"

basal migration --pairs "$d/pary.jsonl" --labels "$d/etykiety.jsonl" \
  --threshold 0.90 --out "$d/raport.json"
cat "$d/raport.json"
```

Dla dwóch pytań raport powinien wskazać jedną zmianę odpowiedzi i po jednym
przejściu w każdą stronę. W pytaniu `dzial` kandydat spełnia próg dokładnie i wybiera
poprawny dział. W pytaniu `pilne` obie wersje odpowiadają twierdząco. Kandydat
zwraca `abstain: true`, więc nawet przy 97% pewności wynik wymaga obsługi ręcznej.
Każdy serwer ma po jednej obserwacji czasu. Tak mała próba nie wystarcza do
wnioskowania o opóźnieniu w produkcji.

Bez `--out` terminal pokazuje wyłącznie statystyki. Opcja `--out FILE` tworzy
**nowy** raport JSON, na Uniksie z uprawnieniami najwyżej `0600`. Zawiera m.in.
identyfikatory, nazwy pytań, modele i wybrane odpowiedzi do sprawdzenia. Traktuj
go jak dane poufne. Raport nie kopiuje całego żądania, etykiet, nagłówków,
adresu kandydata ani treści błędów serwera. Przy dużych zbiorach uwzględnij
w pamięci indeks odpowiedzi bazowych, próbki czasu oraz wpisy do sprawdzenia.

## Dwa logi decyzji

Dla każdego procesu użyj oddzielnego, nowego pliku. Przykład wymaga środowiska
do inferencji. Uruchom serwery w osobnych terminalach z tego samego katalogu,
bez dodatkowej konfiguracji. Jeżeli zasoby są ograniczone, możesz kolejno
uruchomić każdy serwer i wysłać do niego to samo żądanie.

```sh
basal serve --model mini --addr 127.0.0.1:8000 --log-decisions baza.jsonl
```

```sh
basal serve --model 2.0-mini --addr 127.0.0.1:8001 --log-decisions kandydat.jsonl
```

Po uruchomieniu obu serwerów wyślij to samo wejście bez pola `model`.
Każdy serwer użyje swojego modelu domyślnego.

```sh
dane='{"id":"z-18","state":"Chcę zwrócić buty.","questions":{"zwrot":{"type":"choice","instructions":"Wybierz cel","criteria":{"zwrot":"Zwrot towaru","inne":"Inna sprawa"}}}}'
for port in 8000 8001
do
  curl --fail-with-body "http://127.0.0.1:$port/v1/basal" \
    -H 'Content-Type: application/json' -H 'X-Request-Id: z-18' --data-binary "$dane"
done
basal migration --baseline baza.jsonl --candidate kandydat.jsonl \
  --threshold 0.90 --out porownanie.json
```

Do dwóch istniejących logów zastosuj samo ostatnie polecenie. Czytaj zakończone
pliki lub ich spójne kopie. Standardowy [rejestr decyzji](REVIEW.md) zapisuje
rozstrzygnięte żądania. Nie odtworzy błędów HTTP, które nie dotarły do rejestru,
ani typowych czasów i zużycia zasobów. Niektóre starsze wpisy pomijają też
regułę decyzji, flagi odmowy lub pewność całego zbioru. Do pełnej oceny używaj
zapisanych odpowiedzi [natywnego API](SYSTEM_ONE.md#v1basal) z jednej trasy
i jednego dialektu. TypeSafe inaczej definiuje pewność.

### Jak łączone są wpisy

- Kluczem jest kolejno pierwsze dostępne `id`, `request.id` lub `request_id`.
  Identyfikator to niepusty tekst albo liczba całkowita. Liczba `7` i tekst
  `"7"` identyfikują osobne sprawy. Podane `id` i `request.id` muszą być zgodne.
  Bez własnego `id` przekaż identyczny `X-Request-Id` do obu serwerów.
  Automatycznie wygenerowane identyfikatory dwóch procesów zwykle się różnią.
- Przy dwóch zapisanych żądaniach porównanie obejmuje pola w kolejności JSON,
  w tym stan, treść pytań, kolejność opcji, język i reguły. Pomija zewnętrzne
  pola `model`, `id` i `group`. Można więc porównać dwa aliasy modeli.
- Jeżeli choć jedna strona nie ma `request`, oba wpisy muszą mieć identyczny
  `request_key` w formacie `v2:` i 64 cyfr szesnastkowych. Ten klucz obejmuje
  także pole `model`. Sam `request_sha256` pomija część opcji oraz kolejność
  i nie wystarcza. Nie zakładaj zgodności na podstawie pozycji w pliku.
- Rekord bez odpowiednika, ze zmienionym żądaniem lub bez dowodu jego zgodności
  trafia do `review` i `exclusions`. Wewnętrzne części rankingu oznaczone `rank`
  są wykluczane. Powtórzone identyfikatory w jednym pliku porównania offline,
  błędny JSON i powtórzone klucze obiektu przerywają analizę z numerem wiersza.
  Limit pojedynczego wiersza offline wynosi 32 MiB.

## Zapisane odpowiedzi i etykiety

W trybie dwóch plików zamiast rejestru serwera możesz użyć własnego zapisu
z klienta. Umieść jedno żądanie w `request` i odpowiedź HTTP w `response`.
Oba pliki mają ten sam format. Opcjonalne `status` to liczbowy kod HTTP.
Przykład jednego wiersza w pliku bazowym pokazuje także format danych o zasobach.

```json
{"id":7,"request":{"state":"Zwrot towaru","questions":{"q":{"type":"noul","instructions":"Czy to zwrot?"}}},"status":200,"response":{"model":"a","answers":{"q":{"type":"noul","noul":0.93,"probabilities":{"true":0.93,"false":0.07},"confidence":0.93}},"usage":{"latency_ms":18}},"resources":{"gpu_ms":12,"rss_mb":700,"vram_mb":3100},"gold":{"q":true}}
```

W trybie `--pairs` pola `baseline` i `candidate` zawierają odpowiedzi na wspólne
`request`. Można też zapisać tam obiekt z `status`, `response` i `resources`, np.
`"candidate":{"status":503,"response":{"code":"OVERLOADED","error":"..."}}`.
Nie duplikuj żądania w każdej odpowiedzi. Brak jednej strony lub błędy są widoczne
w raporcie.

Etykiety można dołączyć jako `gold` do rekordu lub dostarczyć w osobnym
`--labels FILE` jak w pierwszym przykładzie. Mapa wiąże nazwę pytania
z oczekiwaną decyzją w formacie z tabeli. Etykiety muszą się zgadzać między
źródłami. Przy tym samym identyfikatorze w pliku etykiet podaj wszystkie pytania
w jednym wierszu. Pomiń pytanie bez etykiety. Wartość `null` może być prawidłowym
kluczem odpowiedzi.

| Pytanie | Porównywana odpowiedź i etykieta |
|---|---|
| `choice` | Klucz `choice` z zachowaniem typu JSON. |
| `noul` | `true` lub `false`. Etykieta dopuszcza też napisy `"true"` i `"false"`. Remis rozstrzyga `true`. |
| `score` | Tekstowy klucz najbardziej prawdopodobnego poziomu. W remisie wygrywa pierwszy. Porównanie nie zaokrągla średniej `score`. |
| `multi` | Zbiór `selected` jako lista kluczy bez powtórzeń. Kolejność nie wpływa na zgodność. |
| `act` | Końcowa `action`, również akcja odroczenia. |
| `tool` | Wybrany `tool` lub, przy `multi: true`, zbiór nazw w `tools`. |
| `rank` | Zwycięzca `top` w pełnej odpowiedzi. |

W pytaniach `noul` i `score` reguła `decision` ma pierwszeństwo. Porównanie
używa jej `key` i prawdopodobieństwa tego wyboru. Utrata wymaganej reguły
w zapisie powoduje oznaczenie pytania jako `unverified_decision`. Tak samo
traktowany jest log bez `request` i `decision` dla `noul` i `score`, ponieważ
reguła mogła zmienić wybór. Wyjątkiem jest kaskada, która nie obsługuje reguł.
Przy pełnych odpowiedziach zachowaj rozkład, oryginalną kolejność opcji,
pewność i pozostałe pola wyniku natywnego. Niespójność wyboru, rozkładu
lub pewności może wyłączyć pytanie z porównania.

W `multi` zachowaj typ klucza z listy `criteria` w odpowiedzi i etykiecie.
Na przykład dla `[2,false,null,"inne"]` wybór `[false,2]` jest zgodny z
`[2,false]`. Wybór `["false","2"]` zawiera obce klucze. Dla liczb zmiennoprzecinkowych
równoważne zapisy, np. `2.0` i `2e0`, wskazują tę samą etykietę. Klucze mapy
`probabilities` są zawsze tekstem. Gdy dostępne jest pytanie, rozkład musi
obejmować dokładnie wszystkie etykiety, również niewybrane. Przy wielokrotnym
wyborze narzędzi obejmuje ich nazwy i podane opcje `extra`. Brakujący lub obcy
klucz oraz niespójna pewność zbioru to błędy oznaczane jako `invalid_answer`.

Do oceny klasyfikacji `act` przygotuj etykiety
oczekiwanych akcji. Sam wynik porównania nie mierzy jakości prognozy stanu świata.

## Odtworzenie na kandydacie przez HTTP

Użyj prywatnego zapisu bazowego zawierającego `request`, np. z klienta albo
z serwera uruchomionego z `--log-decisions wejscie.jsonl --log-requests`.
Druga flaga zapisuje jawny stan i pytania dla całego ruchu. Przed włączeniem
ustal zasady dostępu i retencji. Do odtworzenia wybierz wyłącznie żądania
`/v1/basal` z danymi, które wolno przekazać wskazanemu serwerowi.

Wymagane jest pole `"url":"/v1/basal"` w wierszu obok `request`. Serwer
dodaje je do zapisanej treści bezpośrednich wywołań tej trasy. Wpisy bez
potwierdzonej trasy, w tym starsze logi, są pomijane jako `not_replayable`.
Nie dopisuj trasy zbiorczo. Log może obejmować przetworzone dane czatu,
rankingu lub innych interfejsów. Porównanie dwóch plików bez wysyłania
żądań nadal działa bez tego pola.

```sh
basal migration --baseline wejscie.jsonl --candidate-url http://127.0.0.1:8001 \
  --timeout 30 --threshold 0.90 --out odtworzenie.json
```

- Podaj adres główny HTTP(S) albo pełny adres z końcówką `/v1/basal`.
  Adresy z loginem, hasłem, parametrami, fragmentem lub inną ścieżką są
  odrzucane. Poza adresem pętli zwrotnej wymagany jest HTTPS. Dla HTTP
  klient kieruje `localhost` bezpośrednio na `127.0.0.1`. Dostępny jest też `[::1]`.
  Domyślnie klient nie pobiera żadnego klucza. Dla zabezpieczonego serwera
  dodaj np. `--key-env BASAL_CANDIDATE_KEY` i przygotuj tę zmienną poza poleceniem.
- Klient wysyła do kandydata wyłącznie ciało żądania, z nagłówkiem
  `X-Basal-Replay: 1` i poprawnym `X-Request-Id`, jeśli zapisano `request_id`.
  Nie kopiuje nagłówków uwierzytelniających klienta ani wcześniejszych odpowiedzi.
  `--candidate-model MODEL` zastępuje pole `model` dokładną nazwą z `/v1/models`.
  Domyślnie zachowuje pole z żądania, a przy jego braku używa modelu domyślnego
  kandydata. Odpowiedź z inną nazwą niż jawnie wskazana jest błędem.
- Dla każdego kwalifikującego się wpisu wysyłany jest jeden `POST /v1/basal`,
  kolejno, bez ponowień, przekierowań i systemowego proxy. Trasa służy wyłącznie
  do inferencji. Program nie wywołuje narzędzi, aplikacji biznesowej, adresów
  z rekordu ani operacji zwrotu czy płatności. Sam kandydat może rejestrować
  żądania i zużywa zasoby. Użyj odrębnego, zaufanego serwera do porównania.
- Brak `request`, dane mediów, zasoby `assets`, pytania `rank` i nieznane
  pola główne żądania wykluczają wpis. Powtórzenia `id` przy odtwarzaniu
  zapisanego pliku są pomijane po pierwszym wpisie. Domyślny limit czasu
  na odpowiedź wynosi 60 s, zakres `--timeout` to 1–86 400 s. Odpowiedzi
  przekraczające 16 MiB, błędy transportu i kody HTTP inne niż 200 trafiają
  do raportu. Błąd składni późniejszego wiersza może przerwać odtwarzanie
  po wysłaniu wcześniejszych żądań.

## Równoległe porównanie na próbce ruchu

Użyj tylko treści, które wolno utrwalać i przekazać drugiej instancji.
Przygotuj prywatny katalog i ustal czas przechowywania. W pierwszym
terminalu uruchom serwer bazowy z próbką 5% i **nowym** plikiem.

```sh
umask 077
mkdir -m 700 sesja-migracji
basal serve --model 2.0-mini --addr 127.0.0.1:8000 \
  --log-decisions sesja-migracji/ruch.jsonl --log-request-sample 0.05
```

W drugim terminalu, z tego samego katalogu roboczego, wskaż działający
serwer kandydata. Przykład używa pętli zwrotnej. Przy uwierzytelnianiu
dodaj `--key-env BASAL_CANDIDATE_KEY` z osobnym kluczem kandydata.

```sh
basal migration --baseline sesja-migracji/ruch.jsonl \
  --candidate-url http://127.0.0.1:8001 --follow-seconds 300 \
  --threshold 0.90 --out sesja-migracji/raport.json
```

Raport można otworzyć w **Server → Migration**. Panel odczytuje plik
lokalnie w przeglądarce do rozmiaru 32 MiB. Aplikacja nadal dostaje
wyłącznie odpowiedź serwera bazowego.

- `--log-request-sample P` przyjmuje `0 < P ≤ 1`. Zapisuje treść wybranych
  tekstowych wywołań `/v1/basal` z polem `migration_sample: true`. Losowanie
  używa skrótu HMAC z osobnym kluczem procesu, identyfikatora żądania i skrótu
  treści. Nie łącz tej opcji z `--log-requests` ani z pamięcią odpowiedzi.
  Treść `state`, pytań, identyfikatorów i odpowiedzi może zawierać dane
  osobowe. Nie ma automatycznej anonimizacji. Także poza próbką pozostają
  zwykłe wpisy logu decyzji.
- Osobny proces czyta **nowe**, kompletne wiersze z oznaczeniem próbki
  od końca pliku w chwili otwarcia. Użyj zwykłego pliku, na Uniksie
  z uprawnieniami `0600`. Nie obracaj ani nie skracaj pliku w trakcie sesji.
  Wiersze powyżej 32 MiB są pomijane z ostrzeżeniem. Identyfikator biznesowy
  może się powtarzać, więc do łączenia etykiet używaj unikalnych ID.
  Nagłówek `X-Basal-Replay` wyklucza ponowne losowanie.
- Po upływie `--follow-seconds` (1–86 400 s) proces kończy odczyt i ogranicza
  czas oczekiwania na ostatnią odpowiedź. Wolny kandydat może nie przetworzyć
  całej próbki. Sesja nie obejmuje żądań bez wpisu decyzji, np. odrzuconych
  przed inferencją. Zakończenie sesji **nie wyłącza zapisu** na serwerze.
  Aby go zakończyć, uruchom serwer ponownie bez opcji próbkowania.
- Serwer bazowy czeka na zapis logu. W czasie `usage.latency_ms` próbki
  uwzględnia dekodowanie i pracę do rozpoczęcia serializacji wpisu.
  Kandydat raportuje czas aż do przygotowania odpowiedzi, w tym ewentualny
  zapis własnego logu. Do porównań wydajności użyj równoważnych pomiarów.
  Oddzielne GPU ograniczą rywalizację o zasoby.

## Interpretacja raportu JSON

- `version: 1` opisuje format raportu. `matched_requests` liczy dopasowane pary
  wejść, także te z błędem po którejś stronie. `compared` liczy **pytania**
  z dwiema poprawnie odczytanymi odpowiedziami. Jedno wejście może mieć wiele
  pytań. `changed` liczy zmiany typu lub wyboru. Zmiana samej wartości
  prawdopodobieństwa nie zwiększa tego licznika.
- `threshold_crossings` liczy przejścia przez próg w obu kierunkach, niezależnie
  od odmów. `manual_to_auto` i `auto_to_manual` uwzględniają także odmowy.
  `automation_unchanged` zlicza pytania z tym samym ustalonym trybem obsługi.
  Próg jest włączny (`confidence >= threshold`, domyślnie 0,90). W pełnej
  odpowiedzi dla `choice`, `noul` i `score` pole `confidence` musi zgadzać się
  z maksimum rozkładu. Dla reguły próg odnosi się do wybranego klucza.
  Przy zbiorze próg dotyczy `set_confidence`. Dla `{"A":0.95,"B":0.20}`
  i wyboru `["A"]` pewność wynosi `0,95 × (1 − 0,20) = 0,76`. W skróconym
  logu bez pytania lub bez `set_confidence` można porównać wybory, lecz
  pewność zbioru pozostaje nieznana.
- `automated: false`, `abstain: true`, `deferred: true`, obecność `refused`
  lub wybór akcji odroczenia blokują automatyzację. W mapie `automated`
  wystarczy jedna wartość `false`. Przy kaskadzie wymagane są dwie spójne
  flagi `automated` i `abstain`. Samo `review: true` oznacza losowanie do audytu.
- Dla `act` akcję odroczenia określa `defer_action` lub pierwsza z nazw
  `defer`, `human` obecna w `costs`. Przy `"costs":{"wrong":1}` obie nazwy
  mogą być zwykłymi opcjami. W logu bez pytania i jawnych flag rozstrzyga
  `review_p`. Wartość 1 przy losowaniu poniżej 100% oznacza odmowę. Wartość
  równa `review_sample.p` poniżej 1 (zero przy wyłączonym losowaniu) oznacza
  brak odmowy. Gdy audyt obejmuje wszystkie sprawy lub brakuje `review_p`,
  sama nazwa akcji nie wystarcza do ustalenia trybu obsługi.
- Jeśli dostępne dane nie rozstrzygają o automatyzacji, `automated` ma wartość
  `null`. Raport zlicza wtedy `unknown` i pomija przejście między trybami.
  Pewność poniżej progu sama wystarcza do ustalenia obsługi ręcznej.
- `baseline` i `candidate` podają m.in. `automatic`, `manual`, `unknown`,
  `errors`, `missing`, `skipped`, nazwy modeli i dostępne skróty konfiguracji.
  Błąd całego żądania liczy się raz, błędy poszczególnych pytań osobno.
  Pominięte pytanie ma `null` jako całą odpowiedź. Brak klucza odpowiedzi
  jest brakiem danych. Do `missing` wchodzą też wybory, których nie dało się
  potwierdzić (`unverified_decision`). Żadna z tych sytuacji nie zwiększa `compared`.
- `labeled` i `correct` dotyczą wspólnej próby z etykietami. `regressions`
  oznacza przejścia od trafnej odpowiedzi do błędnej, `improvements` kierunek
  odwrotny. `automatic_incorrect` odnosi się do `automatic_labeled`.
  `unused_labels` liczy wpisy z osobnego pliku etykiet, których nie powiązano
  z identyfikatorem. Bez etykiet zgodność obu modeli nie dowodzi trafności.
- `latency_ms.n`, `p95` i `p99` dotyczą czasu żądania, liczonego raz niezależnie
  od liczby pytań. Po sortowaniu rosnącym wybierana jest pozycja
  `ceil(p × n)`, licząc od 1. Dla par z dwiema odpowiedziami odczytywane są
  dostępne, skończone i nieujemne pomiary każdej strony. `cache: "hit"`
  wyklucza pomiary tej strony. Sprawdź liczebności i warunki obu prób przed
  interpretacją różnic. `usage.latency_ms` pochodzi z serwera. Klient nie
  uzupełnia go czasem transmisji.
- `resources.gpu_ms` to średni czas GPU na zmierzone żądanie, `rss_mb` i
  `vram_mb` to maksymalne obserwacje. Odpowiadają im `gpu_samples`,
  `rss_samples` i `vram_samples`. Podaj pola w `usage` lub `resources`.
  Brak pomiaru daje `null`. Program nie szacuje zużycia GPU z opóźnienia.
- `review` zawiera identyfikator, nazwę pytania, listę `reasons` oraz wyniki
  obu stron. Wpis dla całego żądania ma `question: null`. Warto sprawdzić
  szczególnie `manual_to_auto`, `candidate_incorrect`, `request_issue`,
  `question_issue` i `request_mismatch`. `review_count` obejmuje także braki
  i wykluczenia. Każdy wpis może mieć kilka przyczyn. Błąd HTTP jest
  zliczany także wtedy, gdy brakuje klucza potrzebnego do sprawdzenia treści.
- Polecenie kończy się błędem, gdy nie porównano żadnej decyzji. Jeśli odczyt
  plików się powiódł, raport powstaje również w tym przypadku. Przy częściowych
  brakach sprawdź liczniki, nawet gdy kod wyjścia wynosi zero. Decyzja o wdrożeniu
  należy do operatora. Raport do 32 MiB otworzysz lokalnie w zakładce
  **Server → Migration** [panelu administratora](UI.md).

## Odtworzenie przykładu Expert Compact

W [archiwum pomiaru](../reports/compact-numerics-2026-12-14/README.md)
plik `verified.jsonl` zawiera pary rozkładów `reference.p_cal` i `candidate.p_cal`
z tym samym `index`. Użyj rozpakowanego i sprawdzonego archiwum zgodnie z
[procedurą weryfikacji](MEASUREMENT_ARTIFACTS.md). W katalogu głównym repozytorium
wykonaj poniższe polecenie.

```sh
n=compact-numerics-2026-12-14
root=".cache/measurement-artifacts/$n"
basal migration --pairs "$root/reports/$n/verified.jsonl" --threshold 0.90
```

W tym formacie jeden wiersz odpowiada jednemu odczytowi. `readouts` podaje,
ile spośród `matched_requests` to takie pary. Dwa wektory muszą mieć tę samą
liczbę opcji i kolejność nadaną przez eksport. Raport porównuje indeksy argmax
od zera, w remisie wybierając pierwszy. `probability_samples` zlicza opcje,
a `mean_abs_probability_delta` jest średnią bezwzględną różnicą w skali 0–1.
Każda opcja ma tę samą wagę. W pełnych odpowiedziach do tej miary wchodzą
tylko rozkłady z tym samym zestawem kluczy.

Punktem odniesienia z archiwum jest 85 zgodnych wyborów na 85 odczytów,
246 opcji i średnia różnica 0,2564 punktu procentowego. Dla indeksu `68`
pewność wzrosła z 0,897621 do 0,910721. Przy progu 0,90 daje to jedną zmianę
z obsługi ręcznej na automatyczną. Jest to symulacja na rozkładach. Plik
nie zawiera rzeczywistych flag odmowy, etykiet ani czasów HTTP. Referencją
był upstream BF16. Tego wyniku nie można przenieść na jakość produkcyjną
bez pomiaru na własnych danych.
