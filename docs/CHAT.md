# Klasyfikacja i czat na porcie Basal

`basal serve` domyślnie nie wystawia `POST /v1/chat/completions`.
Włącz jeden z dwóch trybów. Oba przyjmują JSON. Gdy serwer wymaga
[klucza API](AUTH.md), użyj klucza z zakresem `inference`.

| Tryb | Zastosowanie | Kto odpowiada |
|---|---|---|
| `--chat-classify on` | Wybór numeru kategorii z listy | Domyślny model Basal |
| `--chat sidecar --chat-url URL --chat-name NAZWA` | Generowanie tekstu, w tym strumieniowe | Osobny serwer zgodny z OpenAI |

## Numer kategorii

```sh
basal serve --chat-classify on
```

Przykład dla lokalnej instancji bez uwierzytelniania

```sh
curl -sS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "basal",
    "messages": [
      {"role": "system", "content": "Wybierz dział.\n1. Płatności\n2. Dostawa\nJeśli żadna opcja nie pasuje, odpowiedz 0."},
      {"role": "user", "content": "Za zamówienie zapłaciłem dwa razy."}
    ],
    "logprobs": true,
    "top_logprobs": 2
  }'
```

Basal przekłada wiadomości na jedno pytanie `choice` o nazwie `pick` w dialekcie
`upstream`. Tekstem do klasyfikacji (`state`) jest cała ostatnia wiadomość `user`.
Wiadomości `system` i `developer` połączone znakiem nowej linii tworzą
`instructions`. Gdy instrukcje są puste, serwer dodaje pytanie po polsku lub
angielsku. Treść wiadomości może być napisem albo listą części `{"type":"text","text":"…"}`.

Serwer odczytuje pierwszą listę z instrukcji. Gdy jej tam brakuje, szuka jednej
listy w ostatniej wiadomości `user`. Kilka list w tej wiadomości powoduje wtedy
błąd 400. Umieść kategorie w `system`, aby lista z treści zgłoszenia nie stała
się listą odpowiedzi.

- Wpisz po jednej opcji na wiersz, kolejno od 1, bez luk w numeracji.
  Dozwolone zapisy to `1. tekst`, `1) tekst`, `(1) tekst`, `1: tekst`,
  `1 - tekst`, `1 – tekst`, `[1] tekst` oraz `1 = tekst`. Puste wiersze są dozwolone.
- Lista wymaga co najmniej dwóch dodatnich numerów. Limit łącznie z `0` wynosi
  10 opcji w formacie promptu 1 i 255 w formacie 2.
- Na początku lub końcu listy można dodać np. `0. Żadna z opcji`.
  Serwer rozpoznaje też polskie i angielskie instrukcje spoza listy, np.
  „odpowiedz 0, jeśli żadna nie pasuje”. Rozpoznawanie uwzględnia negacje.
  Aby jawnie włączyć albo wyłączyć tę opcję, podaj `"basal":{"none":true}`
  albo `"basal":{"none":false}`. To ustawienie ma pierwszeństwo.
- Nazwa `model` z żądania i parametry generowania, m.in. `temperature`,
  `top_p` oraz `max_tokens`, nie wpływają na wybór. Serwer odrzuca m.in.
  `stream: true`, narzędzia, historię z rolą `assistant`, multimedia i formaty
  odpowiedzi inne niż tekst. `n` może mieć wartość 1 albo `null`.
  Błędy wejścia mają status 400 oraz pola `error.message`, `error.type`,
  `error.param` i `error.code`.

W `choices[0].message.content` wraca numer jako napis, np. `"1"`. `basal.options`
zawiera odczytane etykiety, `basal.probabilities` prawdopodobieństwa opcji,
a `basal.confidence` prawdopodobieństwo wybranej odpowiedzi. `usage` podaje
liczbę tokenów wejścia i jeden token odpowiedzi. `logprobs: true` dodaje
logarytmy naturalne prawdopodobieństw (`-9999` dla zera). `top_logprobs`
przyjmuje liczby całkowite od 0 do 20.

## Osobny serwer czatu

```sh
basal serve --chat sidecar --chat-url http://127.0.0.1:8001/v1 --chat-name moj-model
```

Podaj adres zaufanej usługi, która przyjmuje `POST /v1/chat/completions`
i odpowiada kodem 200 na `GET /health`. Opcjonalny prefiks ścieżki pozostaje
w obu adresach. Basal rozpoznaje końcowe `/v1`. Samo `--chat-url` również
włącza tryb `sidecar`. `--chat-name` ma pierwszeństwo przed `--chat-model`.
W natywnym `serve` obie opcje określają nazwę modelu w działającej usłudze.
Jeśli `--chat-model` wskazuje lokalny katalog, Basal wysyła samą nazwę katalogu.
Automatyczny start lokalnego vLLM zapewnia wariant `serve-upstream`.

Basal wysyła do tej usługi treść żądania z nadpisanym `model`, w tym
wiadomości i definicje narzędzi. Z nagłówków klienta przenosi tylko `Accept`.
Klucz Basal oraz ciasteczka pozostają w Basal. Połączenie pomija proxy
środowiskowe i nie podąża za przekierowaniami. Poza lokalnym komputerem
korzystaj z HTTPS. Multimedia w wiadomościach przesyłaj jako adresy `data:`
lub surowe base64 w odpowiednich polach, np. `input_audio.data`.
Zewnętrzne adresy multimediów są odrzucane.

Serwer przekazuje status, treść, nagłówki `Content-Type`, `Content-Encoding`,
`Cache-Control` i `Retry-After` oraz strumień zdarzeń dla `stream: true`.
`--chat-max-requests` ogranicza liczbę jednoczesnych żądań usługi czatu
(domyślnie 64). Strumień zajmuje miejsce aż do zakończenia lub rozłączenia.
Przy pełnym limicie odpowiedź ma kod 503 z `Retry-After: 1`, przy niedostępnej
usłudze 503 z `Retry-After: 5`. Błąd połączenia podczas żądania daje 502.

W `/health` i `/v1/models` pole `chat` podaje `model`, `ready`, `requests`
oraz `max_requests`. Natywny serwer uruchamia się bez oczekiwania na gotowość
usługi czatu. Pierwszy odczyt może zwrócić `ready: false`. Odczyty statusu
zlecają sprawdzenie usługi w tle najwyżej raz na 5 sekund.

## Pliki w żądaniach decyzyjnych

`POST /v1/basal` oraz `POST /v1/systemone` w dialekcie `upstream` przyjmują
`multipart/form-data`. Model i konfiguracja muszą obsługiwać przesyłane media.

```sh
curl -sS http://127.0.0.1:8000/v1/basal \
  -F 'request={"state":"","lang":"pl","questions":{"q":{"type":"noul","instructions":"Czy na zdjęciu jest paragon?"}}};type=application/json' \
  -F 'media=@zdjecie.jpg;type=image/jpeg'
```

Część `request` zawiera jeden obiekt JSON. Może wystąpić w dowolnym miejscu.
Każdy plik ma nazwę `media` i typ `image/...` lub `audio/...`. Pliki trafiają po
elementach `media` z JSON w kolejności przesłania. Obowiązuje limit całego
żądania oraz limit 8 elementów po maksymalnie 20 MiB. Błąd struktury formularza
daje 422.

W samym JSON można też użyć `"images":["data:image/png;base64,…"]` albo
`"images":[{"content_type":"image/jpeg","base64":"…"}]`. Nie łącz `images`
z `media` ani z plikami. Dialekt [TypeSafe](SYSTEM_ONE.md) ma osobne zasady
przesyłania obrazów.
