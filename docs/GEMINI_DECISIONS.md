# Gemini Decisions API w basal-rs

`basal serve` udostępnia `POST /v1beta/decisions` dla metody
`decisions.create` z [Google GenAI SDK](https://aistudio.google.com/docs/decisions-api).
Żądanie trafia do lokalnego modelu Basal. Serwer korzysta z jego wag,
kalibracji i limitu kontekstu. Nie łączy się z usługą Gemini.

## Uruchomienie

```sh
basal serve --model 2.0-mini
```

W SDK ustaw adres serwera **bez** `/v1beta` i wybierz wersję API `v1beta`.
Jako `model` podaj dokładną nazwę z `GET /v1/models`, np. `basal-2.0-mini`.
Nazwy modeli Google i aliasy kaskad nie wybierają automatycznie modelu lokalnego.

SDK wymaga klucza. Domyślnie serwer go ignoruje, więc przykłady używają
`unused`. Przy włączonym [uwierzytelnianiu](AUTH.md) ustaw w środowisku
klienta `BASAL_API_KEY` na token Basala z zakresem `inference`. Możesz użyć
istniejącego klucza lub utworzyć go w [panelu](UI.md#konta) w widoku
**My keys** albo jako administrator w **Admin → API keys**.
**Nie podawaj klucza Google.** Klient wysyła token w nagłówku
`x-goog-api-key`. W REST możesz zamiast niego użyć `Authorization: Bearer`.
Przy włączonym uwierzytelnianiu serwer odrzuca zduplikowane nagłówki
z kluczem oraz jednoczesne użycie obu metod.

### Python

```sh
python -m pip install google-genai==3.12.0
```

```python
import os
from google import genai

client = genai.Client(
    api_key=os.environ.get("BASAL_API_KEY", "unused"),
    http_options={"base_url": "http://127.0.0.1:8000", "api_version": "v1beta"},
)
result = client.decisions.create(
    model="basal-2.0-mini",
    input="Kubek ma pęknięte ucho. Chcę zwrotu pieniędzy.",
    questions={
        "wada": {
            "type": "noul",
            "instructions": "Czy produkt jest uszkodzony?",
            "criteria": {"true_description": "Wada fizyczna", "false_description": "Zmiana zdania"},
        },
        "dzial": {
            "type": "choice",
            "instructions": "Który dział powinien obsłużyć zgłoszenie?",
            "criteria": {"wysylka": "Termin dostawy", "reklamacje": "Uszkodzenia i zwroty", "inne": ""},
        },
        "pilnosc": {
            "type": "score",
            "instructions": "Jak pilna jest sprawa?",
            "criteria": ["Niska", "Średnia", "Wysoka"],
        },
    },
)
print(result.answers["wada"].noul, result.answers["dzial"].choice)
print(result.answers["pilnosc"].score, result.answers["pilnosc"].legend)
print(result.usage.total_input_tokens)
```

W kodzie asynchronicznym użyj `await client.aio.decisions.create(...)`.

### JavaScript w Node.js

```sh
npm install @google/genai@3.12.0
```

```javascript
import { GoogleGenAI } from "@google/genai";

const ai = new GoogleGenAI({
  apiKey: process.env.BASAL_API_KEY ?? "unused",
  apiVersion: "v1beta",
  httpOptions: { baseUrl: "http://127.0.0.1:8000" },
});
const result = await ai.decisions.create({
  model: "basal-2.0-mini",
  input: "Kubek ma pęknięte ucho.",
  questions: {
    wada: { type: "noul", instructions: "Czy produkt jest uszkodzony?" },
  },
});
console.log(result.answers.wada.noul, result.answers.wada.confidence);
```

### REST

```sh
curl --fail-with-body http://127.0.0.1:8000/v1beta/decisions \
  -H "x-goog-api-key: ${BASAL_API_KEY:-unused}" \
  --json '{
    "model": "basal-2.0-mini",
    "input": "Kubek ma pęknięte ucho.",
    "questions": {
      "wada": {"type": "noul", "instructions": "Czy produkt jest uszkodzony?"}
    }
  }'
```

## Pytania i odpowiedzi

`questions` to mapa od 1 do 1000 pytań. Każdy klucz ma od 1 do 64 znaków
z zestawu `[A-Za-z0-9_-]`. Model nie widzi kluczy pytań. W odpowiedzi
`answers` zawiera te same klucze, a każda odpowiedź zawiera `type` i
`confidence`. Pytania są niezależne.

| `type` | `criteria` | Wynik |
|---|---|---|
| `noul` | Opcjonalny obiekt z tekstami `true_description` i/lub `false_description`. Basal używa ich jako `true` i `false`. | `noul` to prawdopodobieństwo odpowiedzi twierdzącej. |
| `choice` | Mapa kluczy opcji na teksty. Pusty opis oznacza sam klucz. Serwer sortuje opcje według bajtów UTF-8. | `choice` to zwycięski klucz, `probabilities` zawiera rozkład. Przy remisie wygrywa pierwszy klucz po sortowaniu. |
| `score` | Tablica niepustych opisów poziomów od najniższego do najwyższego. | `score` to średnia indeksów ważona prawdopodobieństwami. `legend` i `probabilities` mają klucze `"0"`, `"1"` itd. |

Dla wszystkich trzech typów `confidence` to największe prawdopodobieństwo
w rozkładzie Basala, zgodnie z konwencją Gemini Decision 1. Gemini Decision 2
inaczej oblicza pewność dla `score`. Dobierz progi decyzji na danych swojej
aplikacji dla używanego modelu.

`choice` i `score` wymagają od 2 do 10 opcji w formacie promptu 1 lub od 2
do 255 w formacie 2. Klucz opcji może zawierać 1–128 znaków, bez znaków
sterujących. Spacje ASCII są dozwolone tylko wewnątrz klucza. Sprawdź
`options.max`, `request.media`, `gemini_decisions_question_types` i
`limits.gemini_decisions_max_questions` w `GET /v1/capabilities?model=basal-2.0-mini`.

## Tekst i media

Wymagane `input` i `instructions` przyjmują tekst, pojedynczy blok
`{"type":"text","text":"…"}` lub tablicę bloków. Teksty są łączone bez
separatora. Wstaw potrzebne spacje i znaki nowej linii w treści bloków.
Dane strukturalne przekaż jako tekst JSON.

W `input` na modelu [Omni z obsługą mediów](OMNI.md) możesz umieścić
do ośmiu bloków mediów **przed tekstem**. Model dostaje je w podanej
kolejności. Użyj pól `type`, `mime_type` i `data` z danymi base64.

| Typ | Obsługiwane wartości `mime_type` |
|---|---|
| `image` | `image/png`, `image/jpeg`, `image/webp`, `image/gif` (pierwsza klatka), `image/bmp`, `image/tiff` |
| `audio` | `audio/wav`, `audio/flac`, `audio/ogg` (Vorbis), `audio/mp3`, `audio/mpeg` |

Dla obrazu pominięcie `resolution`, `low` lub `medium` wybiera budżet
`default`, a `high` i `ultra_high` wybierają `high`. Wszystkie obrazy
w żądaniu muszą mieć ten sam budżet. Obowiązuje limit 20 MiB na plik
po dekodowaniu i 32 MiB na całe żądanie JSON. Serwer odrzuca URI,
wideo, PDF, media w instrukcjach i bloki mediów po tekście.

## Wykonanie i błędy

Adapter korzysta z [natywnej ścieżki Basala](SYSTEM_ONE.md#v1basal)
niezależnie od `systemone_dialect`. Działają limity kolejki i rozmiaru
promptów, nagłówki czasu `x-basal-*`, metryki, opcjonalna pamięć odpowiedzi
oraz log decyzji dla przetłumaczonego żądania. Obsługa dotyczy
`decisions.create`. Pozostałe metody Gemini, w tym generowanie tekstu,
Files i Batch, są poza zakresem adaptera.

`usage.total_input_tokens` obejmuje wszystkie prompty i porządki opcji
Basala. `input_tokens_by_modality` podaje liczbę tokenów tekstu i mediów.
Przy jednoczesnym użyciu obrazu i audio serwer pomija ten podział, bo silnik
podaje wspólną liczbę tokenów mediów. `total_output_tokens` wynosi 0.
Jeżeli Basal wykonał dodatkowe rozumowanie, `total_thought_tokens` podaje
liczbę jego tokenów, a `total_tokens` uwzględnia je razem z wejściem.

Błędy zawierają `error.message` i tekstowy `error.code`. Błędny JSON,
nieobsługiwane pola i przekroczenie limitów modelu dają HTTP 400. Brak lub
błędny klucz daje 401, niewłaściwy zakres 403, nieznany model 404, a za duże
żądanie 413. Błędy wewnętrzne dają 500. Przy przeciążeniu serwer zwraca
503 z `Retry-After`.
