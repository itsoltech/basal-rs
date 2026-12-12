# Migracja z eksperymentalnych zadań do Basala 3.0.5

Natywne API wycofało cztery typy pytań. Domyślnie żądanie z takim pytaniem
zwraca HTTP 422. Usuń również pole `facts` z żądania. Każda jego obecność,
także z wartością `"off"`, `false` lub `null`, powoduje 422 dla całego żądania.
Daty, kwoty i inne wartości oblicz w aplikacji i dołącz do `state`.

| Dawny typ | Jak przenieść wywołanie |
|---|---|
| `classify` | Przenieś etykiety do `criteria`. Użyj `choice` dla jednej kategorii albo `multi` dla wielu. W razie potrzeby dodaj kategorię „inne”. |
| `verify` | Zadaj osobne `noul` dla każdego twierdzenia. Aby rozróżnić sprzeczność i brak informacji, użyj `choice` z trzema odpowiedziami. |
| `compress` | Podziel tekst w aplikacji. Wybierz fragmenty przez `multi` lub uporządkuj je przez `rank`, a następnie złóż wynik w kolejności źródłowej. |
| `extract` | Przygotuj kandydatów na wartości pól, wybierz ich klucze przez `choice` i obsłuż brak wartości. Konwersję oraz walidację schematu wykonaj w aplikacji. |

Po migracji możesz wysłać oba pytania o fakturę w jednym żądaniu do `POST /v1/basal`.

```json
{
  "state": "Faktura nr 42. Do zapłaty 123,45 PLN.",
  "questions": {
    "kategoria": {
      "type": "choice",
      "instructions": "Jaki to dokument?",
      "criteria": {"faktura": "Faktura", "inne": "Inny dokument"}
    },
    "kwota": {
      "type": "noul",
      "instructions": "Czy do zapłaty jest 123,45 PLN?",
      "ask_if": {"kategoria": ["faktura"]},
      "max_error": 0.05
    }
  }
}
```

Odczytaj `answers.kategoria.choice`. Jeśli `answers.kwota` jest `null`, warunek
nie został spełniony. W przeciwnym razie `noul` podaje P(tak), a `abstain: true`
oznacza, że decyzja wymaga sprawdzenia. Dawne progi automatyzacji zadań nie
przenoszą się na nowe pytania. Zweryfikuj jakość na danych swojej aplikacji.

Zobacz [natywne API](SYSTEM_ONE.md#v1basal) i [migrację SDK](SDK.md#api-305).

## Modele

Aliasy `omni-1.1-max` i `omni-ultra` nadal oznaczają modele Omni. Obsługę
mediów opisuje [OMNI.md](OMNI.md). [Pomiary dla wersji 2.1](../reports/upstream-2.1-2026-10-17/README.md)
dotyczą ówczesnego API.
