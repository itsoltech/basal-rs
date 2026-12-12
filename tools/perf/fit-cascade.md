# Dobór progów Mini 2.0 → Cortex Edge → Cortex Max → człowiek

[`fit-cascade.py`](fit-cascade.py) odtwarza decyzje na zapisanych odczytach
trzech modeli. Wymaga Pythona 3.8+ i tylko biblioteki standardowej.
Wynik jest **eksploracyjny**. Nawet dotrzymanie celu na `holdout` nie
certyfikuje ryzyka ani nie uprawnia do automatyzacji.

## Wejście i uruchomienie

Przed pomiarem ustal grupy, podział, cel błędu i karę za ręczną ocenę.
Zachowaj wersje modeli, ustawienia odczytu, źródło etykiet i metodę
pomiaru czasu razem z [artefaktami](../../docs/MEASUREMENT_ARTIFACTS.md).
W katalogu przekazanym przez `--measurement-artifacts` umieść
`scores.jsonl` w UTF-8. Każdy wiersz to jeden obiekt dla jednego pytania
`choice` z kompletem udanych odczytów bez odmów. Każdy model musi dostać
to samo pytanie i te same opcje. Do kalibracji samych modeli użyj osobnych
grup spoza tego pliku.

Pobieraj odpowiedzi przez `POST /v1/basal`. Zachowaj oryginalny `choice`
i kolejność opcji. W razie remisu wygrywa pierwsza opcja z maksimum.
Przed zapisaniem wiersza sprawdź, czy `confidence` jest równe
`max(probabilities)` bez zaokrąglania. Tryb TypeSafe w `/v1/systemone`
może zwracać inną miarę pewności. Sam plik wynikowy bez rozkładów
nie wystarczy do wykrycia tej różnicy.

| Pole | Znaczenie |
|---|---|
| `id` | Unikalny identyfikator pytania w całym pliku. |
| `group` | Wspólny identyfikator powiązanych pytań, powtórzeń i bliskich duplikatów. |
| `split` | `fit` albo `holdout`. Każda grupa należy w całości do jednej części. Obie muszą zawierać dane. |
| `gold` | Prawidłowy klucz opcji z niezależnej etykiety. |
| `mini`, `edge`, `max` | Obiekty z polami `choice`, `confidence` i `ms`. |
| `choice` | Klucz opcji wybranej przez dany model. |
| `confidence` | Największe prawdopodobieństwo opcji, bez zaokrąglania, w przedziale (0, 1]. |
| `ms` | Zmierzony dodatni czas odczytu danego pytania przez model w ms. |

Identyfikatory i klucze są napisami zawierającymi co najmniej jeden znak
inny niż biały. Narzędzie porównuje je dosłownie. Wartości liczbowe muszą
być skończonymi liczbami JSON. Skrypt odrzuca m.in. niepełne, powtórzone
lub dodatkowe pola, puste wiersze, powtórzone ID i wyciek grup.

W przykładzie zastąp `dir` katalogiem ze swoimi odczytami.

```sh
dir=.cache/measurement-artifacts/cascade-2026-12-12/reports/cascade-2026-12-12
python3 tools/perf/fit-cascade.py --measurement-artifacts "$dir" \
  --out "$dir/thresholds.json" --max-error 0.1 --review-ms 0
```

Wskaż istniejący katalog i nowy plik wynikowy. Powyższe parametry są
domyślne. `--max-error` należy do (0, 1). `--review-ms` to nieujemna kara
za każde przekazanie człowiekowi, w milisekundach. Przy zerze liczy się
wyłącznie praca modeli. Udział ręcznych ocen nadal trafia do raportu.

## Jak skrypt wybiera progi

1. Tylko na `fit` sortuje różne wartości `confidence` każdego modelu.
   Gdy jest ich więcej niż dziewięć, z `n` wartości zachowuje pozycje
   `floor(i × (n − 1) / 8)` dla `i = 0,…,8`, licząc od zera. Dodaje 1,
   jeśli jej brakuje. Sprawdza wszystkie kombinacje, najwyżej 1000.
2. Na każdym osiągniętym poziomie dolicza jego `ms`. Pierwszy model z
   `confidence >= próg` kończy sprawę. Pozostałe pytania przechodzą dalej,
   po Max do człowieka. Próg 1 nadal przyjmuje pewność 1. W
   [polityce review](../../docs/ROUTING.md#odpowiedź-i-progi) progi Mini
   i Edge odpowiadają `escalate_below`, a próg Max odpowiada `review_below`.
3. Odrzuca konfiguracje bez automatycznych decyzji lub z udziałem pomyłek
   wśród nich większym od `--max-error`. Minimalizuje sumę czasów osiągniętych
   modeli i kar za ręczne oceny. Remisy rozstrzyga mniejsza liczba wywołań,
   potem leksykograficznie mniejsze progi w kolejności poziomów.
4. Osobno dobiera próg każdego pojedynczego modelu z ręczną oceną na tych
   samych zasadach. Na `holdout` ocenia już ustalone progi bez poprawek.

## Odczyt wyniku

- `scores_sha256` i `script_sha256` identyfikują wejście i skrypt.
  `parameters` zapisuje kolejność, cel, karę i siatkę.
  `search.cascade.thresholds` podaje progi, a `eligible`,
  `above_target` i `no_automation` liczby konfiguracji w każdej kategorii.
  Przy braku dopuszczalnej konfiguracji progi i oba wyniki wariantu są `null`.
- `fit` i `holdout` zawierają liczby pytań i grup oraz wyniki `cascade`,
  `mini_review`, `edge_review`, `max_review` i trzech wariantów bez przeglądu
  (`always_mini`, `always_edge`, `always_max`).
- `coverage` to udział automatycznych decyzji wśród wszystkich pytań.
  `error_rate` i `accuracy` liczą pomyłki i trafienia tylko wśród decyzji
  automatycznych. Przy braku takich decyzji obie miary i `target_met`
  są `null`. Wskaźniki są ilorazami sum po grupach. `groups_with_errors`
  liczy grupy z co najmniej jedną pomyłką. Nie zakładamy niezależności
  pytań w grupie i nie wyliczamy przedziałów ufności.
- `human_share` oraz `levels.*.accepted_share` i `levels.*.forwarded_share`
  mają w mianowniku wszystkie pytania danej części. `reached` liczy pytania,
  które dotarły do poziomu, `accepted` decyzje zakończone na nim.
- `model_ms` sumuje czasy odczytów, `cost_ms` uwzględnia też kary,
  `mean_cost_ms` dzieli koszt przez liczbę pytań. W kaskadzie pola
  `model_ms_ratio_to_always_max` i `cost_ms_ratio_to_always_max` dzielą
  odpowiednie sumy przez czas użycia wyłącznie Max na tej samej części.

Suma odczytów przybliża koszt osobnych pytań. Symulacja pomija wspólne
prefiksy, grupowanie w partie, kolejki, błędy i odmowy. Pełne opóźnienie
oraz jakość całej polityki wymagają osobnego pomiaru na docelowej ścieżce.
Po zmianach pod wpływem `holdout` do oceny potrzebne są świeże grupy.
