# Porównanie reguł przekazywania pytań do oceny

[`compare-policies.py`](compare-policies.py) odtwarza offline kaskadę
Mini 2.0 → Cortex Edge → Cortex Max → człowiek. Porównuje trzy miary
pewności oraz te same modele użyte pojedynczo. **Główny cel to najwyżej
5% błędów wśród automatycznych decyzji przy karze 1000 ms za każdą
ręczną ocenę.** Wynik jest eksploracyjny. Nie daje gwarancji ryzyka
produkcyjnego i nie zmienia konfiguracji serwera.

[Raport z pomiaru na 2526 poleceniach](../../reports/cascade-policies-2026-12-12/README.md)
podaje adres publicznego archiwum, sumy kontrolne i sposób odtworzenia analizy.

## Odtworzenie

Potrzebujesz Pythona 3.8+ z biblioteką standardową. Wskaż istniejący
katalog z plikiem `predictions.jsonl` i nową nazwę wyniku. Poniższe
polecenie uruchom w katalogu głównym repozytorium po podstawieniu nazwy
swojego zestawu.

```sh
name=policies-2026-12-12
dir=".cache/measurement-artifacts/$name/reports/$name"
python3 tools/perf/compare-policies.py --measurement-artifacts "$dir" \
  --out "$dir/comparison.json"
```

Skrypt nie pobiera danych i odmawia nadpisania pliku. Zachowaj wersje
modeli, ustawienia odczytu, źródło etykiet, metodę podziału, sposób
pomiaru czasu i wersję Pythona wraz z [artefaktami pomiarowymi](../../docs/MEASUREMENT_ARTIFACTS.md).
Przy odtwarzaniu z archiwum sprawdź jego sumę i `SHA256SUMS`, podaj
katalog z wejściem, a wynik zapisz osobno. `predictions_sha256` i
`script_sha256` identyfikują dokładne bajty wejścia i skryptu.

## Dane wejściowe

Każdy wiersz UTF-8 zawiera jeden obiekt JSON dla jednego pytania
`choice` z trzema udanymi odczytami bez odmów. Wszystkie modele muszą
otrzymać to samo pytanie, stan i opcje. Użyj natywnych odpowiedzi
`POST /v1/basal`. Zachowaj pełną precyzję i kolejność kluczy w
`probabilities`, zapisując tę mapę jako `probs`. Sam plik `scores.jsonl`
z [doboru progów](fit-cascade.md) nie zawiera rozkładów.

| Pola | Warunek |
|---|---|
| `id`, `group`, `gold`, `split`, `mini`, `edge`, `max` | Dokładny zestaw pól wiersza. `id` jest unikalne w całym pliku. `gold` to klucz prawidłowej opcji z niezależnej etykiety. |
| `group`, `split` | Powtórzenia i powiązane teksty mają wspólną grupę. Cała grupa należy do `fit` albo do `holdout`. Obie części muszą być niepuste. |
| `mini`, `edge`, `max` | Każdy model zawiera wyłącznie `choice`, `confidence`, `ms` i `probs`. Czas `ms` musi być dodatni. |
| `probs` | Obiekt z dziesięcioma prawdopodobieństwami z [0, 1]. Klucze i kolejność muszą się zgadzać między modelami w wierszu. Dopuszczalny błąd sumy względem 1 wynosi 12 × 2⁻²³, zgodnie z tolerancją FP32 [natywnej kaskady](../../crates/basal-cli/src/cascade_answer.rs). |
| `choice`, `confidence` | Pierwszy klucz o największym prawdopodobieństwie i dokładnie to prawdopodobieństwo. Tolerancja sumy nie dotyczy wyboru ani pewności. |

Identyfikatory i klucze opcji, w tym `choice` oraz `gold`, muszą być
napisami zawierającymi znak inny niż biały. Skrypt porównuje je
dosłownie. Liczby muszą być skończone. Powtórzone pola na dowolnym
poziomie, dodatkowe pola i puste wiersze są błędem. Bez pierwotnego
żądania skrypt nie wykryje jednakowego przestawienia opcji przez wszystkie
modele. Sprawdź porządek przy zbieraniu odczytów, zanim zapiszesz wiersz.

## Dobór wyłącznie na `fit`

Ustal grupy, podział i kryteria przed analizą wyników. Do kalibracji
samych modeli użyj innych grup. Pierwszy osiągnięty model, którego miara
jest **co najmniej równa** progowi, kończy sprawę. Gdy żaden nie spełnia
warunku, pytanie trafia do człowieka. Wartość 1 przechodzi przez próg 1.

| Miara w `measures` | Wartość porównywana z progiem |
|---|---|
| `confidence` | Największe prawdopodobieństwo, zgodnie z [routingiem serwera](../../docs/ROUTING.md#odpowiedź-i-progi). |
| `margin` | Różnica dwóch największych prawdopodobieństw. Przy remisie wynosi 0. |
| `entropy` | 1 − H / ln(10), gdzie H = −Σ qᵢ ln(qᵢ). Tylko do obliczenia H dzielimy prawdopodobieństwa przez ich sumę, aby usunąć odchylenie FP32. Pomijamy zera. Rozkład jednostajny daje 0. |

Dwie ostatnie miary służą wyłącznie do symulacji. Dla każdej miary i
modelu skrypt sortuje różne wartości z `fit`. Z `n` wartości wybiera
pozycje `floor(i × (n − 1) / 8)` dla `i = 0,…,8`, licząc od zera.
Dodaje 1 i usuwa powtórzenia. Jak w `fit-cascade.py`, daje to do 1000
kombinacji progów kaskady i do 10 progów każdego pojedynczego modelu.

Przy ustalonych progach Mini i Edge zmiana progu Max wpływa tylko na
ostatnią decyzję. Skrypt liczy czasy i wywołania raz dla tej pary,
a odroczenia i pomyłki aktualizuje przy kolejnych progach Max. Wyniki
siatki wykorzystuje ponownie dla wszystkich kar i limitów.

Koszt to suma czasów wszystkich osiągniętych modeli i kar za ręczne
oceny. Dla każdej kary 0, 100, 1000 i 10 000 ms skrypt rozpatruje
osobno każdy z poniższych limitów. Zawsze odrzuca reguły bez decyzji
automatycznych na `fit`.

| Warunek na `fit` | Wartości | Co minimalizujemy |
|---|---|---|
| `max_error` wśród automatycznych decyzji | 1%, 5%, 10% | Koszt |
| `max_human_share` wśród wszystkich pytań | 0%, 1%, 5%, 10%, 20% | Udział błędów wśród automatycznych decyzji, potem koszt |
| `max_mean_cost_ms` na pytanie, z karą | 10, 25, 50, 100, 250, 500 ms | Udział błędów wśród automatycznych decyzji, potem koszt |

Przy remisie wygrywa reguła z mniejszą liczbą wywołań, a następnie
z leksykograficznie mniejszymi progami w kolejności poziomów.
Po wyborze wszystkich reguł skrypt
ocenia je bez zmian na `holdout`. Nie wybiera zwycięskiej miary na tej
podstawie.

## Odczyt wyniku

- `parameters.primary` określa główny punkt. `fit` i `holdout` na
  najwyższym poziomie podają liczby pytań i grup oraz wyniki bez ręcznej
  oceny w `always_mini`, `always_edge` i `always_max` przy głównym celu.
- Każda miara ma `grid` z progami oraz `policies` z listami punktów dla
  `cascade`, `mini_review`, `edge_review` i `max_review`. Przykładowo
  `measures.margin.policies.cascade[0]` zawiera główny punkt dla marginesu.
  Każdy punkt podaje karę `review_ms`, jeden limit, progi `thresholds`
  i osobne wyniki `fit` oraz `holdout`.
- `eligible`, `above_target` i `no_automation` liczą kolejno reguły
  dopuszczalne, przekraczające limit i bez automatyzacji na `fit`.
  Jeśli żadna nie jest dopuszczalna, progi i oba wyniki są `null`.
  `target_met` sprawdza wskazany limit osobno dla każdej części.
  Przekroczenie na `holdout` pozostaje w raporcie.
- Do wykreślenia krzywej dla ustalonej miary, polityki i kary wybierz
  jeden rodzaj limitu. Dla każdego jego poziomu odczytaj z `holdout`
  średni koszt `mean_cost_ms`, trafność `accuracy` i udział ręcznych ocen
  `human_share`. Różne limity mogą dać identyczne reguły.
- `errors`, `error_rate` i `accuracy` dotyczą decyzji automatycznych
  (`automated`). Przy ich braku na `holdout` obie proporcje i `target_met`
  są `null`. `coverage`, `human_share`, `levels.*.accepted_share` oraz
  `levels.*.forwarded_share` mają w mianowniku wszystkie pytania.
  `levels` pokazuje także liczby osiągnięć poziomu, przyjęć i błędów.
- `calls` liczy wywołania modeli. `model_ms` sumuje ich czasy, `cost_ms`
  dolicza kary. Średnie `mean_model_ms` i `mean_cost_ms` dzielą te wartości
  przez liczbę pytań. Oba pola kończące się na `_ratio_to_always_max`
  dzielą odpowiednie sumy przez czas samego Max na tej samej części.

## Ryzyko na odłożonych grupach i ograniczenia

`error_rate` jest ilorazem sum, więc większe grupy z wieloma przyjęciami
mogą mieć większy wpływ. `mean_group_error_rate` nadaje równą wagę każdej
grupie z co najmniej jedną decyzją automatyczną. `affected_group_share`
to udział takich grup z co najmniej jedną pomyłką (`groups_with_errors`
podzielone przez `groups_with_automation`). Oba wskaźniki są `null` przy
braku automatyzacji.

Dla ustalonych progów `leave_one_group_out_error_rate` pokazuje minimum
i maksimum udziału błędów po pominięciu kolejno każdej całej grupy.
`jackknife_se` opisuje zmienność tego oszacowania. Oznaczmy przez G
liczbę wszystkich grup w danej części zbioru, a przez rᵢ udział błędów
po pominięciu i-tej grupy. Błąd standardowy to pierwiastek z
`(G − 1) / G × Σ (rᵢ − średnia r)²`. Przy mniej niż dwóch grupach
z automatycznymi decyzjami pole `leave_one_group_out_error_rate` ma wartość `null`.

Traktujemy powiązane pytania łącznie. Interpretacja błędu standardowego
zakłada niezależność między grupami. Zakres po pominięciu grupy nie jest
przedziałem ufności. Przy zerze błędów w próbie zmienność może być zerowa
mimo ryzyka przyszłych pomyłek. Wyniki nie obejmują ponownego doboru
progów, zmian ruchu ani błędów grupowania. Zmiany pod wpływem `holdout`
wymagają oceny na świeżych grupach.

Porównuj trafność razem z liczbą przyjęć, bo reguły mogą automatyzować
różne pytania. Nie zakładamy poprawności odpowiedzi człowieka. Kara jest
umowna, a suma czasów odczytów pomija koordynację, kolejki, wspólne
prefiksy, przetwarzanie partiami, awarie i odmowy. Opóźnienie całej
kaskady wymaga osobnego pomiaru na docelowej ścieżce.
