# Dobór progów kaskady na podstawie kosztu decyzji

`basal optimize-policy` odtwarza odpowiedzi modeli na oznaczonych pytaniach
`choice` i wybiera progi dla [polityki review](ROUTING.md). Szuka najniższego
średniego kosztu pytania przy jednoczesnym ograniczeniu błędów automatyzacji,
liczby spraw przekazywanych ludziom i opóźnienia. Działa lokalnie w Rust.
Nie wymaga Pythona, GPU, wag ani działającego serwera.

Kolejność modeli, cele i sposób pomiaru ustala operator **przed** analizą.
Tylko dane `fit` wpływają na wybór progów. Na odłożonych grupach `holdout`
narzędzie sprawdza jedną wybraną politykę. Proponuje sekcję YAML dopiero po
spełnieniu wszystkich limitów w obu częściach. Nie zmienia konfiguracji
serwera ani nie uruchamia kaskady.

## Przykład od początku do końca

Poniższe polecenia wykonaj w jednej sesji Bash z `basal` w `PATH`. Dane
są wymyślone do pokazania rachunku. Litery A i B to klucze opcji. Wszystkie
czasy podano w milisekundach.

```bash
base=.cache/measurement-artifacts
mkdir -p "$base"
d=$(mktemp -d "$base/policy-example-$(date +%F)-XXXXXX")
cat > "$d/scores.jsonl" <<'JSONL'
{"id":"f1","group":"1","split":"fit","gold":"A","a":{"choice":"A","confidence":0.96,"ms":4,"gpu_ms":2},"b":{"choice":"A","confidence":0.98,"ms":8,"gpu_ms":6}}
{"id":"f2","group":"2","split":"fit","gold":"B","a":{"choice":"A","confidence":0.60,"ms":4,"gpu_ms":2},"b":{"choice":"B","confidence":0.85,"ms":8,"gpu_ms":6}}
{"id":"f3","group":"3","split":"fit","gold":"A","a":{"choice":"B","confidence":0.50,"ms":4,"gpu_ms":2},"b":{"choice":"B","confidence":0.55,"ms":8,"gpu_ms":6}}
{"id":"h1","group":"4","split":"holdout","gold":"B","a":{"choice":"B","confidence":0.99,"ms":4,"gpu_ms":2},"b":{"choice":"B","confidence":0.97,"ms":8,"gpu_ms":6}}
{"id":"h2","group":"5","split":"holdout","gold":"B","a":{"choice":"A","confidence":0.62,"ms":4,"gpu_ms":2},"b":{"choice":"B","confidence":0.90,"ms":8,"gpu_ms":6}}
{"id":"h3","group":"6","split":"holdout","gold":"A","a":{"choice":"B","confidence":0.56,"ms":4,"gpu_ms":2},"b":{"choice":"B","confidence":0.51,"ms":9,"gpu_ms":6}}
JSONL

policy=(basal optimize-policy --scores "$d/scores.jsonl"
  --model a=basal-2.0-mini --model b=basal-cortex-1.0-edge
  --max-error 0 --daily-volume 100 --review-ms 10)

"${policy[@]}" --max-manual-reviews-daily 34 --max-latency-ms 20 \
  --alias cascade-przyklad-v1 --out "$d/report.json" --routing-out "$d/routing.yml"
cat "$d/routing.yml"
```

Dla progów `0.96` i `0.85` pierwszy model rozstrzyga `f1`, drugi `f2`,
a `f3` wymaga człowieka. Obie decyzje automatyczne są trafne. Koszt
GPU wynosi `3 × 2 + 2 × 6 = 18` ms. Po doliczeniu jednej ręcznej oceny
otrzymujemy `(18 + 10) / 3 ≈ 9,33` ms kosztu na pytanie. Prognoza ręcznych
ocen to `ceil(100 × 1/3) = 34` na dobę. Maksymalny czas modeli wynosi 12 ms
na `fit` i 13 ms na `holdout`. W obu częściach próby spełniono limity.

Na tych samych sztucznych danych można obejrzeć dwa przypadki bez YAML.

```bash
# Już fit wymaga co najmniej 34 ręcznych ocen przy zerze błędów.
"${policy[@]}" --max-manual-reviews-daily 33 --max-latency-ms 20

# Zwycięzca z fit osiąga limit na pytaniu h3.
"${policy[@]}" --max-manual-reviews-daily 34 --max-latency-ms 13 --json
```

## Dane wejściowe

Format rozwija [scores.jsonl dla fit-cascade](../tools/perf/fit-cascade.md).
Każdy wiersz to obiekt JSON w UTF-8 o rozmiarze do 2 MiB wraz z końcem linii.
Wymagane są dokładnie cztery pola metadanych i po jednym polu na każdy model.

| Pole | Warunek |
|---|---|
| `id` | Unikalny identyfikator pytania w całym pliku. |
| `group` | Wspólny identyfikator powiązanych pytań, powtórzeń i bliskich duplikatów. |
| `split` | `fit` albo `holdout`. Obie części muszą zawierać dane. Grupa może należeć tylko do jednej części. |
| `gold` | Prawidłowy klucz opcji z niezależnej etykiety. |
| Pole modelu | Obiekt zawierający dokładnie `choice`, `confidence`, `ms` i opcjonalnie `gpu_ms`. |
| `choice` | Klucz wybranej opcji. Przy remisie wybierz pierwsze maksimum w pierwotnej kolejności opcji. |
| `confidence` | Największa wartość z `probabilities`, bez zaokrąglania, w przedziale (0, 1]. |
| `ms` | Zmierzony dodatni czas odczytu tego pytania przez model. Wymagany również przy pomiarze GPU. |
| `gpu_ms` | Dodatni zmierzony czas pracy GPU przypisany odczytowi. Podaj dla wszystkich modeli i wierszy w obu częściach albo pomiń wszędzie. |

Identyfikatory i klucze opcji są napisami zawierającymi co najmniej jeden
znak inny niż biały. Porównanie jest dosłowne. Liczby muszą być skończonymi
liczbami JSON. Puste wiersze, powtórzone klucze, brakujące, obce i puste
pola, w tym jawne `null`, przerywają analizę.

Zbierz komplet udanych odpowiedzi bez odmów z `POST /v1/basal` dla tego samego
pytania i tych samych opcji. Przy zapisie sprawdź regułę maksimum. Sama wartość
`confidence` nie pozwala później wykryć innej miary pewności. Zachowaj
wersje modeli, ustawienia, źródło etykiet, metodę podziału i sposób pomiaru
czasów. Kalibruj modele na osobnych grupach. Program wykrywa wspólne
identyfikatory, ale nie rozpozna dwóch kopii opisanych różnymi grupami.

## Parametry

| Opcja | Znaczenie |
|---|---|
| `--scores FILE` | Plik z odczytami i etykietami. |
| `--model FIELD=NAME` | Powtórz od 2 do 4 razy w kolejności wykonania. `FIELD` to pole JSON, `NAME` to dokładna nazwa z `basal.json`. Pola i nazwy muszą być unikalne. |
| `--max-error` | Dopuszczalny udział błędów wśród automatycznych decyzji, od 0 do 1. Dla 1% wpisz `0.01`. |
| `--daily-volume` | Prognozowana dodatnia całkowita liczba **pytań** na dobę. W jednym żądaniu HTTP może być wiele pytań. |
| `--max-manual-reviews-daily` | Całkowity limit ręcznych ocen na dobę, od 0 do `--daily-volume`. |
| `--max-latency-ms` | Całkowity limit od 1 do 600000 ms. Suma czasów modeli dla każdego pytania musi być mniejsza od tej wartości. |
| `--review-ms` | Nieujemna skończona kara za przekazanie pytania człowiekowi, domyślnie 0. Wyraź koszt recenzji w równoważnych milisekundach pracy modeli. |
| `--alias` | Nazwa zgodna z [regułami routingu](ROUTING.md#konfiguracja). Domyślnie `cascade-optimized`. |
| `--out FILE` | Zapisz pełny raport JSON w nowym pliku. |
| `--routing-out FILE` | Zapisz sekcję `routing` w nowym pliku tylko dla statusu `validated`. |
| `--json` | Na standardowym wyjściu wypisz pełny raport JSON zamiast podsumowania i ewentualnego fragmentu YAML. |

Pierwsze sześć opcji jest wymaganych. `FIELD` i `NAME` mogą zawierać litery
ASCII, cyfry, kropki, myślniki i podkreślenia. Pola metadanych są zastrzeżone.
Skróty z katalogu modeli oraz adresy repozytoriów nie zastępują nazw.
Własne modele można podać po nazwie. Program nie czyta ich manifestów.

## Przykład z publicznego archiwum trzech modeli

[Pobierz i sprawdź archiwum](../reports/cascade-policies-2026-12-12/README.md#dane-i-odtworzenie)
zgodnie z [procedurą dla artefaktów](MEASUREMENT_ARTIFACTS.md). Wskaż katalog,
w którym po rozpakowaniu znajdują się `SHA256SUMS` i `reports/`. Przykład
zakłada poniższe położenie katalogu i korzysta bezpośrednio z 2526 wierszy
MASSIVE 1.1 opisanych w raporcie.

```bash
dir=.cache/measurement-artifacts/cascade-policies-2026-12-12
scores="$dir/reports/cascade-policies-2026-12-12/quality/scores.jsonl"
basal optimize-policy --scores "$scores" \
  --model mini=basal-2.0-mini \
  --model edge=basal-cortex-1.0-edge \
  --model max=basal-cortex-1.0-max \
  --max-error 0.05 --review-ms 1000 --daily-volume 10000 \
  --max-manual-reviews-daily 500 --max-latency-ms 300 --json
```

W archiwalnym pliku brakuje `gpu_ms`, więc koszt opiera się na `ms`.
Wynik referencyjny dla tych samych progów siatki, celu 5% i kary 1000 ms
znajduje się w sąsiednim `quality/fit.json`. Wcześniejszy skrypt nie nakładał
dodatkowych limitów dobowych ani czasowych. Porównaj kolejno wybrane progi,
liczby decyzji, błędów i ręcznych ocen na obu częściach. Sumowanie czasów
w innej kolejności może zmienić końcowe cyfry.

## Jak odczytać wynik

| `status` | Znaczenie |
|---|---|
| `validated` | Limity spełnione na obu próbach. `routing_yaml` zawiera propozycję do oceny. |
| `fit_infeasible` | W badanej siatce nie znaleziono dopuszczalnej polityki na `fit`. Oba pola `result` są `null`. Nie oceniano progów na `holdout`. |
| `holdout_failed` | Zwycięzca z `fit` nie spełnia warunków na `holdout`. Oba wyniki pokazują tę samą politykę. Program nie szuka kolejnego wariantu. |

Bez `--routing-out` każdy z trzech statusów oznacza zakończoną analizę
z kodem wyjścia 0. Z `--routing-out` brak dopuszczalnej propozycji daje
kod 1 po wypisaniu raportu. Błędy wejścia i zapisu również dają kod
niezerowy. Program nie nadpisuje istniejących plików. Używaj nowych
ścieżek i sprawdzaj status bieżącego raportu.

Raport identyfikuje wersję programu, SHA-256 bajtów wejścia, modele, cele
i podstawę kosztu (`cost_basis`). Każda część zawiera liczby pytań i grup.
`groups_with_errors` zlicza grupy z co najmniej jednym błędem automatycznym.
Kolejność `thresholds`, `levels` i osi `search.grid` odpowiada `models`.
`search.evaluated` i `search.eligible` liczą odpowiednio wszystkie sprawdzone
oraz dopuszczalne kombinacje na `fit`.

- Na danym poziomie `reached` oznacza liczbę wywołań, `accepted` liczbę
  automatycznych decyzji, `errors` liczbę błędów wśród nich.
- `error_rate = errors / automated`. Brak automatyzacji daje `null`
  i wyklucza politykę. `coverage = automated / rows`. Ręczne oceny
  (`human`) nie liczą się jako trafienia. `manual_reviews_daily` zaokrągla
  w górę iloczyn `daily_volume × human / rows` przed porównaniem z limitem.
- `model_ms` sumuje `ms` wszystkich osiągniętych poziomów. Jeżeli dostarczono
  pomiary GPU, `gpu_ms` zawiera ich sumę i jest podstawą kosztu. W przeciwnym
  razie `gpu_ms` pozostaje `null`. Program nie szacuje czasu GPU z czasu HTTP.
  `cost_ms` to podstawa powiększona o `human × review_ms`. Dzieląc przez
  `rows`, otrzymujemy `mean_cost_ms`.
- `peak_latency_ms` to **maksimum** sumy czasów `ms` osiągniętych poziomów
  dla pojedynczego pytania, także przekazanego człowiekowi. Kolejne poziomy
  wykonują się szeregowo. Kara za recenzję dotyczy tylko kosztu.
- `violations` wylicza niedotrzymane ograniczenia. Przy braku propozycji
  `routing_yaml` ma wartość `null`. W `tradeoffs` znajdziesz trzy warianty
  z `fit` dla trzech celów. Dla każdego celu program najpierw minimalizuje
  liczbę pozostałych naruszonych limitów, potem odpowiednio błąd, udział
  ręcznych ocen albo szczytowe opóźnienie. Warianty mogą się pokrywać.

## Zakres poszukiwań i wdrożenie

Program tworzy siatkę wyłącznie na `fit` według reguły z
[fit-cascade](../tools/perf/fit-cascade.md#jak-skrypt-wybiera-progi).
Dla każdego modelu sortuje `n` różnych wartości pewności, wybiera pozycje
`floor(i × (n − 1) / 8)` dla `i = 0,…,8`, dodaje 1 i usuwa powtórzenia.
Sprawdza wszystkie kombinacje w siatce, najwyżej 10 000 dla czterech
modeli. Wykorzystuje zbiorcze liczniki według pozycji odczytów względem
progów. W pamięci przechowuje odczyty liczbowe obu prób i indeksy grup.
Podczas wczytywania pamięta też identyfikatory, aby wykryć powtórzenia.

Pierwszy osiągnięty model z `confidence >= próg` kończy sprawę.
Próg 1 nadal przyjmuje pewność 1. Jeżeli żaden model nie spełni warunku,
pytanie trafia do człowieka. Spośród dopuszczalnych polityk program wybiera
najniższy koszt, następnie najmniej wywołań modeli, a przy dalszym remisie
pierwszy leksykograficznie zestaw progów. Lepsze rozwiązanie może istnieć
poza siatką lub przy innej kolejności modeli.

**To symulacja offline.** `certified` pozostaje `false`. Prognoza ręcznych
ocen nie ogranicza faktycznego ruchu. Powiązane pytania nie muszą być
niezależne. Po zmianie polityki pod wpływem `holdout` odłóż nowe grupy do
walidacji. Osobno zmierz rzeczywiste czasy, w tym kolejki, narzut żądania,
partie, współdzielone prefiksy, błędy i odmowy. Zweryfikuj wydajność i ryzyko
na docelowej konfiguracji.

Wygenerowany fragment ustawia `max_inflight: 1`, `shutdown_grace_ms: 30000`
oraz `deadline_ms` i każdy `timeout_ms` na wartość `--max-latency-ms`.
W serwerze wszystkie poziomy dzielą wspólny termin obejmujący również
narzut obsługi. Przejrzyj te limity, nazwy, rewizje i opcje fizycznych
modeli. Scal propozycję ręcznie z kopią [konfiguracji serwera](ROUTING.md#konfiguracja),
zachowując jedną sekcję `routing`. Sprawdź kopię przez `basal doctor --config
serve-routing.yml`. Plik zawierający samą sekcję `routing` wymaga uzupełnienia
m.in. o `models`.
