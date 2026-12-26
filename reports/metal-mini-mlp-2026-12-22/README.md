# Omni 2.0 Mini na M1 Pro. Dopełnienie MLP i grupowanie kafli

**Mediana skrócenia czasu MLP wyniosła 4,67% dla 100 rozmiarów,
przy których połączenie Fill i Three zmienia konfigurację Join.**
Dla 97 z nich czas spadł w obu seriach. Dla pozostałych 125 spośród
225 badanych rozmiarów połączenie zachowuje ustawienia Join.

Zmierzony odcinek obejmuje opcjonalną kopię wejścia, trzy projekcje
i GELU z mnożeniem. Użyliśmy losowych danych. Nie mierzono czasu
odpowiedzi, uwagi, norm, osadzeń warstw ani połączeń rezydualnych.
Wynik nie zmienia [porównania Join z Edge](../metal-context-2026-12-21/README.md).

## Wyniki

Dla każdej liczby wierszy M liczymy medianę ośmiu czasów danego
wariantu z dwóch serii. Zmiana to 100 × (mediana wariantu / mediana
odniesienia − 1). Każdy rozmiar ma taką samą wagę. W tabeli pomijamy
rozmiary, przy których obie strony używają tych samych ustawień.
„W obu” wymaga krótszej mediany w każdej serii oddzielnie. Ostatnia
kolumna dodatkowo wymaga, aby w każdej serii najwolniejsza runda
wariantu była krótsza od najszybszej rundy odniesienia.

| Wariant względem odniesienia | Mediana zmian | Krócej łącznie | W obu | W obu bez nakładania |
|---|---:|---:|---:|---:|
| Fill względem Join | −4,34% | 88/88 | 86/88 | 73/88 |
| Three względem Join | −1,93% | 32/32 | 29/32 | 14/32 |
| Fill i Three względem Join | −4,67% | 100/100 | 97/100 | 83/100 |
| Fill i Three względem Fill przy 161–180 | −2,16% | 20/20 | 20/20 | 12/20 |
| Fill i Three względem Three przy 161–180 | −4,12% | 20/20 | 20/20 | 17/20 |

Dla połączenia względem Join **17/100 to SIGNAL**. Zakresy czasów
nachodzą na siebie przynajmniej w jednej serii. Dla M = 187, 233
i 237 kierunek zmiany zależał od kolejności. W serii rosnącej czas
wzrósł odpowiednio o 0,68%, 0,48% i 0,12%, a w malejącej spadł
o 2,38%, 3,73% i 3,76%. Przy pięciu ze 100 rozmiarów mediana Join
różniła się między seriami o ponad 5%, najwięcej przy 237 wierszach
(−10,11% w serii malejącej względem rosnącej). Po obliczeniu zmian
oddzielnie w każdej serii i uśrednieniu ich dla każdego M mediana
tych średnich wynosi −4,74%.
Rozłączne zakresy nie stanowią testu istotności statystycznej.

### Pięć długości, przy których Join przegrywał z Edge

Mediany MLP w ms. Podajemy ustawienia odpowiadające ścieżkom w modelu.

| M | Join | Fill | Three | Fill i Three | Zmiana względem Join |
|---:|---:|---:|---:|---:|---:|
| 62 | 2,7804 | bez zmian | bez zmian | bez zmian | te same ustawienia |
| 63 | 2,7782 | bez zmian | bez zmian | bez zmian | te same ustawienia |
| 97 | 5,5016 | 5,2917 | 5,5016 | 5,2917 | −3,81% |
| 112 | 5,5480 | 5,3041 | 5,5480 | 5,3041 | −4,40% |
| 161 | 8,2856 | 7,9817 | 8,1438 | 7,8183 | −5,64% |

Identyczne konfiguracje odnoszą się do tego samego pomiaru. Przy 62
i 63 wierszach Join już dopełniał MLP do 64. Pominięcie dopełnienia
dało odpowiednio 2,9830 i 2,9760 ms. Żadna z dwóch badanych zmian
nie rozwiązuje tych dwóch przegranych.

## Co się zmienia

- **Join** (`395ede84`) dopełnia raz wejście do MLP do wielokrotności
  32, gdy trzeba dodać najwyżej 1/16 liczby wierszy. Przy dwóch lub
  większej liczbie pełnych kafli 64-wierszowych stosuje grupowanie
  parami.
- **Fill** (`edfff5a0`) rozszerza dopełnianie do końca niepełnego
  kafla 64-wierszowego, gdy M ≤ 256 i reszta z dzielenia M przez 64
  jest większa niż 32. Dotyczy dodatkowo M = 33–60, 97–120, 161–180
  i 225–240. Przy 97–120 po dopełnieniu do 128 zmienia się też
  grupowanie kafli.
- **Three** (`9d1f5d80`) wyłącza parowanie trzech kafli po 64 wiersze
  przy M = 161–192. Zobacz też [pomiar oddzielnych projekcji](../metal-context-followup-2026-12-22/README.md).
- **Połączenie** (`a3fe80a4`) używa obu reguł. Dla M = 161–180
  dopełnienie prowadzi do 192 wierszy, więc wszystkie trzy projekcje
  korzystają z trzech niesparowanych kafli. M oznacza rozmiar danej
  projekcji, również w ostatnim fragmencie dłuższego promptu.

Nie rozszerzamy dopełniania na wszystkie pozostałe niepełne kafle.
Wśród 66 rozmiarów, które korzystają z kafli 32-wierszowych i nie
spełniają warunku Join, dopełnienie skróciło czas w 63 przypadkach,
z medianą zmiany −1,53% dla wszystkich 66. Przy 197 i 199 wierszach
łączna mediana wzrosła o 0,77% i 0,76%, przy czym tylko przy 199
wzrosła w obu seriach. **SIGNAL przy 201 wierszach.** Łączna mediana
wzrosła o 2,30%, choć w osobnych seriach spadła o 1,93% i 0,04%.
Mediana bez dopełnienia wynosiła 10,631 ms w pierwszej i 9,293 ms
w drugiej serii. Połączenie prób o tak różnych czasach odwraca kierunek
zmiany. Przy ośmiu wielokrotnościach 32 oba ustawienia
dopełnienia wykonują te same mnożenia. Mediana zmiany wyniosła −0,05%.

## Metoda i kontrola liczbowa

Apple M1 Pro, Metal, Candle 0.11, wagi FP16 bez
kwantyzacji. Diagnostyczna binarka release `b247e679` na Join używa
tych samych operacji `mini_projection` i `MiniOp::GeluMul`.
Dla Three wybiera wprost kafel (64, 32, 32, 2, 2) bez grupowania.
Wejścia mają 2560 kolumn. Dwie projekcje dają po 10 240 kolumn,
a ostatnia przywraca 2560. Po dopełnieniu odcinamy dodatkowe wiersze.
Generator Metal otrzymuje ziarno 42. Wejście ma rozkład normalny
o średniej 0 i odchyleniu 1, wagi mają odchylenie 0,02. W obrębie
serii wagi są wspólne, a warianty przy każdym M używają tego samego
wejścia. Po odwróceniu kolejności M generator przypisuje inne
próbki wejścia do poszczególnych długości.

Dla każdego M od 32 do 256 włącznie sprawdziliśmy skończoność
i porównaliśmy bity wszystkich wartości FP16 na wyjściu z ustawieniem
Join przed pomiarem czasu. **Zgodność bitowa we wszystkich wariantach
obu serii.** Wzorzec to MLP Join. To nie jest porównanie pełnego
modelu z FP32 ani kontrola wszystkich pośrednich tensorów.

Pierwsza seria przechodziła po M rosnąco, druga malejąco. W każdej
cztery rundy z odwróceniem kolejności wariantów po każdej rundzie.
Czas rundy to średnia ośmiu przebiegów między synchronizacjami GPU
po trzech rozgrzewkach. Archiwum zawiera 2056 takich średnich na
serię z dokładnością do nanosekundy. Nie zawiera surowych tensorów
ani czasu każdego z ośmiu wywołań.

| Seria | Czas (s) | Min. rezerwa RAM (GiB) | Szczyt RSS (MiB) |
|---|---:|---:|---:|
| Rosnąca | 165,04 | 11,133 | 53,73 |
| Malejąca | 164,65 | 10,750 | 56,45 |

Minimum wolnego dysku 45 390 311 424 B przy limicie 20 GB i progu
zatrzymania 23 GB. Zasilanie sieciowe, termika prawidłowa, presja 1,
swap bez wzrostu, zero nowych swapoutów. Bez zatrzymań bezpieczeństwa.

**GAP dla całego modelu.** Połączenie (`a3fe80a4`) przeszło kompilację release i Clippy na Metal. Przy rezerwie
12,11 GiB i wymaganym minimum 14 GiB nie uruchamialiśmy modelu.
Three zmienia również inne projekcje, w tym K, V oraz wspólną projekcję
osadzeń warstw. Przed włączeniem tych zmian do inferencji potrzebne
jest porównanie eksportów i czasu odpowiedzi z Join na tych samych
wejściach.

## Dane i odtworzenie

```text
hf://buckets/itsoltech/basal-rs/measurements/metal-mini-mlp-2026-12-22/714ea473e09b4a23df69a495b8a2ed2863d3eebe185387a55c2004ec7fa4f95a/measurement-data.tar.gz
```

SHA-256 archiwum podajemy w zmiennej `sha`. Przy pobraniu z autoryzacją
i anonimowo zgadzały się suma archiwum, sumy pięciu plików i wynik
ponownego przeliczenia `summary.json` bajt po bajcie.

```sh
key=metal-mini-mlp-2026-12-22
sha=714ea473e09b4a23df69a495b8a2ed2863d3eebe185387a55c2004ec7fa4f95a
hf buckets cp "hf://buckets/itsoltech/basal-rs/measurements/$key/$sha/measurement-data.tar.gz" data.tar.gz
echo "$sha  data.tar.gz" | sha256sum -c -
tar -xzf data.tar.gz
sha256sum -c SHA256SUMS
data="reports/$key"
python3 -I "$data/mlp.py" --measurement-artifacts "$data" > summary.json
cmp summary.json "$data/summary.json"
```

W katalogu danych `run.json` zawiera ustawienia, SHA-256 binarki
i podsumowanie kontroli. Każdy wiersz `measurements/block.json`
i `measurements/blockBack.json` zawiera M, wektor czterech czasów bez
dopełnienia i wektor z dopełnieniem. Dla M = 161–192 dochodzą dwa
wektory w tej samej kolejności z wyłączonym parowaniem. W pliku
`summary.json` pole `modes` wskazuje indeks wektora od zera.

Archiwum wystarcza do ponownego przeliczenia wyników. Do nowego
pomiaru potrzebna jest lokalna gałąź `measurement/m6block`
(`b247e679`). Zwykła binarka nie zawiera opcji `--mini-mlp`.
Przy zewnętrznym nadzorze zasobów pierwsza seria wygląda następująco.
Dla drugiej odwróć argumenty zakresu w `seq` i użyj kroku −1.

```sh
set --
for m in $(seq 32 256)
do
  set -- "$@" --m "$m"
done
env -u CANDLE_METAL_ENABLE_FAST_MATH nice -n 15 "$BASAL" gemm-tune --mini-mlp --dtype f16 --reps 8 "$@"
```
