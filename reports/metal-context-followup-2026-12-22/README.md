# Metal na M1 Pro. Krótkie projekcje Omni 2.0 Mini

**Przy trzech kaflach po 64 wiersze projekcje Q i O trwały krócej bez
parowania kafli.** W obu seriach dotyczyło to wszystkich pięciu zbadanych
długości. Osobne dopełnianie wejścia do każdego mnożenia zwykle podnosiło
koszt Q i O. Zachowujemy dopełnianie tylko wewnątrz MLP w Join.

To pomiary operacji na losowych danych. Nie wykazują zmiany czasu
odpowiedzi ani liczby wygranych z Edge. W [pomiarze całego modelu](../metal-context-2026-12-21/README.md)
Join przegrał przy 62, 63, 97, 112 i 161 tokenach.

## Porównanie ustawień Steel

Wymiary M × K oraz N × K opisują wejście i wagi. Przy M równym 161,
180, 181, 191 i 192 sprawdziliśmy kafel 64 × 32 × 32, WM = WN = 2.
W Join (`395ede84`) parametr `swizzle_log = 1` grupuje po dwa kafle
wierszy. Przy trzech kaflach siatka uruchamia też czwartą, pustą grupę
na każdy kafel kolumn. Przy `swizzle_log = 0` uruchamia tylko trzy.
Sam pomiar nie rozstrzyga, jaka część różnicy wynika z pustych grup.

Tabela podaje medianę zmian czasu dla pięciu długości przy przejściu
z 1 na 0. Ujemna wartość oznacza krótszy czas. Kolumny odpowiadają
dwóm kolejnościom badania długości.

| K × N | Rosnąco | Malejąco | Krócej w obu seriach |
|---|---:|---:|---:|
| 2560 × 10 240 | −1,30% | −1,22% | 4/5 |
| 10 240 × 2560 | −5,56% | −6,38% | 5/5 |
| 2560 × 2048 (Q) | −9,00% | −11,97% | 5/5 |
| 2048 × 2560 (O) | −4,76% | −6,20% | 5/5 |

Przy M = 161 suma średnich czasów Q i O spadła z 1,254 do 1,175 ms
w pierwszej serii i z 1,265 do 1,169 ms w drugiej. **SIGNAL** dla
2560 × 10 240 przy M = 180. Wynik zmienił kierunek z +2,12% na −1,60%.

Wariant `9d1f5d80` stosuje tę zmianę dla M od 161 do 192 włącznie.
Przy 129–160 Join wybiera już kafel 32-wierszowy. M to liczba wierszy
danej projekcji, więc reguła obejmuje również krótkie końcówki długich
wejść. Dla K, V i projekcji osadzeń warstw brak osobnych pomiarów.
Nie rozszerzamy wniosku na inne nieparzyste liczby kafli.

## Dopełnianie jednej projekcji

Porównaliśmy `mini_coop_0` (Steel z dopełnieniem M do wielokrotności 32
i odcięciem wyniku) z konfiguracją kafla, którą wybiera funkcja `mini_projection` z Join
dla oryginalnego M. W obu tabelach podstawą jest pojedyncze mnożenie
bez dopełnienia. W pełnym modelu Join dopełnia całe MLP przy 10 z 18
niepełnych długości (61, 62, 63, 121, 126, 127, 181, 191, 241, 255).
Przykładowo przy 181 i 191 tokenach projekcje MLP liczą 192 wiersze.
Uwzględniamy koszt kopii. Przy przejściu do 128 wierszy zmienia się też
grupowanie. Poniżej 18 długości wymagających dopełnienia. Pomijamy
64, 128, 192 i 256. Ta próba nie mierzy wspólnego dopełnienia trzech
projekcji MLP.

| K × N | Rosnąco | Malejąco | Krócej w obu | Dłużej w obu |
|---|---:|---:|---:|---:|
| 2560 × 10 240 | −1,94% | −1,40% | 13/18 | 1/18 |
| 10 240 × 2560 | −0,02% | −0,94% | 6/18 | 5/18 |
| 2560 × 2048 | +9,88% | +14,91% | 0/18 | 16/18 |
| 2048 × 2560 | +11,17% | +9,29% | 2/18 | 14/18 |

**SIGNAL przy 63 wierszach.** Suma czasów Q i O zmieniła się
o +9,63% i −24,40%. Bez dopełnienia wynosiła odpowiednio 0,533
i 0,872 ms. Dla 62, 97, 112 i 161 wierszy dopełnienie podniosło sumę
czasów w obu seriach.

## Metoda i zakres danych

Apple M1 Pro, Metal, Candle 0.11, FP16 bez kwantyzacji. Diagnostyczna
binarka `2af65244` na `d73d4063` zawiera te same konfiguracje kafla
64 × 32 × 32. Czasy pochodzą z `gemm-tune`, z wyłączonym nadpisywaniem
ustawień przez `CANDLE_METAL_ENABLE_FAST_MATH`. Po trzech rozgrzewkach
mierzono 12 wywołań między synchronizacjami GPU i dzielono czas przez 12.
Odwrócono kolejność długości, zachowując kolejność wariantów. Losowych
macierzy nie utrwalono. Nie mamy czasów pojedynczych powtórzeń.

W obu seriach sprawdzono łącznie 4224 surowe wiersze
(2 × 22 długości × 4 kształty × 24 konfiguracje z Candle).
Maksymalna różnica bezwzględna względem Candle wyniosła 0 dla wszystkich
23 wariantów. Archiwum zawiera po 88 wierszy na serię z maksimum błędu
na kształt i długość oraz wybranymi czasami.

Minimum rezerwy RAM wyniosło 11,004 GiB, minimum wolnego dysku
44 428 091 392 B. Zasilanie sieciowe, normalna termika, presja 1,
swap bez wzrostu, zero nowych swapoutów. Telemetria pozostała lokalna.
Limit wolnego miejsca wynosił 20 GB z wcześniejszym zatrzymaniem
przy 23 GB.

### Dodatkowa referencja FP32

Powtórzyliśmy pytanie „First?” z opcjami w odwrotnej kolejności
(`a` = blue, `b` = red) dla 37 długości, w tym po obu stronach progów
dopełnienia w MLP. Wersja upstream 3.0.7 (`f8713789`), CPU, FP32
z rozszerzeniem wag BF16, jeden porządek odpowiedzi. Każda długość
zgadzała się z tokenizacją. Wszystkie decyzje po kalibracji to `b`.
Najniższe prawdopodobieństwo tej odpowiedzi wyniosło 87,56% przy 60
tokenach. **GAP** dla porównania tej serii z Metal. Referencja służy
do kontroli numerycznej. Jej czasu nie porównujemy z GPU.

## Sprawdzenie wariantów modelu

Zbudowaliśmy osobno dwa warianty na bazie Join. W `71e16bc7` Metal
zapisuje osadzenia w kolejności warstw, aby każda warstwa mogła
odczytać ciągły blok bez dodatkowej kopii. W `9d1f5d80` zmienia się
wyłącznie grupowanie kafli. Oba warianty przeszły kompilację release
i Clippy na Metal.

**GAP dla obu wariantów.** Po kompilacji rezerwa wynosiła odpowiednio
12,34 i 12,27 GiB przy wymaganych 14 GiB. Modeli nie uruchomiono.
Nie potwierdziliśmy zgodności bitowej z Join ani wpływu tych zmian
na czas odpowiedzi. Oba warianty pozostają poza główną ścieżką inferencji.

## Dane i odtworzenie

Archiwum ma SHA-256
`39b8eb5248948b52d0690f3a143b50107244f915e382db905473430e53bc8393`.
Po pobraniu z autoryzacją i anonimowo sprawdziliśmy obie sumy archiwum,
wszystkie 10 plików i zgodność odtworzonego podsumowania bajt po bajcie.

```text
hf://buckets/itsoltech/basal-rs/measurements/metal-context-followup-2026-12-22/39b8eb5248948b52d0690f3a143b50107244f915e382db905473430e53bc8393/measurement-data.tar.gz
```

W pustym katalogu wykonaj poniższe polecenia.

```sh
key=metal-context-followup-2026-12-22
sha=39b8eb5248948b52d0690f3a143b50107244f915e382db905473430e53bc8393
hf buckets cp "hf://buckets/itsoltech/basal-rs/measurements/$key/$sha/measurement-data.tar.gz" data.tar.gz
echo "$sha  data.tar.gz" | sha256sum -c -
tar -xzf data.tar.gz
sha256sum -c SHA256SUMS
data="reports/$key"
python3 -I "$data/boundaries.py" --measurement-artifacts "$data" > summary.json
cmp summary.json "$data/summary.json"
```

W tym katalogu danych `measurements/margin.json` i `marginBack.json`
zawierają kolejno M, K, N, czas Candle, czas z dopełnieniem, czasy
dla grupowania 0–3 (wszystkie w ms) i maksymalną różnicę. Plik
`binaries.json` wiąże obie serie z rewizją i SHA-256 binarki.

Archiwum pozwala przeliczyć podsumowanie. Rewizja diagnostyczna
`2af65244` jest dostępna tylko na lokalnej gałęzi `measurement/m6coop`.
Standardowy `gemm-tune` bada inne kształty. Poniższe polecenie wymaga
binarki release z tej lokalnej rewizji (`BASAL`) i zewnętrznego nadzoru
jak w poprzednim raporcie.
Przy drugiej próbie podaj `--m` w odwrotnej kolejności.

```sh
set --
for m in 60 61 62 63 64 97 112 120 121 126 127 128 161 180 181 191 192 225 240 241 255 256
do
  set -- "$@" --m "$m"
done
env -u CANDLE_METAL_ENABLE_FAST_MATH nice -n 15 "$BASAL" gemm-tune --dtype f16 "$@" --reps 12
```

W `measurements/ref-reverse-omni.json` są długości, sumy SHA-256 list
identyfikatorów tokenów, logity oraz prawdopodobieństwa przed kalibracją
i po niej. Użyj środowiska referencyjnego z poprzedniego raportu
z `tools/reference` w `PYTHONPATH`, `BASAL_UPSTREAM` wskazującym
checkout 3.0.7 i `OMNI` wskazującym pełny model.

```sh
python3 -I "$data/reverse.py" omni 60 61 62 63 64 65 90 91 95 96 97 112 120 121 127 128 129 150 151 \
  159 160 161 180 181 191 192 193 210 211 223 224 225 240 241 255 256 257 > reverse.jsonl
nice -n 15 python3 "$data/fp32.py" "$OMNI" reverse.jsonl export
python3 -I "$data/reduce_reference.py" export > reference.json
```
