# Omni 2.0 Mini i Bielik 3.0 Mini na M1 Pro

21 grudnia 2026 r.

- **Omni Mini BF16** zachowało 46/46 decyzji względem FP32 upstreamu.
  Czas pojedynczego eksportu spadł z 33,11 do 19,89 s. Zabrakło miejsca
  na powtórzenia przy przyjętej rezerwie dysku. Nie znamy przyspieszenia
  pojedynczego żądania. Nową ścieżkę włączyliśmy wyłącznie w BF16.
- **Bielik Mini FP16** zachował 48/48 decyzji w A, B i C.
  Zmiana kafli mnożenia macierzy spowolniła część prób. Wycofaliśmy ją.
  Alternatywna uwaga SDPA skróciła mediany o 0,9–2,7%, ale zmieniła
  prawdopodobieństwa. Pozostaje opcją diagnostyczną.

## Omni 2.0 Mini

W `mini-last-token.v1` cztery sąsiednie głowy zapytania korzystają
z jednej głowy kluczy i wartości. Dwie grupy obliczamy razem w FP32,
bez czterokrotnego powielania kluczy i wartości. Warstwy lokalne używają
wspólnej maski przyczynowej, a globalne widzą cały tekst. Po ostatniej
warstwie wytwarzającej nowe klucze i wartości pozostałe 18 warstw
aktualizuje tylko pozycję odpowiedzi i zachowuje dostęp do kluczy
i wartości całego tekstu.

Zmiana dotyczy pojedynczego tekstu dwukierunkowego od 2 do 512 tokenów
włącznie. Na Macu sprawdziliśmy zakres 87–192 tokenów. Wybrany profil nie obejmuje Mini Preview, mimo identycznych
wymiarów warstw. Ustawienie `--kernels candle` wyłącza nową ścieżkę.

### Wagi do próby tekstowej

Żeby zachować rezerwę dysku, pobieraliśmy oryginał strumieniowo
i zapisaliśmy osobny plik z częścią tekstową. Skrypt `text-only.py`
kopiuje 665 tensorów `model.language_model.*`, bez koderów obrazu
i audio. Zweryfikowaliśmy SHA-256 całego oryginału, nazwy, kształty,
typy i zakresy danych tensorów. Skrót pliku pochodnego był identyczny
na Macu i w niezależnie przygotowanej kopii na Linuksie.

Obie wersje korzystały z tego samego pliku i `--table-offload on`.
Tabele zajmują 6,50 GiB. Silnik czyta potrzebne wiersze z pliku.
Pozostałe tensory tekstowe zajmują w pliku 7,40 GiB. To rozmiar danych,
bez buforów roboczych ani pamięci podręcznej systemu.

**Kalibracja.** Silnik zgłosił `checkpoint content differs from calibration`
dla obu wersji. Zachował temperatury z oryginalnego `CALIBRATION.json`
i wyłączył certyfikowane progi. Wyniki dotyczą tej próby tekstowej.
Do normalnej pracy używaj pełnego checkpointu wydawcy.

| Miara eksportu BF16, 46 odczytów | A | B |
|---|---:|---:|
| Czas z manifestu, s | 33,11 | 19,89 |
| Czas procesu, s | 79,72 | 69,62 |
| Szczyt RSS procesu, MiB | 7740,95 | 6473,58 |
| Minimum wolnych stron i stron plikowych łącznie, GiB | 11,849 | 10,569 |
| Minimum wolnego dysku, GiB | 73,029 | 72,587 |

To jeden eksport A, następnie jeden B. Kolejność uruchomień, stan pamięci
podręcznej i pierwsze wywołania kerneli mogą wpływać na różnicę.

Po eksporcie B wolne miejsce utrzymało się poniżej 73 GiB. Przerwaliśmy
przed serią pomiarów czasu, próbami granic i FP16. Usunęliśmy tymczasowe
wagi i dokończyliśmy porównanie zapisanych wyników. W `96a6af36`
zawęziliśmy warunek wyboru ścieżki do BF16. FP16 zachowuje dotychczasowe
obliczenia. Na Macu uruchomiliśmy A i B, a końcową zmianę warunku
sprawdziliśmy statycznie i w kompilacjach linuksowych.

## Bielik 3.0 Mini w FP16

W `gemm-tune` sprawdziliśmy 20 kombinacji parametrów na każdym z 20
kształtów, po 12 powtórzeń, na losowych danych. Wszystkie 400 porównań
z Candle dały zerową maksymalną różnicę. Dla 160 wierszy projekcji
z 11 008 do 2048 kolumn kafel 32 × 32 skrócił czas z 2,281 do 2,122 ms
względem dotychczasowego kafla 32 × 64. Samo Candle zajęło 2,503 ms.
Bazowy silnik już stosował mniejsze kafle przy części długości.

W B (`bielik-mini.v1`) sprawdziliśmy kafle 64 × 32 z krokiem 32
w wymiarze redukcji. Dla końcówki z 1–32 wierszami użyliśmy 32 × 32
dla dwóch projekcji o wyjściu 2048 i zachowaliśmy 32 × 64 dla pozostałych.
Zakres zmiany to 64–512 wierszy na M1 Pro. Wszystkie liczby z eksportów
A i B były identyczne, także dla dodatkowych długości 96, 127, 128, 129,
160, 255, 256, 257, 511, 512 i 513 tokenów.

### Pierwsza seria

| Tokeny | A1 | B1 | B2 | A2 | A | B | Zmiana czasu B |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 96 | 286,10 | 275,84 | 277,27 | 273,65 | 279,20 | 277,22 | −0,71% |
| 128 | 349,27 | 363,40 | 423,81 | 374,98 | 351,03 | 384,27 | +9,47% |
| 160 | 480,12 | 659,18 | 628,52 | 769,10 | 560,96 | 643,85 | +14,77% |
| 256 | 671,26 | 748,92 | 758,43 | 710,39 | 694,85 | 753,82 | +8,49% |
| 512 | 1412,82 | 1576,32 | 1621,41 | 1688,61 | 1544,91 | 1588,90 | +2,85% |

Przy 160 tokenach druga mediana A była o 60% wyższa od pierwszej.
Zmienność w obrębie jednej wersji ogranicza wnioski o przyczynie różnic.

### Powtórzenie z innym kernelem uwagi

W drugiej serii dodaliśmy C. Jest to binarka A z istniejącym ustawieniem
`BASAL_ATT=sdpa`. Manifesty potwierdziły `sdpa` w C oraz `attn_tree_f32`
w A i B. Kolejność to A1, B1, C1, C2, B2, A2. Oba porównania w tej
tabeli korzystają z tych samych dwóch przebiegów A.

| Tokeny | A | B | C | Zmiana B | Zmiana C |
|---:|---:|---:|---:|---:|---:|
| 96 | 279,87 | 286,49 | 276,06 | +2,37% | −1,36% |
| 128 | 347,80 | 340,22 | 340,87 | −2,18% | −1,99% |
| 160 | 470,01 | 483,40 | 465,75 | +2,85% | −0,91% |
| 256 | 670,52 | 698,63 | 652,83 | +4,19% | −2,64% |
| 512 | 1354,45 | 1353,23 | 1318,24 | −0,09% | −2,67% |

**Decyzja.** Wycofaliśmy zmianę kafli w `384ecf91`. Przy 160 i 256
tokenach mediana B wzrosła w obu seriach. Dla każdej z pozostałych
długości kierunek zmiany zależał od serii.

SDPA skróciło łączną medianę przy wszystkich długościach. Przy 160 tokenach
C2 było wolniejsze niż A2. Różnice względem A w prawdopodobieństwach
sięgały 0,88 punktu procentowego przed kalibracją i 0,83 po niej.
Na innych modelach [SDPA dawało różne logity zależnie od pakowania](../metal-m2-max-tree/README.md).
W tym pomiarze sprawdziliśmy wyłącznie pojedyncze wejścia.
Pozostawiliśmy domyślną uwagę. Opcję można sprawdzić w pojedynczym
procesie przez `BASAL_ATT=sdpa`.

## Co i jak mierzyliśmy

MacBook Pro z M1 Pro i 32 GiB pamięci wspólnej, macOS 27.0.1 arm64,
Metal na urządzeniu 0, Rust 1.95.0 i Candle 0.11.0. Obie wersje powstały
w profilu release bez LTO i informacji debugowania. Jeden proces obsługiwał
jeden model. Użyliśmy jednej kolejności opcji, trybu `single` i domyślnego
adaptacyjnego planu. Nie uruchamialiśmy serwera.

Przy pomiarach czasu Bielika dla każdej długości `basal bench-requests` rozgrzewał model i mierzył pięć
odpowiedzi na identyczne pytanie o pierwsze słowo. W każdym przebiegu
długości rosły. W pierwszej serii kolejność procesów to A1, B1, B2, A2. Dla każdej wersji
połączyliśmy obie serie, po dziesięć czasów na długość. W tabelach podajemy
medianę w ms i zmianę czasu względem A. Procenty obliczamy przed
zaokrągleniem median. Czasy nie obejmują ładowania wag.
Długości uwzględniają szablon i opcje odpowiedzi. Wyniki dotyczą krótkich,
syntetycznych tekstów. Nie określają przepustowości serwera, czasu zimnego
startu, wydajności wielu pytań, pracy z mediami ani minimalnej ilości RAM.

### Referencje i zgodność

Do kontroli jakości służą osobne wejścia i wcześniejsze eksporty FP32 upstreamu
na CPU. Użyliśmy `basal export --upstream` i `basal compare`. Zestawienie
porównuje największe bezwzględne różnice logitów liter i prawdopodobieństw
opcji przed kalibracją i po niej. Sprawdziliśmy też, czy największe
prawdopodobieństwo osiąga 0,90. To próg pomocniczy, niezależny od progów
certyfikowanych modelu. Zgodność wyboru z referencją nie mierzy trafności
odpowiedzi względem etykiet.

- Dla Bielika użyliśmy 44 przykładów bench i pierwszych trzech żądań
  System One z `mini-wide` (cztery odczyty). Długości wynosiły 80–185 tokenów.
  Dla Omni z `omni-mini-cpu-1` pochodzi jedno żądanie System One z dwoma
  odczytami. Oba zestawy pochodzą z [wersji 3.0.5](../upstream-305-2026-12-12/README.md).
- Dla Omni 44 przykłady bench pochodzą z [pomiaru 3.0.7](../omni-307-rtx4060-2026-12-20/README.md).
  Referencja rozwijała wagi kolejnych warstw do FP32. Porównaliśmy wszystkie
  logity i skalibrowane prawdopodobieństwa z `bench/fp32-mini-stream.jsonl`.
  Surowe prawdopodobieństwa i temperatury pochodzą z tego samego pełnego
  eksportu. Skrypt `refs.py` łączy liczby z `mini-vectors.jsonl` ze wspólnymi
  wejściami `nano-wide`. Wszystkie 44 odtworzone rekordy, łącznie z promptami,
  tokenami i maskami, są równe oryginalnym rekordom Mini. Próby Omni łącznie
  obejmowały 87–192 tokeny.

| Model i wersja | Zestaw | Zgodne decyzje przed i po kalibracji | Maks. Δ logitu | Maks. Δp przed | Maks. Δp po |
|---|---|---:|---:|---:|---:|
| Omni A | bench | 44/44 | 0,152936 | 0,017964 | 0,016476 |
| Omni B | bench | 44/44 | 0,139977 | 0,009840 | 0,009049 |
| Omni A | System One | 2/2 | 0,042158 | 0,000056 | 0,000088 |
| Omni B | System One | 2/2 | 0,040792 | 0,000052 | 0,000087 |
| Bielik A i B | bench | 44/44 | 0,031952 | 0,015510 | 0,014649 |
| Bielik C | bench | 44/44 | 0,050526 | 0,024344 | 0,022997 |
| Bielik A i B | System One | 4/4 | 0,016466 | 0,000040 | 0,000082 |
| Bielik C | System One | 4/4 | 0,013581 | 0,000064 | 0,000079 |

Wszystkie tokenizacje były zgodne. Nie brakowało odczytów. W żadnym
porównaniu z FP32 nie zmieniła się strona progu 0,90. W Omni największa
różnica między A i B po kalibracji wyniosła 0,75 punktu procentowego.
W Bieliku temperatury pochodziły z `CALIBRATION.llamagraph.json`,
również w eksporcie referencyjnym. Referencja korzystała z adaptacji
Llamy w trybie eager i zgłaszała niedopasowanie certyfikacji do tego trybu.

## Zasoby i warunki zatrzymania

Pobieranie, kompilacje i procesy modeli były nadzorowane. Przed startem
wymagaliśmy zasilania sieciowego, normalnej presji pamięci, stabilnego
swapu i co najmniej 73 GiB na dysku. Przy ładowaniu modeli wymagaliśmy
łącznie 13 GiB wolnych stron i stron plikowych dla Bielika lub 12 GiB dla
Omni z tabelami odczytywanymi z pliku. To wskaźnik orientacyjny.
Po kompilacji odłożyliśmy start Bielika do powrotu rezerwy.

Próg zatrzymania pracującego procesu wynosił 60 GiB na dysku lub 3 GiB
rezerwy pamięci. Nadzór przerywał pracę także przy wzroście presji ponad 1,
wzroście swapu o 256 MiB, powtarzanych zapisach do swapu, ostrzeżeniach
termicznych lub odłączeniu zasilania. W próbach modeli presja wynosiła 1,
licznik zapisów do swapu nie wzrósł. Podczas pomiarów czasu Bielika
najwyższy RSS wyniósł 10 375,88 MiB, najmniejsza rezerwa 7,022 GiB,
a minimum wolnego dysku 77,399 GiB. Dla Omni podajemy zasoby przy eksportach.

## Wersje i pliki

A to `432cc5365b5e95c0a5e7cd7d8a1db2ca21b3b989`, B to
`45a1c9c959c15d25f32c2f06657a932fd9c4ff1b`. Zmiana Omni jest w
`f1d24000`. Wycofanie zmiany Bielika nie zmodyfikowało obliczeń Omni.

| Model | Rewizja | SHA-256 oryginalnego model.safetensors |
|---|---|---|
| Remek/basal-3.0-mini | `a05d0ba2b6da4ba370a0f95c9a51c2dcb8db3a5d` | `abcd47e157f8704aa8fe6bd84b28723d565073425099e4ff325ffe25a7e6b975` |
| Remek/basal-omni-2.0-mini | `b536a8ad60f8dde12560378b4f36042197387012` | `79e5e05f91e6ae539215df474b2e2ad7366b306d9379583abbc4bd47f22b8bff` |

Plik tekstowy Omni ma 14 926 114 988 bajtów i SHA-256
`a91840753a7291c7648066d895a878e9466e31fe5d96cbfea4a919a49ae81684`.

Aby odtworzyć plik pomiarowy, ustaw `ORIGINAL` na katalog oryginału
i `MODEL` na nowy, pusty katalog. Skopiuj tam oryginalną konfigurację,
kalibrację i tokenizer. Po rozpakowaniu danych pomiarowych i ustawieniu
`data` wykonaj poniższe polecenia. Nie zastępuj wag w oryginalnym katalogu.

```sh
python3 -I "$data/text-only.py" "$MODEL/model.safetensors" < "$ORIGINAL/model.safetensors"
shasum -a 256 "$MODEL/model.safetensors"
```

## Dane i odtworzenie

Po pobraniu z logowaniem i anonimowo potwierdziliśmy SHA-256 archiwum,
sumy wszystkich 18 plików i wynik ponownego uruchomienia `audit.py`.

- URI `hf://buckets/itsoltech/basal-rs/measurements/metal-mini-2026-12-21/09fe1a0794a09e98fb2162d81fb3a990ea19cdba25a1128679e2d1df7df933d0/measurement-data.tar.gz`
- SHA-256 `09fe1a0794a09e98fb2162d81fb3a990ea19cdba25a1128679e2d1df7df933d0`

W katalogu `reports/metal-mini-2026-12-21/` plik `gemm.json` zawiera 420
pomiarów doboru kafli. Katalog `inputs/` zawiera pytania do pomiaru czasu,
`latency/` czasy pojedynczych odpowiedzi w ms, `pairs/` wyniki A i B wraz
z referencją FP32 i agregatami porównania, a `edges/` wyniki na granicach
długości. Pliki `resources.json` i `summary.json` zawierają odpowiednio
statystyki zasobów i wyniki obliczeń z `audit.py`.

```sh
set -eu
key=metal-mini-2026-12-21
sha=09fe1a0794a09e98fb2162d81fb3a990ea19cdba25a1128679e2d1df7df933d0
cd "$(mktemp -d)"
hf buckets cp "hf://buckets/itsoltech/basal-rs/measurements/$key/$sha/measurement-data.tar.gz" data.tar.gz
echo "$sha  data.tar.gz" | shasum -a 256 -c -
tar -xzf data.tar.gz
shasum -a 256 -c SHA256SUMS
data=$PWD/reports/$key
python3 -I "$data/audit.py" "$data" > result.json
cmp result.json "$data/summary.json"
```

### Powtórzenie na Macu

Zbuduj każdą wskazaną wersję w oddzielnym katalogu. Zapisz bezwzględne
ścieżki do binarek jako `A` i `B`. Pomiar samych mnożeń wykonaj na A.

```sh
export CARGO_INCREMENTAL=0 CARGO_PROFILE_RELEASE_DEBUG=0 CARGO_PROFILE_RELEASE_LTO=false
nice -n 15 cargo build --locked --release -p basal-cli --bin basal -j2
```

```sh
nice -n 15 "$A" gemm-tune --dtype f16 --m 64 --m 128 --m 160 --m 256 --m 512 --reps 12
```

Pobierz referencje z [archiwum 3.0.5](../upstream-305-2026-12-12/README.md)
o SHA-256 `33b934090a4babe71d231d97f4c21cbee1b77a4d67f70a7c29c716d15afd9ab9`.
Po sprawdzeniu sum ustaw `refs` na rozpakowany katalog
`reports/upstream-305-2026-12-12/refs`, a `data` na katalog tego pomiaru
z poprzedniego bloku. Dla Bielika ustaw `MODEL` na oryginalny katalog wag i konfiguracji.
Dla Omni użyj katalogu z plikiem tekstowym utworzonym przez `text-only.py`
i oryginalnymi plikami pomocniczymi.
Ustaw `variant=bielik` lub `variant=omni` i uruchom poniższe polecenia
pod nadzorem zasobów. Skrypty wypisują skompresowane wyniki liczbowe.

```sh
set -eu
: "${data:?}" "${refs:?}" "${A:?}" "${B:?}" "${MODEL:?}" "${variant:?}"
unset BASAL_HOST_TIMING BASAL_ATT BASAL_ATT_SG
export RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
d=$(mktemp -d)
case "$variant" in
  bielik) model=bielik; set -- --dtype auto ;;
  omni) model=omni; set -- --dtype auto --table-offload on ;;
  *) exit 1 ;;
esac
mkdir "$d/refs" "$d/edges"
python3 -I "$data/refs.py" "$refs" "$data/mini-vectors.jsonl" "$d/refs"
ref=$d/refs/$model
for run in A B
do
  engine=$A
  label=${variant}A
  if [ "$run" = B ]; then engine=$B; label=$variant; fi
  nice -n 15 "$engine" export --model "$MODEL" --orders 1 --batching single \
    --upstream --inputs "$ref" --out "$d/$run" "$@"
  "$engine" compare --a "$ref" --b "$d/$run" --out "$d/$run.json"
  python3 -I "$data/numeric.py" "$label" "$d/$run" "$d/$run.json"
done
if [ "$variant" = bielik ]; then
  input=$data/inputs/$model.jsonl
  : > "$d/edges/bench.jsonl"
  python3 -I "$data/edges.py" "$variant" "$input" > "$d/edges/systemone.jsonl"
  for run in A1 B1 B2 A2
  do
    case "$run" in
      A*) engine=$A ;;
      B*) engine=$B ;;
    esac
    nice -n 15 "$engine" bench-requests --model "$MODEL" --orders 1 --batching single \
      --reps 5 --requests "$input" --out "$d/$run.json" "$@"
  done
  python3 -I "$data/latency.py" "$variant" "$d/A1.json" "$d/B1.json" "$d/B2.json" "$d/A2.json"
  for run in A B
  do
    engine=$A
    if [ "$run" = B ]; then engine=$B; fi
    nice -n 15 "$engine" export --model "$MODEL" --orders 1 --batching single \
      --inputs "$d/edges" --out "$d/edge-$run" "$@"
  done
  python3 -I "$data/edges.py" "$variant" "$d/edge-A" "$d/edge-B"
fi
```

Po pierwszej serii Bielika w tej samej powłoce wykonaj dodatkowy eksport
i drugą serię. W `latency/bielikRepeat.json` zapisaliśmy A i B z tej serii.
W `latency/bielikC.json` etykiety B1 i B2 oznaczają C1 i C2.
Plik `sdpa.json` zawiera liczby z porównania C z FP32.

```sh
[ "$variant" = bielik ] || exit 1
second=$(mktemp -d)
BASAL_ATT=sdpa nice -n 15 "$A" export --model "$MODEL" --orders 1 --batching single \
  --dtype auto --upstream --inputs "$ref" --out "$second/C"
"$A" compare --a "$ref" --b "$second/C" --out "$second/C.json"
python3 -I "$data/numeric.py" bielikC "$second/C" "$second/C.json"
for run in A1 B1 C1 C2 B2 A2
do
  (
    case "$run" in
      A*) engine=$A ;;
      B*) engine=$B ;;
      C*) engine=$A; export BASAL_ATT=sdpa ;;
    esac
    nice -n 15 "$engine" bench-requests --model "$MODEL" --orders 1 --batching single \
      --dtype auto --reps 5 --requests "$input" --out "$second/$run.json"
  )
done
python3 -I "$data/latency.py" bielikRepeat "$second/A1.json" "$second/B1.json" \
  "$second/B2.json" "$second/A2.json"
python3 -I "$data/latency.py" bielikC "$second/A1.json" "$second/C1.json" \
  "$second/C2.json" "$second/A2.json"
```
