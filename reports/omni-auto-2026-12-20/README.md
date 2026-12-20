# Automatyczny profil Omni na Ada i dokumenty do 131 072 tokenów

20 grudnia 2026 r. Sprawdziliśmy [automatyczny dobór ustawień](../../docs/EDGE.md#profil-dla-długich-dokumentów) dla tekstowych modeli Omni 2.0 Nano i Mini. Na RTX 4060 z 8 GB pamięci Mini w v4 odpowiedział po **83,49 s** na żądanie z 131 072 tokenami. Poprzedni v3 zwrócił HTTP 503 z powodu braku pamięci CUDA. Na RTX 6000 Ada z 48 GB domyślne Mini BF16 odpowiedziało po **29,76 s**.

## Czas odpowiedzi HTTP

Wartości w sekundach. Zmiana oznacza skrócenie czasu względem v3 przy tym samym formacie wag. Każda komórka to jedna obserwacja. Mini BF16 na większej karcie ma osobny wiersz, bo dla v3 mierzyliśmy Mini wyłącznie w W8A16.

| GPU | Model i wagi | 65 536 v3 | 65 536 v4 | Krócej | 131 072 v3 | 131 072 v4 | Krócej |
|---|---|---:|---:|---:|---:|---:|---:|
| RTX 4060 | Nano BF16 | 17,875 | 13,320 | 25,5% | 63,274 | 41,675 | 34,1% |
| RTX 4060 | Mini W8A16 | 36,164 | 28,577 | 21,0% | 503 | 83,491 | — |
| RTX 6000 Ada | Nano BF16 | 6,317 | 5,076 | 19,6% | 21,942 | 15,087 | 31,2% |
| RTX 6000 Ada | Mini BF16 | — | 10,003 | — | — | 29,760 | — |
| RTX 6000 Ada | Mini W8A16, jawnie | 16,240 | 10,216 | 37,1% | 82,933 | 29,807 | 64,1% |

Na RTX 6000 Ada referencyjny Basal 3.0.7 Remka Kinasa w trybie eager FP32 potrzebował 10,194 i 32,176 s dla Nano oraz 24,403 i 68,390 s dla Mini. To odniesienie numeryczne. Szybkich trybów upstreamu przy tych długościach nie mierzyliśmy. [Poprzednie porównanie](../omni-documents-2026-12-20/README.md) obejmuje długości do 32 768 tokenów, w tym regresje względem upstreamu przy 256 tokenach na RTX 4060.

### Pozostałe długości

Czasy v4 w milisekundach, zaokrąglone do pełnych ms. Na RTX 6000 Ada ostatnia kolumna pokazuje dodatkową próbę Mini z `--mode int8`. Przy 32 768 i 32 769 tokenach teksty i położenie polecenia są różne.

| Tokeny | 4060 Nano | 4060 Mini | 6000 Nano | 6000 Mini | 6000 Mini W8A16 |
|---:|---:|---:|---:|---:|---:|
| 91 | 30 | 56 | 13 | 23 | 25 |
| 256 | 68 | 95 | 17 | 29 | 33 |
| 4097 | 448 | 1101 | 256 | 391 | 397 |
| 6145 | 612 | 1610 | 324 | 568 | 542 |
| 32 768 | 5510 | 12 163 | 2472 | 4634 | 4742 |
| 32 769 | 5560 | 12 191 | 2299 | 4765 | 4742 |
| 34 817 | 5870 | 12 852 | 2327 | 5061 | 5024 |
| 49 152 | 8873 | 19 487 | 3466 | 7079 | 7330 |

Nie każdy czas spadł. Na RTX 4060 przy 4097 tokenach Nano zmienił się z 442 do 448 ms, a Mini z 1085 do 1101 ms. Przy 6145 tokenach na większej karcie Nano zmienił się z 314 do 324 ms. Pojedyncze odczyty bez serii powtórzeń nie pozwalają ocenić stabilności takich różnic.

## Co się zmieniło

Na jednej karcie CUDA Ada (SM89) dla zgodnej konfiguracji tekstowej wystarczy nazwa modelu. Nano korzysta z BF16. Mini do 10 GiB włącznie wybiera W8A16 i odpowiednią kalibrację, a na większej karcie gęste BF16. W obu przypadkach tabele są na hoście. Serwer bierze pod uwagę całkowitą pojemność. Jawna precyzja, wariant wag, wskazanie tabel lub własna kalibracja mogą zmienić wybór. Granicę sprawdziliśmy na kartach 8 i 48 GB. Innych pojemności i architektur tu nie badaliśmy.

Wersja `omni-last-token.v4` zastępuje v1–v3. Zachowuje uwagę dwukierunkową do 4096 tokenów i przyczynową w dłuższych dokumentach. Dla globalnych warstw silnik rezerwuje bufor K/V na dokument i dopisuje fragmenty po maksymalnie 2048 pozycji. Powyżej 32 768 kluczy w danym fragmencie cuBLAS czyta K i V bezpośrednio z bufora BF16. Softmax jest liczony w FP32. Przed mnożeniem przez V prawdopodobieństwa są zaokrąglane do BF16, a akumulacja i wynik iloczynu pozostają FP32. Ta zmiana obejmuje również odczyt jednej pozycji. Nowa sygnatura wymaga ponownego dopasowania reguł i kontroli progów na danych aplikacji.

Sam bufor K/V z obliczeniami v3 na RTX 4060 dał dla Nano 17,927 i 63,460 s, a dla Mini 35,907 s i ponownie HTTP 503. Nie wykazał wyraźnego zysku czasowego. Dla 13/13 wspólnych udanych odpowiedzi zachował bity zapisanego prawdopodobieństwa klasy kalendarza i pewności oraz wybór klasy. Pomiędzy v3 i v4 przy niezmienionym formacie wag uzyskaliśmy taką zgodność w **20/20** porównań do 32 768 tokenów włącznie. Sprawdzamy liczby po odczytaniu JSON z HTTP, bez wglądu w wewnętrzne tensory.

## Jakość decyzji

Dla pięciu wejść powyżej 32 768 tokenów w pięciu konfiguracjach uzyskaliśmy **25/25** zgodnych z FP32 wyborów i **25/25** zgodnych kwalifikacji według `confidence >= 0.90`. Z etykietami zgadzały się **23/25** odpowiedzi. Nano na obu kartach i Nano FP32 błędnie wybrały kalendarz przy 32 769 tokenach. Na dwóch najdłuższych raportach wszystkie warianty wybrały poprawną klasę.

| GPU | Model | Trafienia powyżej 32 768 | Średnia bezwzględna różnica p względem FP32, p.p. | Maksimum, p.p. |
|---|---|---:|---:|---:|
| RTX 4060 | Nano | 4/5 | 0,340 | 0,704 |
| RTX 4060 | Mini W8A16 | 5/5 | 0,141 | 0,370 |
| RTX 6000 Ada | Nano | 4/5 | 0,607 | 2,018 |
| RTX 6000 Ada | Mini BF16 | 5/5 | 0,105 | 0,222 |
| RTX 6000 Ada | Mini W8A16 | 5/5 | 0,218 | 0,538 |

Łącznie to **10 różnych wejść**, każde powtórzone w pięciu konfiguracjach. Z FP32 zgadzało się 50/50 wyborów i 48/50 kwalifikacji. Z etykietami zgadzało się 45/50 odpowiedzi. Przy krótkim poleceniu z indeksu 3 Mini błędnie wybrał kalendarz we wszystkich trybach. FP32 miał 89,76% pewności, Mini BF16 na większej karcie 89,66%, a W8A16 odpowiednio 90,21% na RTX 4060 i 90,09% na RTX 6000 Ada. Obie rozbieżności przy progu występowały już w W8A16 v3. Automatyzacja oparta tylko na takim progu zaakceptowałaby błędny wynik. W pomiarze nie włączaliśmy `recheck`.

## Pamięć i nieudane próby

Najwyższe próbki zajętości całej karty w MiB. Próbkowanie co 100 ms obejmuje rozgrzewkę i ruch HTTP. Serie mają różne długości, a chwilowe szczyty mogą wypadać między odczytami. Szacunek pamięci w planerze pozostaje zachowawczy.

| GPU | Model | v3 | Sam bufor K/V | v4 |
|---|---|---:|---:|---:|
| RTX 4060 | Nano | 5990 | 5798 | 6278 |
| RTX 4060 | Mini W8A16 | 7846 (503) | 7878 (503) | 7654 |
| RTX 6000 Ada | Nano | 6440 | — | 6760 |
| RTX 6000 Ada | Mini BF16 | — | — | 11 624 |
| RTX 6000 Ada | Mini W8A16 | 9320 | — | 8424 |

U Nano zaobserwowany szczyt całej serii v4 wzrósł względem v3 na obu kartach. Dla Mini na RTX 4060 w tabeli podajemy osobne próby przy 131 072 tokenach dla v3 i v4. Pierwsza seria v3 zakończyła się sygnałem po indeksie 8. Ponowienie indeksu 9 w nowym procesie dało błąd `CUDA_ERROR_OUT_OF_MEMORY` po 61,58 s, a wariant z samym buforem po 49,58 s. Czasy błędów nie są czasami odpowiedzi modelu.

Pierwsza seria v4 Mini na RTX 4060 zbiegła się z innym obciążeniem GPU. Ostatnie sześć żądań zwróciło 503. Wyłączyliśmy tę serię z porównań. Podczas kolejnego przebiegu dwie próbki procesów wskazywały dodatkowe obciążenie przy 131 072 tokenach. Wynik wyniósł 83,480 s, a szczyt całej serii 7803 MiB. W tabelach dla tej długości użyliśmy powtórzenia w osobnym procesie bez innego wykrytego zadania GPU. Czas wyniósł 83,491 s. Wybór, prawdopodobieństwo i pewność były identyczne. Na karcie 8 GB pozostaje mały zapas na inne procesy.

## Środowisko i metoda

Użyliśmy [tego samego sprzętu i wersji modeli co w badaniu v3](../omni-documents-2026-12-20/README.md#modele-i-sprzęt). Obie karty to SM89 na Linuksie x86_64. Sterowniki to odpowiednio 615.78.08 i 580.159.03. [Basal 3.0.7 Remka Kinasa](https://github.com/rkinas/basal/tree/f871378959c4dbe8c72fdc4af035fcb4ed73fafc) dostarcza serwer odniesienia, mechanizm przeniesienia tabel na host i wariant W8A16. FP32 zmierzyliśmy na RTX 6000 Ada z PyTorch 2.11.0+cu130. Rewizje wag to [Nano](https://huggingface.co/Remek/basal-omni-2.0-nano/tree/bac6fe4106361459088a42e6038106f6993b9802) i [Mini](https://huggingface.co/Remek/basal-omni-2.0-mini/tree/b536a8ad60f8dde12560378b4f36042197387012).

| Wariant Rust, CUDA 12.9.1 SM89 | Commit | SHA-256 binarki po `strip` |
|---|---|---|
| v3 | [49c4201b](https://github.com/itsoltech/basal-rs/tree/49c4201bfaec87ec94bc3e82987023d7de4719f5) | `85923c97b2495fc6943dbf798d6de30dab940941780fac7e95f3f6c4e8c35599` |
| v3 z automatycznym wyborem i buforem | [39bd59e9](https://github.com/itsoltech/basal-rs/tree/39bd59e9411eb47f4fd8cc5158af6dfea452be77) | `2ea9c9836fce0e9960b368264bd4b38f9f5499f7b7de86ff27c0e4468cdcb6d7` |
| v4 | [831fecd7](https://github.com/itsoltech/basal-rs/tree/831fecd73c96d5d1cc08dda49ff11cc1cf4999e4) | `a137ff0739d6089797b91b50387d409770ae12b59154ef5ab8764b9f6ecb3420` |

Późniejsze poprawki w PR dotyczą diagnostyki i kontroli kompilatora. Powyższe liczby odnoszą się do wskazanych binarek.

- Klient wysyłał kolejno żądania do `/v1/basal` z jednym pytaniem o kalendarz i jednym porządkiem opcji. Trzy żądania na rozgrzewkę pomijamy. Czas obejmuje wysłanie żądania i odbiór całej odpowiedzi, bez zestawienia połączenia i dekodowania JSON. Nie mierzyliśmy równoległości.
- Indeks 3 to trudny krótki przykład z [MASSIVE PL](../../examples/optimize-massive-pl/README.md). Indeksy 4–9 to raporty syntetyczne o długości 256, 4097, 6145, 32 768, 65 536 i 131 072 tokenów. Polecenie dotyczące kalendarza lub e-maila występuje kolejno na początku, w środku lub na końcu. Długość zawiera pytanie i opcje.
- Indeksy 10–12 mają 32 769, 34 817 i 49 152 tokeny. Po powtarzanych wpisach występuje polecenie z MASSIVE PL. Dwa pierwsze kończą się fragmentem jednotokenowym. Jeden tekst na długość nie wystarcza do oceny odporności na miejsce polecenia ani uogólnienia jakości na rzeczywiste dokumenty.
- Z `/v1/models` sprawdziliśmy wariant, tożsamość modelu, kalibrację i limit. Audyt porównuje klasy, kwalifikację do automatyzacji i prawdopodobieństwo klasy `calendar`. Statusy błędów pozostają w archiwum.

## Archiwum i odtwarzanie

- URI `hf://buckets/itsoltech/basal-rs/measurements/omni-auto-2026-12-20/1882bfe2ca05c5e9c9a9a85e37f7a255634712072e9a937505fb8b839c194119/measurement-data.tar.gz`
- SHA-256 `1882bfe2ca05c5e9c9a9a85e37f7a255634712072e9a937505fb8b839c194119`

Pobrania z logowaniem i anonimowe potwierdziły SHA-256 archiwum oraz 64/64 sum plików. W obu kopiach powtórzyliśmy audyt. Generator odtworzył wejścia bajt w bajt.

W `reports/omni-auto-2026-12-20/` znajdują się `generate.py`, `indices.json`, `mapping.json` z etykietami, `extended.py`, `audit.py` i `summary.json`. Katalogi `4060/` i `ada/` zawierają warianty z przedrostkami `nano-` i `mini-`. W każdym jest `trace.jsonl` z odpowiedziami bez treści żądań, `identity.json` z wybranymi metadanymi i `samples.gpu` z próbkami zajętości pamięci w MiB, wykorzystania GPU w procentach, zegarów SM i pamięci w MHz, temperatury w °C oraz limitu mocy w W.

| Końcówka | Wariant i indeksy |
|---|---|
| `old` | v3, 3–9. Dla Mini na RTX 4060 zachowano 3–8 |
| `retry` | Mini v3 na RTX 4060, 9 |
| `kv` | Sam bufor na RTX 4060, 3–9 |
| `full` | v4, automatyczny wybór, 3–12 |
| `repeat` | Mini v4 na RTX 4060, 9 |
| `int8` | Mini v4 na RTX 6000 Ada z `--mode int8`, 3–12 |
| `fp`, `focus` | FP32 na RTX 6000 Ada, odpowiednio 3–9 i 10–12 |
| `contended` | Wyłączony przebieg Mini v4 na RTX 4060, 3–12 |

Pliki `4060/mini-{retry,kv}/failures.json` zawierają przyczynę 503 z logu CUDA. W `4060/mini-{full,repeat}/occupancy.json` zapisaliśmy mniej więcej co sekundę dwie liczby procesów GPU, najpierw badanej binarki, potem pozostałych. Pierwszy zapis obejmuje kolejno Mini i Nano, drugi tylko powtórzenie Mini.

### Sprawdzenie danych i przygotowanie wejść

W katalogu głównym repozytorium z Pythonem 3.11+, `tokenizers==0.23.3` i narzędziem `hf` ustaw `NANO` i `MINI` na katalogi modeli z podanych rewizji.

```sh
set -eu
name=omni-auto-2026-12-20
sha=1882bfe2ca05c5e9c9a9a85e37f7a255634712072e9a937505fb8b839c194119
mkdir -p .cache/measurement-artifacts
work=$(mktemp -d "$PWD/.cache/measurement-artifacts/$name-XXXXXX")
hf buckets cp "hf://buckets/itsoltech/basal-rs/measurements/$name/$sha/measurement-data.tar.gz" "$work/data.tar.gz"
echo "$sha  $work/data.tar.gz" | sha256sum -c -
tar -xzf "$work/data.tar.gz" -C "$work"
(cd "$work" && sha256sum -c SHA256SUMS)
d="$work/reports/$name"
python3 "$d/audit.py" "$d" > "$work/summary.json"
cmp "$work/summary.json" "$d/summary.json"
(cd examples/optimize-massive-pl && sha256sum -c SHA256SUMS)
python3 "$d/generate.py" "$NANO/tokenizer.json" "$work/large.jsonl"
echo "8d52aad68e6a19a93487a68881cfd8814fbc7ea301479305418575a8186395a5  $work/large.jsonl" | sha256sum -c -
```

### Ruch HTTP

Dla każdej rewizji Rust w odpowiednim checkoutcie z CUDA 12.9.1 i SM89 użyj `cargo build --locked --release --features basal-cli/cuda -p basal-cli`. Ustaw `BASAL_GIT_SHA` na pełny SHA commita przy kompilacji. Uruchom odpowiednią binarkę z katalogu `target/release` jako `basal`. Użyj [ustawień środowiska i wątków](../omni-307-rtx4060-2026-12-20/README.md#powtórzenie-ruchu). Wybierz jedno polecenie dla każdego przebiegu, za każdym razem w nowym procesie. Dla FP32 powtórz polecenie także z katalogiem i nazwą Mini.

```sh
# full, repeat lub kv
basal serve --model "$NANO" --orders 1 --strict-calibration --addr 127.0.0.1:19647
basal serve --model "$MINI" --orders 1 --strict-calibration --addr 127.0.0.1:19647
# int8
basal serve --model "$MINI" --orders 1 --mode int8 --strict-calibration --addr 127.0.0.1:19647
# old i retry, wyłącznie w 49c4201b
basal serve --model "$NANO" --orders 1 --dtype bf16 --table-offload on \
  --omni-document --strict-calibration --addr 127.0.0.1:19647
basal serve --model "$MINI" --orders 1 --mode int8 --table-offload on \
  --omni-document --strict-calibration --addr 127.0.0.1:19647
# fp i focus
python3 -m basal.server --model "$NANO" --name "${NANO##*/}" --orders 1 --device cuda --mode eager \
  --dtype float32 --eager-forward basal --table-offload on --deterministic \
  --context-overflow refuse --host 127.0.0.1 --port 19647
```

W drugiej powłoce z ustawionymi `d` i `work` uruchom klienta, zmieniając `run` na nazwę wariantu. Klient odtwarza planowany zakres `old` w całości. Zakłóconej próby nie trzeba powtarzać.

```sh
run=nano-full
client=extended.py
export PORT=19647 LOOPBACK=127.0.0.1
trial=$(mktemp -d "$work/$run-XXXXXX")
curl -fsS "http://$LOOPBACK:$PORT/v1/models" > "$trial/models.json"
nvidia-smi --query-gpu=memory.used,utilization.gpu,clocks.sm,clocks.mem,temperature.gpu,power.limit \
  --format=csv,noheader,nounits -i 0 -lms 100 > "$trial/samples.gpu" &
sampler=$!
trap 'kill "$sampler" 2>/dev/null || true' EXIT
(cd "$work" && python3 "$d/$client" "$run" "$trial/trace.jsonl")
kill "$sampler"
wait "$sampler" || true
trap - EXIT
```
