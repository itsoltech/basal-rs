# Omni 2.0 na RTX 4060 8 GB z Basalem 3.0.7 i basal-rs

**20 grudnia 2026 · MASSIVE PL · 1263 polskie polecenia · jeden porządek opcji**

Przy czterech równoczesnych klientach największą przewagę basal-rs nad odpowiadającym mu wariantem upstream miał **Nano BF16 z tabelami na hoście**. Osiągnął 51,38 wobec 42,71 żądania/s (+20,3%), przy szczycie 3834 wobec 5742 MiB (−33,2%). Miał też niższe p99 w obu przebiegach. Wybrał inną odpowiedź w 5 przypadkach i zakwalifikował 3 dodatkowe sprawy do automatyzacji przy progu 90%.

**Mini W8A16** w Rust zużył o 2142 MiB mniej VRAM (−31,3%) i obsłużył o 6,7% więcej żądań/s przy czterech klientach. P99 wzrosło, a przy jednym kliencie przepustowość spadła o 12,0%. W jednym przypadku zmieniła się odpowiedź. Mimo tej samej liczby automatycznych decyzji dwa przypadki zmieniły kwalifikację w przeciwnych kierunkach.

**Nano Q8 przez Edge** dał te same wybory i kwalifikacje przy 90% w obu serwerach. Przy czterech klientach basal-rs obsłużył o 17,2% mniej żądań/s, za to p99 wyniosło 76–79 ms wobec 108–109 ms. Oba serwery zajęły do 3122 MiB. W obu serwerach Nano Q8 obsłużył najwięcej żądań na sekundę spośród trzech mierzonych wariantów.

Przy wyborze serwera do tej klasy zadań warto najpierw ustalić wymagania dotyczące p99, pamięci i liczby równoczesnych klientów. Jeśli ważna jest zgodność pojedynczych decyzji z upstream, na tej próbie najlepiej wypada Nano Q8. Przed zmianą trybu produkcyjnego należy powtórzyć analizę przypadków przy własnym progu.

## Wyniki HTTP

Wartości rozdzielone ukośnikiem to kolejne przebiegi C4a i C4b. W tabelach opóźnień podajemy czas po stronie klienta w milisekundach. Pamięć obejmuje wszystkie fazy pomiaru jednego serwera.

| Model | Serwer | C1 żąd./s | C4 żąd./s razem | C4 żąd./s osobno | Maks. VRAM [MiB] | Maks. temp. [°C] | SM / pamięć [MHz] |
|---|---|---:|---:|---:|---:|---:|---:|
| Mini W8A16 | upstream | 13,15 | 15,54 | 15,55 / 15,52 | 6840 | 73 | 2775 / 8251 |
| Mini W8A16 | basal-rs | 11,57 | 16,59 | 16,44 / 16,73 | 4698 | 76 | 2760 / 8251 |
| Nano Q8 | upstream | 41,86 | 67,21 | 66,73 / 67,70 | 3122 | 72 | 2775 / 8251 |
| Nano Q8 | basal-rs | 42,07 | 55,68 | 55,48 / 55,88 | 3122 | 72 | 2775 / 8251 |
| Nano BF16 | upstream | 32,00 | 42,71 | 42,73 / 42,69 | 5742 | 71 | 2775 / 8251 |
| Nano BF16 | basal-rs | 36,37 | 51,38 | 51,02 / 51,75 | 3834 | 72 | 2745 / 8251 |

Zegary to mediany z próbek o użyciu GPU powyżej 50%.

| Model | Serwer | C1 p50 | C1 p95 | C1 p99 | C4 p50 | C4 p95 | C4 p99 |
|---|---|---:|---:|---:|---:|---:|---:|
| Mini W8A16 | upstream | 75,86 | 77,01 | 77,79 | 256,96 / 257,38 | 258,23 / 258,78 | 258,84 / 259,54 |
| Mini W8A16 | basal-rs | 85,43 | 92,19 | 102,53 | 236,25 / 232,62 | 271,38 / 264,37 | 284,90 / 268,84 |
| Nano Q8 | upstream | 23,68 | 24,64 | 25,17 | 57,01 / 57,02 | 106,36 / 89,25 | 108,59 / 107,86 |
| Nano Q8 | basal-rs | 22,89 | 28,18 | 31,54 | 74,30 / 74,16 | 78,06 / 75,18 | 79,32 / 75,99 |
| Nano BF16 | upstream | 30,97 | 32,22 | 33,02 | 93,42 / 93,52 | 93,99 / 94,09 | 94,36 / 94,43 |
| Nano BF16 | basal-rs | 27,20 | 29,55 | 31,55 | 75,38 / 74,34 | 90,25 / 87,89 | 91,52 / 89,01 |

## Decyzje na 1263 różnych poleceniach

Tabele przedstawiają pierwszy pełny przebieg C4a. Liczba automatycznych obejmuje również decyzje niezgodne z etykietami. Zmiany liczymy w kierunku upstream → basal-rs. Różnice dotyczą prawdopodobieństwa opcji „Kalendarz” w punktach procentowych.

| Model | Serwer | Poprawne | Automatyczne | Błędne wśród automatycznych |
|---|---|---:|---:|---:|
| Mini W8A16 | upstream | 1107 | 1050 | 59 |
| Mini W8A16 | basal-rs | 1106 | 1050 | 59 |
| Nano Q8 | upstream | 1127 | 988 | 61 |
| Nano Q8 | basal-rs | 1127 | 988 | 61 |
| Nano BF16 | upstream | 1128 | 982 | 62 |
| Nano BF16 | basal-rs | 1129 | 985 | 62 |

| Model | Zgodne wybory | Ręczna → auto | Auto → ręczna | Średnia różnica bezwzględna [p.p.] | P95 [p.p.] | Maks. [p.p.] |
|---|---:|---:|---:|---:|---:|---:|
| Mini W8A16 | 1262 | 1 | 1 | 0,111394 | 0,562406 | 1,912045 |
| Nano Q8 | 1263 | 0 | 0 | 0,000024 | 0,000113 | 0,000243 |
| Nano BF16 | 1258 | 3 | 0 | 0,194431 | 0,965196 | 2,642372 |

Tabela różnic dotyczy C4a. C4b dało te same wybory i kwalifikacje we wszystkich sześciu wariantach. W Nano BF16 upstream cztery prawdopodobieństwa opcji kalendarza zmieniły się między powtórzeniami, najwyżej o 0,428 p.p. Średnia różnica między serwerami w C4b wyniosła tam 0,194441 p.p. Pozostałe pięć wariantów powtórzyło wszystkie wartości tej opcji. Na pierwszych 256 poleceniach w C1 każdy z trzech wariantów Rust był zgodny z odpowiadającym mu upstream co do wyboru i kwalifikacji przy 90%.

Wszystkie 16 692 mierzone żądania zakończyły się odpowiedzią HTTP 200 z jedną decyzją. Każda para serwerów zgłosiła dla danego polecenia tę samą liczbę tokenów wejścia (75–114). Sprawdziliśmy zgodność identyfikatorów wag, sum kalibracji oraz temperatur. Liczby zmian wyboru i kwalifikacji w obu przebiegach C4 potwierdziło również polecenie [`basal migration`](../../docs/MIGRATION.md) dla par rozkładów binarnych.

### Co zmieniłoby się w aplikacji

Poniżej wszystkie rozbieżności z C4. Numer to indeks od zera w `holdout.jsonl`. Podajemy wybraną opcję i jej pewność procentową. K oznacza kalendarz, I inny temat. Ostatnie dwie kolumny pozwalają odróżnić zgodność z referencją numeryczną od trafności na zbiorze. Dla wskazanych indeksów osobno uruchomiliśmy CPU FP32 z bazową kalibracją modelu. Pliki `selected-mini.jsonl` i `selected-nano.jsonl` w archiwum dotyczą tylko tych przypadków, wybranych po pomiarze.

| Model | Indeks | Różnica | Upstream | basal-rs | FP32 | Etykieta |
|---|---:|---|---:|---:|---:|---:|
| Mini W8A16 | 313 | ręczna → auto | I 89,991% | I 90,129% | I 89,820% | I |
| Mini W8A16 | 377 | wybór | I 50,130% | K 50,318% | K 50,628% | I |
| Mini W8A16 | 405 | auto → ręczna | I 90,091% | I 89,853% | I 89,784% | I |
| Nano BF16 | 137 | wybór | K 50,556% | I 50,062% | I 50,271% | I |
| Nano BF16 | 177 | wybór | K 50,653% | I 50,457% | K 50,522% | I |
| Nano BF16 | 236 | ręczna → auto | I 89,995% | I 90,459% | I 90,684% | I |
| Nano BF16 | 517 | ręczna → auto | I 89,791% | I 90,470% | I 90,159% | I |
| Nano BF16 | 611 | wybór | I 50,107% | K 50,031% | I 50,034% | I |
| Nano BF16 | 769 | ręczna → auto | I 89,893% | I 90,201% | I 89,950% | I |
| Nano BF16 | 1094 | wybór | K 51,449% | I 50,111% | I 50,094% | I |
| Nano BF16 | 1250 | wybór | I 52,179% | K 50,463% | I 50,583% | I |

Wszystkie zmienione wybory pozostały poniżej progu 90%. W Mini indeks 377 pokazuje, że zgodność z FP32 nie przesądza o trafności. Dla 313 i 405 zmienia się kwalifikacja poprawnej odpowiedzi. W Nano BF16 trzy dodatkowo zautomatyzowane odpowiedzi są poprawne według etykiet. Wyniki nie uzasadniają globalnej zmiany progu.

## Co mierzymy

Porównujemy serwery HTTP na jednej fizycznej karcie. Mierzymy koszt całego żądania, łącznie z przygotowaniem promptu, kolejką, obliczeniami, odczytem i komunikacją lokalną. Nie da się z tych liczb wyodrębnić czasu pojedynczego kernela.

- [Basal 3.0.7 Remka Kinasa](https://github.com/rkinas/basal/tree/f871378959c4dbe8c72fdc4af035fcb4ed73fafc) w Pythonie 3.12.15 z PyTorch 2.11.0+cu128, Triton 3.6.0 i Transformers 5.17.0. Uruchomienie przez `python -m basal.server`.
- [basal-rs 632183f5](https://github.com/itsoltech/basal-rs/commit/632183f560524a457c1b078171f7731707fd0da7), kompilacja release z `basal-cli/cuda`, CUDA 12.9.1 i SM89. Uruchomienie przez `basal serve`. Oba serwery pracowały kolejno, z własnymi domyślnymi ustawieniami grupowania żądań. Nie stroiliśmy ich pod ten korpus.
- Linux x86_64, GeForce RTX 4060, 8188 MiB dostępne według sterownika 615.78.08, limit mocy 115 W. Karta przed pomiarem była wolna. Pomiar obejmuje całą kartę. Brak wiarygodnego licznika energii na tej maszynie.
- [Omni 2.0 Nano](https://huggingface.co/Remek/basal-omni-2.0-nano/tree/bac6fe4106361459088a42e6038106f6993b9802) i [Mini](https://huggingface.co/Remek/basal-omni-2.0-mini/tree/b536a8ad60f8dde12560378b4f36042197387012) z tych samych lokalnych plików po obu stronach. Dla [Nano Q8](https://huggingface.co/Remek/basal-omni-2.0-nano-GGUF/tree/8d4cb3812177c5e71c6cb2f3345c378b5f7b3997) oba serwery używają tej samej biblioteki basal-edge 0.1.0 z modułem CUDA. To funkcja upstream. Rust integruje bibliotekę i realizuje własny odczyt. W przypadku safetensors Rust korzysta z własnej ścieżki CUDA i odczytuje potrzebne wiersze z pliku przez pamięć podręczną systemu.

### Ruch HTTP

Źródłem jest [zestaw MASSIVE PL](../../examples/optimize-massive-pl/README.md) z tego repozytorium. MASSIVE 1.1, FitzGerald i in., [publikacja](https://arxiv.org/abs/2204.08582), [CC BY 4.0](../../examples/optimize-massive-pl/LICENSE). Używamy istniejącego podziału, polskich poleceń i binarnego pytania o kalendarz. Etykiety pozostają po stronie klienta. Każde żądanie zawiera jeden dokument i jedno pytanie `choice`. Próg 0,90 oznacza tu symulację automatyzacji na podstawie `confidence >= 0.90`, bez reguł i dodatkowych odmów.

Każdy serwer uruchamiamy raz. Klient Python korzysta z HTTP/1.1 przez interfejs lokalny i wysyła `POST /v1/basal`. Jeden wątek obsługuje jedno stałe połączenie. Po każdej odpowiedzi od razu wysyła kolejne żądanie. Dla czterech klientów wątek `j` obsługuje indeksy `j, j+4, …`. Kolejność na serwerze i skład mikroserii mogą się różnić.

1. Przed każdą fazą podajemy 32 osobne polecenia z `warm.jsonl`. Rozgrzewka i start serwera nie wchodzą do czasu fazy.
2. Jeden klient przetwarza pierwszych 256 poleceń z `holdout.jsonl` (C1). Czterech klientów przetwarza dwa razy cały zbiór 1263 różnych poleceń (C4a i C4b). Pomiędzy powtórzeniami nie restartujemy serwera. Pamięć podręczna odpowiedzi jest wyłączona.
3. Przepustowość C4 to 2526 podzielone przez sumę czasów dwóch faz. Czasy klienta obejmują wysłanie i odebranie pełnej odpowiedzi. P50 jest medianą, p95 i p99 to obserwacje o rangach zaokrąglonych w górę. P99 przy C1 opiera się jedynie na trzech najwolniejszych żądaniach.
4. `nvidia-smi` próbkuje pamięć, użycie GPU, zegary, temperaturę i limit mocy co 100 ms od początku rozgrzewki do końca pomiaru. Maksimum oznacza najwyższy zaobserwowany stan po starcie. Krótsze skoki i szczyt podczas ładowania mogą być wyższe. Pamięć hosta i koszt pobierania wag nie wchodzą do VRAM.

To jedno zadanie na krótkich tekstach. Dwa powtórzenia wykrywają część zmienności, ale nie wystarczają do wnioskowania o stabilności między restartami ani o wydajności dla innych modeli i długości kontekstu.

## Osobne porównanie z FP32

Na 44 przykładach `basal-bench` i 134 opcjach wykorzystaliśmy [eksporter referencji](../../tools/reference/export_reference_v3.py) i `basal compare`. W każdym wierszu poniżej zgadzały się tokeny, wybór po kalibracji (44/44) i strona progu 0,90 (44/44). Miarą jest wartość bezwzględna różnicy prawdopodobieństwa opcji po kalibracji w punktach procentowych. Maksimum różnicy logitów dotyczy wszystkich odczytów sprzed softmaxu.

| Referencja → basal-rs | Średnia [p.p.] | Maksimum [p.p.] | Maks. różnica logitów |
|---|---:|---:|---:|
| FP32 Nano → Q8 CUDA | 0,44775 | 7,41385 | 0,660095 |
| FP32 Nano → Q8 CPU | 0,41621 | 5,61176 | 0,656225 |
| FP32 Nano → BF16 CUDA z tabelami na hoście | 0,15832 | 2,54616 | 0,175818 |
| FP32 Mini → W8A16 CUDA | 0,05962 | 0,98049 | 0,174288 |
| Edge Q8 upstream → Q8 CUDA | 0,0000177 | 0,000203 | 0,00002193 |
| Edge Q8 upstream → Q8 CPU | 0,0000177 | 0,000238 | 0,00002103 |
| Edge Q8 upstream → Q8 CUDA, dwa porządki | 0,0000134 | 0,000179 | 0,00003783 |
| Nano BF16 `--gemma-host-layers 1` → BF16 z tabelami na hoście | 0 | 0 | 0 |

Jeden porządek opcji, poza oznaczonym wierszem. Referencja CPU wykorzystuje obliczenia `eager` upstream w FP32 z adaptacją ładowania wag BF16. W Nano duże macierze FP32 były mapowane z pliku. Ze względu na dostępne 15 GiB RAM w Mini każdą warstwę rozwijaliśmy do FP32 na czas wykonania. Pierwsze pięć przykładów Mini miało identyczne logity i prawdopodobieństwa przy pełnym i warstwowym rozwinięciu. Pierwszy eksport FP32 Nano zgłosił niezgodność plików modelu z kalibracją i wyłączył automatyczne progi. Po rozdzieleniu katalogów wag i GGUF powtórzyliśmy eksport bez ostrzeżenia. Wszystkie 44 rekordy pozostały identyczne bajtowo. Próg 0,90 zastosowaliśmy oddzielnie.

Pełne eksporty obu wariantów Rust BF16 Nano były bajtowo identyczne. To porównanie dwóch trybów tej samej kompilacji. Dla Edge w obu serwerach pracowała ta sama biblioteka. Różnica względem FP32 uwzględnia także zmianę formatu wag i kalibracji.

W archiwum `bench/*.jsonl` zawiera indeks, wektor `p_cal` i logity kolejnych porządków, bez promptów i identyfikatorów tokenów. Pliki `fp32-NANO` i `fp32-mini-stream` odpowiadają referencji FP32, `check-cuda`, `check-cpu`, `check-tables`, `check-mini` to cztery przebiegi Rust, a `host-reference` to starszy tryb BF16. Pary Edge tworzą `edge-cuda` z `check-cuda`, `edge-cpu` z `check-cpu` oraz `ref-final-o2` z `rust-final-o2`. [Instrukcja eksportu Edge](../../docs/BENCHMARKS.md#omni-nano-q8-w-edge) opisuje odtworzenie pary z dwoma porządkami.

## Archiwum

Dane w [publicznym buckecie Hugging Face](https://huggingface.co/buckets/itsoltech/basal-rs/tree/measurements/omni-307-rtx4060-2026-12-20/0d41f508433a2bd4455361eb7f5c0cd83b55187721f1adc85fba19aab4ec89ba) zajmują 638 369 bajtów po kompresji. Po przesłaniu pobraliśmy archiwum z autoryzacją i anonimowo. W obu kopiach zweryfikowaliśmy SHA-256 archiwum, 64/64 sumy plików oraz identyczność ponownie obliczonego zestawienia HTTP z `summary.json`.

- URI `hf://buckets/itsoltech/basal-rs/measurements/omni-307-rtx4060-2026-12-20/0d41f508433a2bd4455361eb7f5c0cd83b55187721f1adc85fba19aab4ec89ba/measurement-data.tar.gz`
- SHA-256 `0d41f508433a2bd4455361eb7f5c0cd83b55187721f1adc85fba19aab4ec89ba`

## Odtworzenie

Archiwum zawiera wyniki pomiarów i narzędzia klienckie. Nie zawiera wag ani treści żądań. Potrzebne są pliki zestawu MASSIVE PL z repozytorium i narzędzie `hf`. Użyj nowego katalogu. Z katalogu głównego projektu wykonaj poniższe polecenia.

```sh
set -eu
name=omni-307-rtx4060-2026-12-20
sha=0d41f508433a2bd4455361eb7f5c0cd83b55187721f1adc85fba19aab4ec89ba
base=hf://buckets/itsoltech/basal-rs/measurements
mkdir -p .cache/measurement-artifacts
work=$(mktemp -d ".cache/measurement-artifacts/$name-XXXXXX")
hf buckets cp "$base/$name/$sha/measurement-data.tar.gz" "$work/data.tar.gz"
echo "$sha  $work/data.tar.gz" | sha256sum -c -
tar -xzf "$work/data.tar.gz" -C "$work"
(cd "$work" && sha256sum -c SHA256SUMS)
(cd examples/optimize-massive-pl && sha256sum -c SHA256SUMS)
d="$work/reports/$name"
python3 "$d/audit.py" "$d" > "$work/recalculated.json"
cmp "$work/recalculated.json" "$d/summary.json"
```

W `reports/omni-307-rtx4060-2026-12-20/` przedrostek `up-` oznacza upstream, `rs-` oznacza basal-rs. Przyrostki `mini`, `edge` i `nano` odpowiadają Mini W8A16, Nano Q8 i Nano BF16. W każdym katalogu `identity.json` podaje tryb, identyfikator wag i SHA-256 kalibracji. W plikach `c1.jsonl`, `c4a.jsonl` i `c4b.jsonl` pole `i` oznacza indeks w holdoucie od zera, `p` to prawdopodobieństwo klasy kalendarza. Pliki JSON o tych samych nazwach zawierają czas całej fazy i agregaty. W plikach `*.gpu` są kolejno MiB, użycie GPU w procentach, zegary SM i pamięci w MHz, temperatura w °C oraz limit mocy w W.

### Powtórzenie ruchu

Przygotuj [bibliotekę, wagi i metadane](../../docs/EDGE.md), środowisko Pythona upstream oraz kompilację CUDA basal-rs. Dla każdej próby uruchom tylko jeden serwer na interfejsie lokalnym z odpowiednim katalogiem modelu, opcjami z tabeli i `--orders 1`. W upstream użyj nazwy z `basal.json`. W Rust dodaj `--strict-calibration`. Ustaw `OMP_NUM_THREADS=4`, `OPENBLAS_NUM_THREADS=1` i `RAYON_NUM_THREADS=2`.

| Wariant | Opcje upstream | Opcje basal-rs |
|---|---|---|
| Mini W8A16 | `--mode int8 --table-offload on` | `--mode int8 --table-offload on` |
| Nano Q8 | `--mode edge --gguf "$GGUF" --edge-device cuda --edge-threads 4` | jak w upstream |
| Nano BF16 | `--mode fast-nocompile --device cuda --dtype bfloat16 --table-offload on` | `--dtype bf16 --table-offload on` |

Po gotowości `GET /v1/models` zweryfikuj zgodność wag, kalibracji i liczby porządków. W terminalu klienta wyeksportuj `LOOPBACK` z adresem IPv4 pętli zwrotnej i `PORT` z numerem portu. W archiwalnym kliencie adres został zastąpiony zmienną środowiskową. Zmieniaj `trial` przed każdym kolejnym pomiarem.

```sh
trial=$(mktemp -d "$work/measurement-XXXXXX")
nvidia-smi --query-gpu=memory.used,utilization.gpu,clocks.sm,clocks.mem,temperature.gpu,power.limit \
  --format=csv,noheader,nounits -i 0 -lms 100 > "$trial/samples.gpu" &
sampler=$!
trap 'kill "$sampler" 2>/dev/null || true' EXIT
python3 "$d/traffic.py" "$trial/requests"
kill "$sampler"
wait "$sampler" || true
trap - EXIT
```
