# Omni 2.0 Nano i Mini z GGUF lub tabelami na hoście

[Basal 3.0.7 Remka Kinasa](https://github.com/rkinas/basal/blob/v3.0.7/docs/RELEASE_NOTES_3_0_7.md)
wprowadził bibliotekę Edge i sposób uruchamiania Gemmy z tabelami na hoście.
W basal-rs obie ścieżki obsługuje `basal serve` bez Pythona. Wybierz jedną
według formatu wag.

| Masz | Użyj | Gdzie odbywają się obliczenia |
|---|---|---|
| Lokalny plik `*-edge-*.gguf` | [`--mode edge --gguf`](#uruchomienie-edge) | Biblioteka Edge oparta na ggml wykonuje model. Rust przygotowuje prompty, oblicza logity odpowiedzi i stosuje kalibrację. |
| Bazowy checkpoint safetensors | [`--table-offload`](#tabele-na-hoście-w-trybie-cuda) | Backend CUDA basal-rs pobiera wiersze tabel z hosta. Dla Mini można też włączyć W8A16. |

Obie ścieżki obsługują wyłącznie tekst w Omni 2.0 Nano (E2B) i Mini (E4B).
Nie obejmują Mini Preview, Max ani Pico. [Cortex Edge](U1.md) to osobny model z wagami U1
i pętlą VarLoop. Uruchom go przez `basal serve --model cortex-1.0-edge`.

Przykłady zakładają, że w `PATH` masz program `basal`
[zbudowany z tych źródeł](../README.md#budowanie). Numer 3.0.7 dotyczy upstreamu. Dostępność
pakietu biblioteki dla danej platformy nie potwierdza działania integracji,
zgodności decyzji ani zużycia pamięci na tym sprzęcie.

## Biblioteka Edge bez Pythona

`BASAL_EDGE_LIB` musi wskazywać **bezwzględną ścieżkę do zaufanej biblioteki**
z [ABI 1](https://github.com/rkinas/basal/blob/v3.0.7/native/edge/include/basal_edge.h).
Serwer ładuje jej kod do własnego procesu. Sprawdza wersję ABI dopiero po
załadowaniu, więc najpierw zweryfikuj źródło i sumy kontrolne. Chroń także
moduły ggml, katalogi bibliotek, metadane, kalibracje i GGUF przed zapisem
przez inne osoby. Od weryfikacji do zatrzymania serwera nie zmieniaj plików
ani dowiązań. Biblioteka mapuje wagi do pamięci.

Poniższy przykład dla Linuksa x86_64 z glibc 2.28+ używa `curl`, `unzip`
i `sha256sum`. Plik wheel jest archiwum ZIP. Użyj nowego prywatnego katalogu
i wykonuj kolejne kroki w tej samej powłoce. Przy błędzie przerwij instalację.

```sh
set -e
umask 077
mkdir "$HOME/basal-edge-0.1.0"
cd "$HOME/basal-edge-0.1.0"
release=https://github.com/rkinas/basal/releases/download/v3.0.7
wheel=basal_edge-0.1.0-py3-none-manylinux_2_28_x86_64.whl
curl -fL "$release/$wheel" -o "$wheel"
echo "8cddb8f09b8e69ccc37a5b9d2770839a26ec1c4acd8e31e5b61b54b67b4dbda5  $wheel" | sha256sum -c -
unzip -q "$wheel" 'basal_edge/*'
export BASAL_EDGE_LIB="$PWD/basal_edge/lib/libbasal_edge.so"
echo "092e60526fa3acc49fc7280634c916fb495c3af1e487c34fba37e21d8d1af580  basal_edge/lib/libbasal_edge.so" | sha256sum -c -
export GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1
```

Zachowaj cały katalog `basal_edge/lib`. Biblioteka może rejestrować moduły
dynamiczne także dla CPU. Ustawienie zmiennej `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT`
przed startem zapobiega zmianie środowiska przez bibliotekę w trakcie tej rejestracji.
Sumy archiwów dla poszczególnych platform znajdziesz na
[GitHub Releases](https://github.com/rkinas/basal/releases/tag/v3.0.7)
lub [PyPI](https://pypi.org/project/basal-edge/0.1.0/#files).

Pakiet z przykładu obsługuje CPU i Vulkan. Vulkan wymaga systemowej
biblioteki `libvulkan.so.1` i sterownika GPU. Dla CUDA na tym samym systemie
potrzebujesz dodatkowo sterownika NVIDIA, bibliotek CUDA Runtime i cuBLAS
w wersji 12.4 lub nowszej z serii 12 w ścieżce ładowania oraz
[modułu CUDA](https://pypi.org/project/basal-edge-cuda/0.1.0/#files).
Przed startem serwera rozpakuj go obok pozostałych modułów.

```sh
cuda=basal_edge_cuda-0.1.0-py3-none-manylinux_2_28_x86_64.whl
curl -fL "$release/$cuda" -o "$cuda"
echo "4d849c0b10726a83b3a69b8ffc5ccd4a5ec0ed8ecc69e9ed8f2eef30320880ed  $cuda" | sha256sum -c -
unzip -q "$cuda" 'basal_edge/*'
```

Możesz też [zbudować bibliotekę ze źródeł](https://github.com/rkinas/basal/tree/v3.0.7/native/edge#build-and-stage)
przy użyciu CMake 3.24+ i kompilatora C++17. Wydanie v3.0.7 odpowiada
rewizji `f871378959c4dbe8c72fdc4af035fcb4ed73fafc`. Plik CMake przypina
źródła ggml i sprawdza SHA-256 pobranego archiwum. Ustaw `BASAL_EDGE_LIB`
na wynik własnej kompilacji i zachowaj sumy kontrolne jej bibliotek.

## Wagi GGUF i metadane

W trybie Edge dla aliasu `--model` serwer pobiera z Hugging Face tylko metadane bazowego
modelu, w tym tokenizer, konfigurację i kalibracje. Możesz też wskazać ich
lokalny katalog. Wagi podaj osobno jako **lokalny plik** `--gguf` z pasującego
repozytorium. Zachowaj oryginalną nazwę dla automatycznego doboru kalibracji.

| Alias | Repozytorium z wagami | Pliki |
|---|---|---|
| `omni-2.0-nano` | [Nano GGUF](https://huggingface.co/Remek/basal-omni-2.0-nano-GGUF/tree/8d4cb3812177c5e71c6cb2f3345c378b5f7b3997) | `basal-omni-2.0-nano-edge-{F16,Q8,Q6}.gguf` |
| `omni-2.0-mini` | [Mini GGUF](https://huggingface.co/Remek/basal-omni-2.0-mini-GGUF/tree/a9a29781fb9e8f4c04b95dec5174077adfd77eaf) | `basal-omni-2.0-mini-edge-{F16,Q8,Q5}.gguf` |

Przykład pobiera Nano Q8 z przypiętej rewizji. Dla innego pliku sprawdź
SHA-256 w szczegółach tego pliku na Hugging Face w wybranej rewizji.

```sh
gguf=basal-omni-2.0-nano-edge-Q8.gguf
revision=8d4cb3812177c5e71c6cb2f3345c378b5f7b3997
curl -fL "https://huggingface.co/Remek/basal-omni-2.0-nano-GGUF/resolve/$revision/$gguf" -o "$gguf"
echo "b603730195bfeb68f8d41bf34856b8d6577af6cda03aacd1fe22bb351a648557  $gguf" | sha256sum -c -
```

## Uruchomienie Edge

```sh
basal serve --model omni-2.0-nano --mode edge --gguf "$gguf" \
  --edge-device auto --edge-threads 0 --edge-gpu-mb 0 --edge-batch-tokens 8192
```

Zamiast podawać opcje w CLI, zapisz poniższy plik jako `edge.yml` i wykonaj
`basal serve --config edge.yml` w tym samym katalogu i środowisku.

```yaml
models:
  - repo: Remek/basal-omni-2.0-nano
    revision: bac6fe4106361459088a42e6038106f6993b9802
    mode: edge
    gguf: basal-omni-2.0-nano-edge-Q8.gguf
    edge_device: auto
    edge_threads: 0
    edge_gpu_mb: 0
    edge_batch_tokens: 8192
    long_tokens: 0
```

| Opcja | Domyślnie | Działanie |
|---|---|---|
| `--edge-device` | `auto` | Biblioteka wybiera dostępny backend GPU lub CPU. Aby wymusić konkretny, podaj `cpu`, `cuda`, `metal` lub `vulkan`. |
| `--edge-threads` | `0` | Liczba wątków CPU. Zero pozostawia dobór bibliotece. |
| `--edge-gpu-mb` | `0` | Budżet GPU w MiB. Zero oznacza brak dodatkowego limitu. Zbyt mały budżet może zablokować start. |
| `--edge-batch-tokens` | `8192` | Dodatni limit sumy długości promptów w jednym wywołaniu biblioteki. Ogranicza też pojedynczy prompt. |

### Grupowanie żądań Nano Q8 na CUDA

Serwer korzysta z pakowania CUDA, gdy biblioteka potwierdzi przy starcie
`cuda_pack=verified`, `blocks=q8_0` i `cuda_rows` od 2 do 4. Biblioteka
[Basal Edge ABI 1](https://github.com/rkinas/basal/blob/f871378959c4dbe8c72fdc4af035fcb4ed73fafc/native/edge/src/edge.cpp)
mieści do 256 tokenów w jednym wywołaniu grafu. Zmiana liczby wierszy
wymaga przebudowy grafu.

Domyślnie basal-rs po zaobserwowaniu równoległych żądań czeka na powrót
drugiego klienta do 1 ms. Gdy para jest gotowa, może od razu rozpocząć
planowanie. Pierwsze żądanie po co najmniej 50 ms bezczynności oraz
żądania przy zaległej kolejce ruszają bez dodatkowego czekania.

Dla dwóch kolejnych żądań po jednym prompcie do 128 tokenów serwer
preferuje parę. Jeśli ma komplet `cuda_rows` takich żądań, każde do
64 tokenów, może wysłać całą grupę. Ta reguła zachowuje kolejność
FIFO lub HRRN. Wymaga `max_batch_tokens` co najmniej 256 dla pary
i 512 dla większych grup. Przy mniejszym budżecie pozostaje zwykłe
okno 1 ms. W pozostałych konfiguracjach Edge domyślne okno wynosi zero.

W YAML jawne `batch_window_ms` zastępuje obie reguły automatyczne.
Wartość `0` wyłącza oczekiwanie. Liczba od 1 do 1000 ustawia zwykłe
okno zbierania powracających żądań, również na CPU. Porównaj przepustowość
i p99 przy typowej dla swojej aplikacji liczbie klientów.

### Długość promptu

Prompt wraz z pytaniem i opcjami ma maksymalnie **8192 tokeny**.
Warstwy globalne mogą czytać dwukierunkowo do **4096 tokenów** włącznie,
z uwzględnieniem [limitu rekordu](UPSTREAM_3.0.md#odczyt-i-kalibracja).
Dłuższy prompt jest czytany przyczynowo. Okno przesuwne zawsze pozostaje
przyczynowe. Wspólne wywołanie biblioteki zachowuje izolację promptów.
Serwer odrzuci podczas startu metadane ustawiające `two_way.max_prompt`
powyżej 4096. Po przekroczeniu limitu kontekstu basal-rs domyślnie zwraca
HTTP 422. Aby włączyć domyślne zachowanie serwera upstream 3.0.7,
ustaw `--context-overflow truncate`. Serwer może wtedy skrócić środek
tekstu stanu, zachowując pytania i opcje.

Edge ma jeden tor obsługi online. Nie obsługuje podziału warstw, replik,
drugiego toru dla długich żądań, cache KV między żądaniami, mediów ani
pracy w tle przez Batch API. Wybieraj urządzenie przez `--edge-device`.
Nie łącz `--mode edge` z `--table-offload` ani `--gemma-host-layers`.

## Tabele na hoście w trybie CUDA

Te polecenia uruchamiają osobne serwery z kompilacji CUDA. Każdy ładuje
bazowy checkpoint safetensors bez biblioteki Edge i GGUF.

```sh
basal serve --model omni-2.0-nano --table-offload auto
basal serve --model omni-2.0-mini --mode int8 --table-offload on
```

Domyślnie `--table-offload off` pozostawia tabele na GPU. `on` przenosi
ich obsługę na hosta. `auto` robi to dla obsługiwanego modelu na karcie CUDA
o pojemności do **10 GiB włącznie**. Ten próg nie gwarantuje, że model
i bufory zmieszczą się w dostępnej pamięci.

Silnik Rust czyta z safetensors potrzebne wiersze osadzeń tokenów,
osadzeń dla poszczególnych warstw (PLE) i powiązanej głowicy wyjściowej.
Korzysta z systemowej pamięci podręcznej plików i przesyła wiersze na GPU
przez bufor w RAM. Pozostaw pliki wag bez zmian do końca pracy serwera.
Użyj jednej karty i pozostaw `--gemma-host-layers` wyłączone.

W Mini `--mode int8` wymaga aktywnych tabel na hoście i GPU od **SM80**.
Wagi wybranych projekcji są kwantowane przy ładowaniu w blokach **1×128**,
aktywacje pozostają BF16 (W8A16). Ta ścieżka nie obsługuje Turinga ani
wariantu W8A8. Pozostaw `quantization: none`. W YAML dla Mini ustaw
`mode` i `table_offload` przy modelu.

Przy ponad 256 wierszach projekcji W8A16 i wejściu wyrównanym do
16 bajtów cztery warpy współdzielą odczyt aktywacji w kaflu 64 × 64.
Ta zmiana obejmuje również wcześniejsze profile. Zachowuje format wag
i kolejność sumowania. Liczba wierszy projekcji może uwzględniać
kilka żądań i dopełnienie.

```yaml
models:
  - repo: Remek/basal-omni-2.0-mini
    revision: b536a8ad60f8dde12560378b4f36042197387012
    mode: int8
    table_offload: "on"
```

### Opcjonalny profil dla krótkich tekstów

Dla Nano BF16 i Mini (również W8A16) możesz włączyć profil
`omni-last-token.v1`. Zmienia sposób liczenia, więc przed wdrożeniem
porównaj odpowiedzi i kwalifikację do automatyzacji na własnych danych.

```sh
basal serve --model omni-2.0-nano --table-offload on --omni-last-token
basal serve --model omni-2.0-mini --mode int8 --table-offload on --omni-last-token
```

W YAML dodaj `omni_last_token: true` obok `table_offload: "on"`.
Profil wymaga pojedynczej karty CUDA, tekstu, `inference_mode: auto`,
scalonych kerneli i niezablokowanego doboru GEMM. W tym profilu
`dtype: auto` wybiera BF16 również dla Nano. Bez tej opcji Nano na CUDA
zachowuje domyślne FP16. Do porównania profili przy tej samej precyzji
podaj w obu uruchomieniach `--dtype bf16`.

Tak jak [Basal 3.0.7 Remka Kinasa](https://github.com/rkinas/basal/blob/f871378959c4dbe8c72fdc4af035fcb4ed73fafc/basal/gemma4_graph.py#L970-L990),
po wyliczeniu pełnych kluczy i wartości silnik może ograniczyć dalszą
pracę do pozycji odczytu. W basal-rs robimy to po operacji uwagi
ostatniej warstwy wytwarzającej KV, dla dwukierunkowych partii
do 256 tokenów na wiersz, mieszczących się w oknie przesuwnym.
Każdy wiersz zachowuje pozycję ostatniego rzeczywistego tokenu.

Profil zmienia też wyrównanie krótkich partii dwukierunkowych do
wielokrotności 64 tokenów i kolejność sumowania FP32 w softmaksie
oraz RMSNorm. Zmiana RMSNorm obejmuje również dłuższe prompty.
Profil ma osobną sygnaturę planu. Dopasuj ponownie reguły decyzyjne.
Aby wrócić do poprzedniego profilu, pomiń opcję lub ustaw w YAML
`omni_last_token: false`.

### Profil dla tekstów do 4096 tokenów

Profil `omni-last-token.v2` wybierasz zamiast v1 za pomocą
`--omni-long-token` albo `omni_long_token: true`. Wymagania sprzętowe
i opcje ładowania są takie same jak w v1. Wszystkie profile są opcjonalne.
Jawny wybór w CLI zastępuje wybór z YAML.

```sh
basal serve --model omni-2.0-nano --table-offload on --omni-long-token
basal serve --model omni-2.0-mini --mode int8 --table-offload on --omni-long-token
```

Dla dwukierunkowego tekstu o długości do 4096 tokenów v2 zachowuje
pełne klucze i wartości, a po ostatniej warstwie, która je tworzy,
liczy dalej tylko pozycję odczytu. W warstwach z oknem przesuwnym
ostatnie zapytanie widzi najwyżej 512 rzeczywistych tokenów.
Długość obejmuje cały prompt z pytaniem i opcjami.

Od 257 do 4096 tokenów v2 dzieli zapytania w warstwach z oknem na
kafle po 256 pozycji. Każdy kafel przetwarza tylko potrzebny zakres
kluczy z uwzględnieniem wyrównania. Głowy zapytań współdzielące K i V
korzystają z tej samej macierzy. Mnożenie QK używa wejść BF16
z akumulacją i wynikiem FP32. Softmax i mnożenie przez V pozostają
w FP32. Zmienia się kolejność sumowania, więc porównaj decyzje
z własną referencją i ponownie dopasuj reguły. Dla dłuższych wejść
obowiązuje dotychczasowe przetwarzanie przyczynowe.
Przełączenie na v2 nie podnosi limitu kontekstu.

W [pomiarach na RTX 4060 i RTX 6000 Ada](../reports/omni-long-v2-2026-12-20/README.md)
przy 4096 tokenach czas pojedynczego żądania był o 21,6–57,3% krótszy
niż w odpowiednim trybie Basala 3.0.7. Przy 257 i 512 tokenach
wynik zależał od modelu i karty. Sprawdź również ruch tuż powyżej
4096 tokenów, gdzie czas odpowiedzi wyraźnie rośnie.

### Profil dla długich dokumentów

Jeśli obsługujesz także dokumenty powyżej 4096 tokenów, wybierz
`--omni-document` albo ustaw w YAML `omni_document: true` przy modelu.
Włącz tylko jeden z profili v1, v2 i v3. Wymagania sprzętowe i zasady
ładowania są takie jak w v2.

```sh
basal serve --model omni-2.0-nano --table-offload on --omni-document
basal serve --model omni-2.0-mini --mode int8 --table-offload on --omni-document
```

Profil `omni-last-token.v3` zachowuje obliczenia v2 dla tekstów
dwukierunkowych. Dla oficjalnych Nano i Mini po przekroczeniu 4096
tokenów model nadal czyta przyczynowo. Każda pozycja widzi bieżący
token i wcześniejsze tokeny dozwolone przez maskę. Granicę wyznacza
cały prompt, łącznie z pytaniem i opcjami.

Serwer przetwarza taki dokument we fragmentach do 2048 tokenów.
Pośrednie fragmenty zachowują klucze i wartości potrzebne w dalszej
części tekstu. Silnik pomija wtedy końcowe warstwy, które tylko
korzystają z gotowych kluczy i wartości. Na końcu dokumentu liczy
te warstwy dla pozycji odczytu. Warstwy globalne zachowują cały
wcześniejszy kontekst. Koszt ich obliczeń i pamięć na klucze i wartości
rosną wraz z długością dokumentu.

Profil nie zmienia limitu kontekstu. Zmienia kolejność obliczeń dla
tekstu przyczynowego i ma własną sygnaturę. Ponownie dopasuj reguły
i sprawdź próg automatyzacji na swoich danych. Zobacz
[pomiary czasu i zgodności do 32 768 tokenów](../reports/omni-documents-2026-12-20/README.md).

### Powtórzenie przy progu

W serwerze z profilem v1, v2 lub v3 możesz włączyć `recheck` w konfiguracji
konkretnego modelu. W przykładzie aplikacja automatyzuje odpowiedzi od
90% pewności. Serwer ponawia obliczenia dla wyników od 89,5% do 90,5%
włącznie. Samo ustawienie progu nie wprowadza reguły automatyzacji.

```yaml
models:
  - repo: Remek/basal-omni-2.0-mini
    revision: b536a8ad60f8dde12560378b4f36042197387012
    mode: int8
    orders: "1"
    table_offload: "on"
    omni_long_token: true
    recheck: {threshold: 0.90, margin: 0.005}
```

- `threshold` musi być większy od 0 i mniejszy od 1. Dodatni
  `margin` wyznacza połowę szerokości pasma, które musi się mieścić
  w [0, 1]. Oba pola są wymagane. Aby wyłączyć powtórzenia, pomiń `recheck`.
- Serwer porównuje `confidence` widoczne w odpowiedzi danego dialektu.
  Dla natywnego Basala to największe prawdopodobieństwo. TypeSafe
  normalizuje pewność względem liczby opcji, więc ten sam próg może tam
  objąć inne przypadki.
- Funkcja dotyczy bezpośrednich żądań HTTP z samymi zwykłymi, kalibrowanymi
  pytaniami tekstowymi `choice` bez błędów. W partii muszą być co najmniej
  dwa plany z pytaniami do obliczenia. Serwer może wewnętrznie podzielić
  partię według długości. Wystarczy jedna odpowiedź w paśmie, aby silnik
  ponowił cały plan raz, osobno, na tym samym workerze. Zwraca cały drugi
  wynik, nawet gdy zmieniła się klasa. Błąd ponowienia dotyczy tylko tego
  żądania.
- W `/v1/models` pole `attn.recheck` opisuje konfigurację. Po rzeczywistym
  powtórzeniu odpowiedź ma `usage.rechecked: true` i `usage.recheck_ms`.
  Nagłówek `x-basal-batch-requests` zachowuje pierwotny rozmiar partii.
  `x-basal-compute-ms` obejmuje pierwszą partię i własne powtórzenie,
  bez oczekiwania na inne powtórzenia. Mierz też czas całego żądania.
- Nie łącz tej opcji z cache odpowiedzi, `reread`, regułami decyzyjnymi
  ani udziałem modelu w kaskadzie. Adaptery OpenAI, MCP, ranking i zadania
  Batch nie korzystają z tej funkcji.

Szersze pasmo może zwiększyć czas oczekiwania kolejnych klientów.
Powtórzenie ogranicza wpływ grupowania na decyzje blisko progu.
Nie gwarantuje prawidłowej odpowiedzi ani stabilności poza pasmem.

## Kalibracja

W Edge dla domyślnego układu serwer wybiera pierwszy dostępny plik z listy.

1. `CALIBRATION.edge.<nazwa>.json` obok GGUF, potem w katalogu modelu.
   Wstaw nazwę pliku wag bez rozszerzenia `.gguf`.
2. `CALIBRATION.edge.json` w katalogu modelu.
3. `CALIBRATION.json` w katalogu modelu.

Dla innego układu najpierw sprawdza te nazwy z przyrostkiem `.<layout>`
przed `.json`. Jeśli zgodny układ ma kalibrację dla jednego porządku,
przy `--orders 2` serwer szuka obok niej wariantu `.o2.json`,
np. `CALIBRATION.edge.basal-omni-2.0-nano-edge-Q8.o2.json`.
Jawne `--calibration PLIK` zastępuje wyszukiwanie, a `--no-calibration`
wyłącza kalibrację.

Kalibracja Edge powinna zawierać `engine: "edge"` i `fitted_on.model_content`
dla konkretnego GGUF. Upstream [liczy identyfikator](https://github.com/rkinas/basal/blob/v3.0.7/basal/server.py#L2389-L2435)
z rozmiaru w bajtach i pełnego SHA-256 pliku. Wiersz `\t<rozmiar>\t<sha256>\n`
zawiera pustą nazwę, rozmiar dziesiętny i skrót zapisany małymi literami.
Z SHA-256 tego wiersza bierze pierwsze 16 cyfr szesnastkowych.
Dla Nano Q8 z przykładu otrzymasz `c4849f7b1f631dec`.

```sh
size=$(stat -c %s "$gguf")
digest=$(sha256sum "$gguf")
printf '\t%s\t%s\n' "$size" "${digest%% *}" | sha256sum | cut -c1-16
```

W `GET /v1/models` porównaj ten identyfikator z `model_content`.
Do weryfikacji pobranego pliku zawsze używaj pełnej sumy SHA-256.
Przy niezgodności z wagami lub silnikiem, np. dla kalibracji BF16
zastosowanej do GGUF, Rust pomija progi, ale może zachować temperatury.
`--strict-calibration` blokuje start przy niedopasowaniu.

Dla W8A16 potrzebujesz `CALIBRATION.int8_w8a16.json` w katalogu modelu,
jawnego pliku `--calibration` albo `--no-calibration`. Kalibracja
`CALIBRATION.int8.json` dotyczy W8A8. W [metadanych serwera](SYSTEM_ONE.md#v1basal)
sprawdź `quant: "int8_w8a16"` i `table_offload: true`. Po zmianie wag, urządzenia lub trybu
sprawdź [kalibrację i reguły decyzji](TOOLS.md#decyzje-kalibracja-i-etykiety)
na własnych danych.
