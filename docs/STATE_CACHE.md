# Cache stanu Llama na GPU

Cache stanu przechowuje klucze i wartości attention (K/V) dla tokenów szablonu
i stanu przed pytaniem. Kolejne pytanie o ten sam stan może ominąć obliczenia
dla zapamiętanych tokenów. Serwer współdzieli wpisy między klientami. Czas
odpowiedzi może ujawnić, że ktoś wcześniej podał odgadnięty stan.

## Wybór ustawień

| Opcja | Działanie |
| --- | --- |
| `--state-cache-mb` | Budżet K/V stanów w pamięci GPU w MiB. Domyślne `0` wyłącza cache stanu. |
| `--state-cache-bits 16` | Domyślnie zachowuje K/V w postaci obliczonej przez silnik. |
| `--state-cache-bits 8` | Przechowuje w pamięci GPU skwantowane K/V. Trafienia mogą zmienić wynik. |
| `--state-cache-dir DIR` | Włącza zapis stanów do prywatnego katalogu i odczyt po restarcie. |
| `--state-cache-disk-gb` | Łączny limit rozmiaru zachowanych plików stanów, domyślnie 20 GiB. Zapis wymaga dodatkowego miejsca na jeden plik. |

Kompresję i zapis na dysku można włączyć niezależnie. Oba wymagają dodatniego
budżetu pamięci GPU i przyczynowego modelu Llama z kernelami `fused` na jednej
karcie CUDA lub Metal. Nie obsługują podziału warstw, replik, osobnej kolejki
długich zapytań z drugim silnikiem ani pracy w tle. Budżet dotyczy wpisów
pozostających między żądaniami. Stałe prefiksy szablonów, K/V aktywnej partii,
bufory robocze i kopie w RAM wymagają osobnego miejsca.

Wybierz prywatny katalog poza katalogiem modelu. CLI odrzuca katalog modelu
i jego podkatalogi, bo zapis stanu zmieniłby skrót zawartości modelu przy
kolejnym uruchomieniu.

```sh
--state-cache-mb 2048 --state-cache-bits 8 \
  --state-cache-dir "$HOME/.cache/basal/states" --state-cache-disk-gb 20
```

## Wybór wpisu i dokładność

Silnik zapisuje stan podczas obliczenia jednego wiersza, gdy zna granicę
stanu, ma przynajmniej 32 nowe tokeny za prefiksem szablonu i cały wpis mieści
się w budżecie. Wiersz może zawierać wiele pytań. Przy odczycie również
w partii kilku wierszy wybiera najdłuższy zapisany stan, którego wszystkie
identyfikatory tokenów zgadzają się z początkiem bieżącego stanu. Może więc
wykorzystać zapisany stan po dopisaniu kolejnych tokenów. Nie odzyskuje
części wpisu urwanej w miejscu edycji. K/V generacji i stanów czytanych
dwukierunkowo nie uczestniczą w tym mechanizmie.

Przy kompresji lub zapisie na dysk silnik przeszukuje pamięć GPU, stany
aktywnej partii i indeks dysku. W każdym z tych miejsc zaczyna od najnowszego
wpisu, przy remisie zachowuje pierwsze dopasowanie i kończy szukanie po
dopasowaniu całego stanu. Z dysku wczytuje wyłącznie prefiks dłuższy od
znalezionego w pamięci, który mieści się w budżecie GPU. Wiersze jednej
partii współdzielą odtworzone K/V tego samego prefiksu, nawet jeśli w trakcie
partii wypadł on z cache GPU.

Wariant `16` oznacza zachowanie natywnej reprezentacji. W tej implementacji
K/V mają format FP32. Gdy wymaga tego kernel CUDA, silnik utrzymuje też
dwie składowe FP16 każdej wartości. Po wczytaniu pliku oblicza je z tych
samych danych FP32. Przy `16` bez katalogu działa dotychczasowy cache.

Wariant `8` stosuje grupowanie z upstream 3.0.5. Dla kluczy grupuje po 128
tokenów jednego kanału. Ostatnią grupę dopełnia ostatnim tokenem. Dla wartości
grupuje po 64 kanały jednego tokenu, a przy szerokości głowy niepodzielnej
przez 64 używa całej głowy. Każda grupa ma minimum i krok w FP16 oraz
kody od 0 do 255. Budżet obejmuje dopełnienie, minima i kroki.

- Pierwsze obliczenie korzysta z oryginalnych K/V. Na dysk trafiają te same
  dane przed kompresją.
- Trafienie w pamięci korzysta z K/V odtworzonych z kodów i parametrów grup.
- Trafienie na dysku przechodzi przez ten sam proces kodowania i odtwarzania
  co trafienie w pamięci. Silnik nie kwantyzuje ponownie wartości odtworzonych
  z 8 bitów.

Kwantyzacja jest stratna. Upstream również nie gwarantuje identycznej
odpowiedzi przy pierwszym i kolejnym obliczeniu. Zgodność wyników dla konkretnej
karty, ustawień i partii wymaga [pomiaru](BENCHMARKS.md).

## Pliki i bezpieczeństwo

Używaj zaufanego lokalnego systemu plików na Linux lub macOS. Katalog zawiera
identyfikatory tokenów, które pozwalają odtworzyć treść stanu. Dla wrażliwych
danych użyj szyfrowanego dysku. Aby wyczyścić cache, zatrzymaj serwer i usuń
dedykowany katalog.

- Silnik tworzy katalogi z prawami `0700` i pliki z prawami `0600`. Sprawdza
  właściciela i prawa na otwartych deskryptorach. Odrzuca dowiązania symboliczne
  w ścieżce oraz katalog nadrzędny zapisywalny przez wszystkich bez bitu sticky.
  Ostrzega, gdy inna grupa lub użytkownik mogą podmienić katalog nadrzędny.
- Jeden proces utrzymuje wyłączną blokadę całego katalogu. Gdy jest zajęty,
  kolejny silnik ostrzega i działa tylko z pamięcią GPU do końca procesu.
- Format plików `basal-kv1-*.state` jest lokalny dla basal-rs. Silnik porównuje
  sygnaturę modelu, wersji i ustawień, tokeny, rozmiar wyprowadzony z wymiarów
  modelu oraz SHA-256 zawartości przed załadowaniem K/V na GPU. Suma kontrolna
  wykrywa uszkodzenia. Użytkownik mający dostęp do zapisu może ją wyliczyć
  dla podmienionych danych. Nie udostępniaj katalogu innym użytkownikom.

## Zapis i miejsce na dysku

Wątek GPU kopiuje dane do RAM i odczytuje trafienia z dysku. Osobny wątek
zapisuje pliki i przy zamknięciu silnika kończy zlecone zapisy.
Kolejka z trwającym zapisem mieści do czterech stanów i 256 MiB lub jeden
większy stan. Pełna kolejka lub wpis większy od limitu dysku powodują
pominięcie zapisu bez usuwania starszych wpisów.

Limit obejmuje zachowane pliki stanów wszystkich konfiguracji. W czasie zapisu
katalog może przekroczyć limit o rozmiar jednego nowego pliku. Przed zapisem
silnik wymaga wolnego miejsca na cały ten plik i co najmniej 1 GiB rezerwy.
Zapisuje plik tymczasowy, synchronizuje go i ponownie sprawdza rezerwę.
Następnie atomowo nadaje plikowi docelową nazwę. Brak miejsca lub błąd na
którymkolwiek z tych etapów pozostawia poprzednie wpisy bez zmian.

Dopiero po nadaniu nazwy silnik usuwa tyle starych plików, by nowy zmieścił
się w limicie, i dodaje go do indeksu. Najpierw usuwa pliki innych konfiguracji,
następnie najdawniej używane wpisy bieżącej. Odczyt pliku odświeża jego czas
modyfikacji. Jeśli usuwanie starych plików się nie powiedzie, silnik próbuje
usunąć nowy plik. Nie odtwarza już usuniętych wpisów. Kolejny zapis rozpocznie
się dopiero po usunięciu pozostałości nieudanego zapisu. Po restarcie silnik
usuwa pliki tymczasowe i ponownie stosuje limit. Błąd I/O pozwala kontynuować
obliczenia bez danego pliku.

## API biblioteki

Po `RuntimeBackend::set_state_cache_bytes` i przed rozgrzaniem szablonów wywołaj
`RuntimeBackend::configure_state_cache(bits, dir, disk_bytes, identity)`.
Przy włączonym dysku wywołujący przekazuje pełną tożsamość modelu i ustawień
wykonania, w tym skróty zawartości wag i adapterów.
`Backend::describe()` udostępnia `state_cache_bits` i `state_cache_disk_bytes`.
Drugie pole oznacza aktywny limit w bajtach. Wartość `0` oznacza pracę bez dysku.
