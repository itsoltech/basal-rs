# Energia GPU i wydajność decyzji

W panelu **Server → Energy** administrator widzi liczbę decyzji online na sekundę,
decyzje na dżul, zużycie energii na 1000 decyzji oraz koszt energii po wpisaniu
ceny za kWh. Zakładka **Telemetry** pokazuje także Wh dla poszczególnych kart.

**Pomiar obejmuje całe fizyczne karty obsługujące modele.** Na wynik wpływają
także inne procesy, zadania w tle, praca przez MCP, błędy żądań i bezczynność.
Liczniki pomijają procesor, pamięć hosta, straty zasilacza i chłodzenie
serwerowni. Do wyceny całego serwera potrzebny jest pomiar poboru na zasilaniu.

## Uruchomienie

Potrzebujesz binarki z CUDA i sterownika NVIDIA udostępniającego bibliotekę
`libnvidia-ml.so.1` oraz licznik energii używanych GPU. W kontenerze udostępnij
też funkcje sterownika `utility`. Brak licznika nie blokuje inferencji.
Przepustowość decyzji jest dostępna również bez NVML, na Metal i na Vulkan.

Panel zbiera te statystyki tylko przy włączonych [kontach](AUTH.md) i
[interfejsie przeglądarkowym](UI.md). Możesz włączyć je przez `--auth --ui` albo
w YAML. Przechwytywanie treści żądań może pozostać wyłączone.

Przykładowy plik `energia.yml` uruchamia pojedynczy model lokalnie.

```yaml
addr: 127.0.0.1:8000
models:
  - repo: Remek/basal-1.5-mini
    revision: 1978d0705ce09cd2d7d8d3e87b304468121e7255
auth:
  enabled: true
ui:
  enabled: true
```

Dla nowej instalacji utwórz administratora, podając hasło o długości co najmniej
12 znaków. Bash odczyta je bez wyświetlania. W tym przykładzie serwer używa
[lokalnej bazy SQLite](DATABASE.md#lokalna-baza-bez-sekcji-database).
Jeśli masz już konto administratora, pomiń tworzenie konta.

```bash
(
  set -euo pipefail
  read -r -s -p 'Hasło administratora ops: ' password
  printf '\n'
  printf '%s\n' "$password" | basal users create --config energia.yml ops \
    --name "Operator" --admin --password-stdin
) && basal serve --config energia.yml
```

Zaloguj się pod `http://127.0.0.1:8000/ui/`. Przy dostępie z innej maszyny
używaj HTTPS. Pierwszy odczyt wyznacza początek pomiaru, drugi może już
dać wynik w Wh. Odczekaj kilka sekund, wykonaj żądania w Playground i wróć
do zakładki Energy. Wpisz cenę energii za kWh w polu **Price per kWh**.
Cena pozostaje w karcie przeglądarki.

## Przykład odczytu przez HTTP

W drugim terminalu z Bash, `curl` i `jq` wykonaj poniższy blok. Otwiera sesję
administratora, wysyła dokument z dwoma pytaniami do modelu domyślnego i odczytuje
statystyki. Te same nagłówki sesji obowiązują w konsoli i w przeglądarce.
Klucz API nie daje dostępu do statystyk administratora.

```bash
(
  set -euo pipefail
  base=http://127.0.0.1:8000
  cookies=$(mktemp)
  trap 'rm -f -- "$cookies"' EXIT
  read -r -s -p 'Hasło administratora ops: ' password
  printf '\n'
  printf '%s\n' "$password" | jq -Rc '{user:"ops", password:.}' |
    curl -fsS -c "$cookies" -H "Origin: $base" -H 'X-Basal-UI: 1' \
      -H 'Content-Type: application/json' --data-binary @- "$base/ui/api/login" >/dev/null
  unset password
  session=(-b "$cookies" -H 'X-Basal-UI: 1')
  sleep 2
  curl -fsS "${session[@]}" -H 'Content-Type: application/json' "$base/v1/basal" -d '{
    "state": "Telefon ma pęknięty ekran. Chcę go zwrócić.",
    "questions": {
      "zwrot": {"type":"noul", "instructions":"Czy klient chce zwrotu?"},
      "wada": {"type":"noul", "instructions":"Czy klient zgłasza uszkodzenie?"}
    }
  }' | jq '.usage'
  sleep 2
  curl -fsS "${session[@]}" "$base/ui/api/admin/stats" |
    jq '{energy, gpus: [.telemetry.gpus[] |
         {label, source, power_w, energy_wh, energy_seconds, energy_shared_with}],
         ostatnie: [.series[-3:][] | {at, decisions_per_second, energy_wh}]}'
  curl -fsS "${session[@]}" -X POST "$base/ui/api/logout" >/dev/null
)
```

Przy braku innego ruchu i kompletnych odczytach po ustaleniu wartości początkowej
`measured_requests` wzrośnie o 1, a `measured_decisions` o 2. Żądania logowania
i odczytu statystyk nie wchodzą do tych liczników.

Możesz też uzależnić drugie pytanie od pierwszego. W tym samym żądaniu
zastąp wartość `questions.wada` poniższym obiektem.

```json
{
  "type": "noul",
  "instructions": "Czy klient zgłasza uszkodzenie?",
  "ask_if": {"zwrot": ["no"]}
}
```

Jeśli odpowiedź zawiera `"skipped": ["wada"]` w `usage`, panel zliczy jedną
decyzję. Licznik `usage.questions` i pole pytań w zakładce Requests nadal
pokażą 2. W obu wariantach jest to jedna odpowiedź HTTP 200.

## Co obejmuje przedział pomiarowy

Wątek `ui-stats` odczytuje urządzenia mniej więcej co sekundę. Upływ czasu
mierzy zegar monotoniczny. Każdy punkt historii odpowiada jednemu zamkniętemu
przedziałowi. Odczyty kart następują kolejno, a zamknięcie przedziału HTTP
tuż po nich. Przy krótkim ruchu na granicy przedziału decyzja i energia jej
obsługi mogą trafić do sąsiednich punktów.

- Dla każdej karty serwer pobiera `nvmlDeviceGetTotalEnergyConsumption`
  w milidżulach. Różnicę kolejnych odczytów dzieli przez 3 600 000, aby otrzymać
  Wh. Pola `power_w` i `power_limit_w` są osobnymi odczytami. Serwer nie uzupełnia
  brakującej energii mocą chwilową ani limitem mocy.
- Kilka modeli, replik lub torów na jednym urządzeniu korzysta z jednego
  licznika. Serwer dopasowuje urządzenie CUDA do NVML po adresie PCI, także
  przy `CUDA_VISIBLE_DEVICES`. Gdy kilka numerów CUDA wskazuje tę samą kartę,
  tylko pierwszy raportuje energię. Pozostałe wskazują go w `energy_shared_with`.
  Licznik wspólnej karty nie rozdziela energii między instancje MIG ani procesy.
- Do sumy dla serwera trafia przedział z poprawną różnicą na **każdej**
  fizycznej karcie. Brak odczytu, spadek licznika, brak przyrostu albo przerwa
  powyżej 3 s powodują lukę. Jeżeli samo pobranie danych trwa co najmniej
  sekundę, serwer odrzuca tę próbkę energii. Po braku odczytu trzeba uzyskać
  dwie kolejne poprawne próbki. Po zatrzymaniu licznika pierwszy skok wyznacza nową bazę.
  Wynik częściowy zachowuje tylko pokryte przedziały. Liczniki poszczególnych
  kart zachowują własne pokrycie, więc ich suma może być większa.
- Dla pojedynczego modelu w odpowiedziach HTTP 200 na `/v1/basal` i
  `/v1/systemone` serwer odejmuje od `usage.questions` długość listy
  `usage.skipped`. Pytania pominięte przez [warunek `ask_if`](SYSTEM_ONE.md#v1basal)
  mają wynik `null`.
  W `/v1/decisions` serwer liczy elementy tablicy `answers`, w `/v1beta/decisions`
  liczy wpisy w mapie `answers`, a w natywnym
  trybie klasyfikacji `/v1/chat/completions` jedną decyzję na odpowiedź.
  Trafienia w cache i propozycje do oceny przez człowieka także się liczą.
- Dla [kaskady](ROUTING.md) serwer liczy raz każdą końcową odpowiedź
  w `answers`, także propozycję do oceny przez człowieka. Pomija błędy
  z `usage.errors` i wyniki `answers[id] = null`. Wewnątrz poprawnej
  odpowiedzi `choice: null` może oznaczać wybrany klucz i liczy się jako
  decyzja. Kaskada v1 nie obsługuje `ask_if`.
  Przykładowo przy `errors: "per_question"` pierwszy model przyjął dwa
  pytania. Na jedno odpowiedział, a drugie przekazał do modelu, który
  odrzucił je z powodu krótszego kontekstu. Panel zliczy jeden dokument
  (HTTP 200) i jedną decyzję. `usage.questions` nadal wynosi 2, bo opisuje
  pierwszy plan.
- Zewnętrzny [serwer czatu](CHAT.md) w trybie `--chat sidecar` pozostaje
  w statystykach HTTP. Jego odpowiedzi nie zwiększają liczby dokumentów,
  decyzji ani braków danych w `energy`. Anulowania, błędy HTTP, Batch API i MCP
  również nie dodają decyzji ani dokumentów. Jeśli którakolwiek z tych prac
  obciąża mierzoną kartę, jej energia wchodzi do sumy Wh.
- Do 64 KiB panel odczytuje dane z odpowiedzi. Przy większych odpowiedziach
  serwer przekazuje samą liczbę decyzji wewnętrznie, również przy odczycie
  z cache. Limit przechwytywania treści pozostaje bez zmian. Jeśli serwer
  nie może ustalić liczby decyzji w lokalnej odpowiedzi HTTP 200, zwiększa
  `missing_decisions`. Wyłącza to trzy zbiorcze wskaźniki decyzji do resetu.
  Nadal dostępne są energia i liczba lokalnych odpowiedzi HTTP 200. Wykres
  przepustowości ma lukę tylko w przedziale z niepełnymi danymi.
- Przedział bezczynności wymaga kompletnego pomiaru energii, braku zakończonych
  żądań inferencji HTTP i jednocześnie na obu końcach pustej kolejki,
  braku wykonywanych żądań oraz wykorzystania każdego GPU równego 0% według
  NVML. Brak danych o wykorzystaniu wyklucza taki przedział. Krótkie prace
  w tle między próbkami mogą pozostać niewidoczne.

## Pola API i obliczenia

`GET /ui/api/admin/stats` zwraca obiekt `energy` z wartościami do ostatniej
próbki. `?since=N` ogranicza historię bez zmiany okresu w `energy`.
Czas od startu statystyk albo ostatniego resetu obejmuje też początkowy
odcinek przed pierwszym odczytem.
Jeśli w tym odcinku zakończyły się żądania, są ujęte w przepustowości i serwer
zgłasza lukę w pokryciu energii.

| Pole w `energy` | Znaczenie |
|---|---|
| `seconds`, `decisions` | Czas zamkniętych przedziałów i znana liczba decyzji, także przy braku NVML. |
| `missing_decisions` | Liczba lokalnych odpowiedzi HTTP 200 o nieznanej liczbie decyzji. |
| `decisions_per_second` | `decisions / seconds`, gdy liczba decyzji jest kompletna. |
| `gaps` | Liczba pominiętych przedziałów energii. |
| `measured_seconds`, `measured_requests`, `measured_decisions` | Czas, liczba lokalnych odpowiedzi HTTP 200 i znane decyzje w przedziałach pokrytych pomiarem wszystkich kart. |
| `energy_wh`, `avg_power_w` | Suma Wh w tych przedziałach oraz `3600 × energy_wh / measured_seconds`. |
| `decisions_per_joule` | `measured_decisions / (3600 × energy_wh)`. Jest to też liczba decyzji na sekundę na wat, gdy obie średnie obejmują ten sam okres. |
| `wh_per_1000_decisions` | `1000 × energy_wh / measured_decisions`. |
| `wh_per_1000_requests` | `1000 × energy_wh / measured_requests`. |
| `idle_seconds`, `idle_wh`, `idle_power_w` | Czas i Wh w przedziałach bezczynności oraz `3600 × idle_wh / idle_seconds`. |

Brak danych oznacza `null`. Wskaźniki efektywności na decyzję wymagają
co najmniej jednej zmierzonej decyzji. Przy zerowym ruchu i znanym czasie
przepustowość wynosi 0. Historia `series[]` zawiera `energy_wh` i
`decisions_per_second` dla każdego z ostatnich 300 przedziałów.
W `telemetry.gpus[]` pola `energy_wh` i `energy_seconds` podają sumę
i czas pomiarów danej karty.

Dla ceny `c` za kWh stosuj następujące przeliczenia.

| Koszt energii GPU | Wzór |
|---|---|
| Milion decyzji | `c × wh_per_1000_decisions` |
| Milion dokumentów, jeśli jednej lokalnej odpowiedzi HTTP 200 odpowiada jeden dokument | `c × wh_per_1000_requests` |
| Godzina bezczynności | `c × idle_power_w / 1000` |
| Zarejestrowana bezczynność | `c × idle_wh / 1000` |

Przykład rachunkowy dla 1 Wh i 2000 decyzji w 1000 odpowiedziach daje
0,5 Wh na 1000 decyzji i 1 Wh na 1000 dokumentów. Milion decyzji przy takim
samym obciążeniu zużyje około 0,5 kWh, a milion dokumentów około 1 kWh.
Przy innej liczbie dokumentów w żądaniu przelicz energię przez faktyczną liczbę
dokumentów. Energia bezczynności jest częścią całkowitej energii GPU.

## Jak porównać konfiguracje

Rozgrzej modele, zakończ wcześniejsze żądania i wybierz **Reset state**
na przeznaczonym do tego serwerze. Odpowiada temu żądanie
`POST /ui/api/admin/stats/reset` z sesją administratora. Reset usuwa także
historię, statystyki torów oraz ostatnie żądania tego procesu. Zachowuje
liczniki Prometheusa. Po resecie poczekaj na pierwszy odczyt urządzeń.
**Pause** zatrzymuje jedynie odświeżanie panelu.

Porównuj te same karty, modele, dane, czas rozgrzewki, stan cache i tempo
nadsyłania żądań. Uwzględnij czas bezczynności, historię błędów i obciążenie
innych procesów. Przed wyciągnięciem wniosków sprawdź dodatnie
`measured_seconds`, `gaps == 0`, `missing_decisions == 0` i zgodność liczby
decyzji z obciążeniem. Pojedynczy krótki odczyt nie wystarcza do porównania
sprzętu ani kosztu wdrożenia.

Strojenie silnika korzysta z tego samego licznika NVML. Odczytuje go
bezpośrednio na początku i na końcu mierzonego przebiegu, niezależnie od
panelu. Limit odstępu 3 s dotyczy tylko próbek panelu. Brak odczytu lub
brak dodatniego przyrostu uniemożliwia podanie energii przebiegu.
