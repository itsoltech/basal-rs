# Przegląd decyzji i pamięć odpowiedzi

Do porównania wersji lub modeli służy [`basal migration`](MIGRATION.md).
Opcja serwera `--log-request-sample P` zapisuje treść wybranych żądań
tekstowych `/v1/basal` bez oznaczania odpowiedzi do recenzji. Zwykłe pola
logu decyzji pozostają także poza próbką. Losowanie do recenzji opisane
poniżej ma osobny cel i oddzielny klucz.

## Próbka dla `basal-feedback`

Do polecenia `basal serve` dodaj opcje `--review-sample 0.05 --log-decisions decisions.jsonl --log-requests`.
W tym przykładzie serwer losuje 5% żądań. **`--log-requests` zapisuje stan i pytania wszystkich
obsłużonych żądań**, także poza próbką. Używaj osobnego pliku dla każdego procesu i ustal zasady
dostępu oraz usuwania danych. Na Unixie serwer tworzy log z uprawnieniami `0600` i ogranicza dostęp
do istniejącego pliku. Zamiast danych obrazów i audio zapisuje ich typ, SHA-256 i rozmiar w bajtach.
Bez `--log-requests` w logu nadal mogą być wrażliwe identyfikatory, nazwy pytań, odpowiedzi i błędy.

- `--review-sample P` przyjmuje `0 < P ≤ 1`. Działa też bez logu. Serwer dodaje `"review": true`
  do automatycznych odpowiedzi wylosowanego żądania. Pomija `null` i decyzje już przekazane człowiekowi.
  Te ostatnie mają w logu `review_p: 1`, pozostałe mają `P` albo zero przy wyłączonym losowaniu.
- HMAC-SHA256 obejmuje `id` żądania (w razie braku `X-Request-Id`) oraz `request_sha256` stanu,
  pytań, mediów i języka. Serwer zwraca przyjęty lub wygenerowany `X-Request-Id`. Aby ponowienia
  dawały ten sam wynik losowania, zachowaj identyfikator i treść. Do powtarzalnego losowania między
  procesami użyj wspólnego pliku `--review-secret FILE` z co najmniej 16 bajtami po usunięciu
  skrajnych białych znaków. Domyślnie klucz jest losowany przy starcie.
- Log JSONL zawiera m.in. `request_id`, `id`, `group`, `answers`, `reviewed: null`, konfigurację
  `serving` w wersji 2 z `signature_sha256` oraz przy losowaniu `review_sample` z polami `p` i `in`.
  `request_key` to `v2:` i SHA-256 zapisywanej postaci żądania bez `id` i `group`.
  Zachowuje kolejność opcji, poziomów i pozostałych pól. `--log-requests` dodaje pole `request`.

W pliku `labels.jsonl` umieść po jednej etykiecie w wierszu, np.
`{"id":"req_123","gold":{"kategoria":"zwrot"}}`. Identyfikator pochodzi z `request_id` albo `id`.
Uruchom narzędzie upstream 3.0.7 poleceniem
`basal-feedback decisions.jsonl labels.jsonl -o labelled.jsonl`. Domyślnie wybiera konfigurację
z ostatniego wiersza, zachowuje próbkę z zapisanym żądaniem i pomija media oraz powtórzenia.

## Pamięć odpowiedzi HTTP

`--response-cache-mb 64 --response-cache-ttl 600` włącza pamięć procesu z budżetem 64 MiB i czasem
ważności 600 sekund od zapisu (domyślny TTL). **Nie łącz jej z `--review-sample`**. Losowanie może
zależeć od identyfikatora bieżącego żądania. Obie funkcje są domyślnie wyłączone.

Dla `/v1/systemone`, `/v1/basal`, `/v1/decisions` i `/v1beta/decisions` klucz zależy od trasy i bajtów żądania.
W multipart liczą się nazwy, typy i zawartość części w kolejności wysłania, bez losowej granicy.
Z włączoną autoryzacją każdy klucz API i każda sesja UI mają osobne wpisy we wspólnym budżecie.
**Bez autoryzacji klienci współdzielą wpisy** i mogą rozpoznać wcześniejsze identyczne żądanie.

Tylko odpowiedzi HTTP 200 trafiają do pamięci. `x-basal-cache: hit` oznacza powtórzenie bajtów
odpowiedzi bez inferencji, w tym pierwotnego `usage.latency_ms`. Log dostaje nowy czas,
bieżący `request_id` oraz `"cache":"hit"`. `miss` oznacza obliczenie odpowiedzi, także gdy jest
za duża na zapis. Trafienie odświeża kolejność LRU, a termin ważności pozostaje bez zmian.

Na `/metrics` rodzina `basal_response_cache_*` podaje trafienia, chybienia, liczbę i rozmiar
wpisów oraz usunięcia z powodu rozmiaru lub TTL. Rozmiar obejmuje bajty odpowiedzi, zachowane
dane logu z deskryptorami, etykietę modelu oraz szacowane 256 B narzutu na wpis. RSS procesu
obejmuje też alokator i bufory trwających żądań. Wygasły wpis jest odrzucany przy próbie odczytu,
może też zostać usunięty wcześniej przez LRU.
