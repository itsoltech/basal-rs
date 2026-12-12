# Kontrola aktualizacji zależności i przejścia na Jiff

12 grudnia 2026 na Linux x86_64 porównano wersję z PR #29, odpowiadającą
`aca3c98f`, z aktualizacją zależności `6ebf9dd3`. Użyto Rust 1.95.0 i kompilacji
release z CUDA 12.9.1. Podczas kompilacji klienta S3 dopracowano opisy
modyfikacji i usunięto zależności deweloperskie vendora oraz fragment
wyłączony przez konfigurację Azure. Kod wykonywany przez Basal pozostał taki sam.

## Model i serializacja

Na GeForce RTX 4060 8 GiB użyto wejść i ustawień z
[poprzedniej kontroli](../upstream-305-pr-2026-12-12/README.md).
`basal compare` i porównanie bajtów obu plików JSONL w każdej konfiguracji
dały 106/106 takich samych decyzji, z powtórzeniami między konfiguracjami.
Maksymalna bezwzględna różnica logitów i prawdopodobieństw wyniosła zero.

| Konfiguracja | Zgodne decyzje |
|---|---:|
| Mini 2.0 FP16 z przypiętą tabelą cuBLASLt | 6/6 |
| Omni 2.0 Nano FP32 | 49/49 |
| Omni 2.0 Nano FP16 | 49/49 |
| Omni 2.0 Nano FP16, obraz i audio | 2/2 |

`check-prompts` powtórzył bez zmian 391 porządków opcji dla 13 modeli.
Sprawdzono także zgodność z już opublikowanym archiwum
`hf://buckets/itsoltech/basal-rs/measurements/upstream-305-pr-2026-12-12/0f213768356a9ffd49fe1ecd6cfe026d926033438ada2878012267c97260f5ff/measurement-data.tar.gz`
o SHA-256 `0f213768356a9ffd49fe1ecd6cfe026d926033438ada2878012267c97260f5ff`.
Wyniki sprzed aktualizacji i po niej są bajtowo identyczne z ośmioma plikami
`reports/upstream-305-pr-2026-12-12/after/*/*.jsonl` w tym archiwum
(w tym pustym bench dla mediów). Wszystkie 25 wyników kontroli promptów
odpowiada plikom w sąsiednim `prompts/`. Aby odtworzyć porównanie, powtórz
eksport z podlinkowanego raportu dla obu wersji i porównaj te pliki przez
`cmp`. Nie porównywano czasów z manifestów ani wydajności serwera.

## Magazyn plików i bazy

W izolowanym środowisku lokalnym uruchomiono SeaweedFS oraz PostgreSQL 17
z TLS i prywatnym CA. Obie wersje używały tego samego magazynu, szablonu
PostgreSQL z `examples/batches/`, części S3 o rozmiarze 5 MiB i włączonego
przyjmowania plików. Wykonanie batchy było wyłączone. Anonimowe zapytanie
do bucketa otrzymało HTTP 403. Oba przebiegi `basal batches doctor` zgłosiły
udaną próbę S3 i brak problemów.

Przez Files API przesłano pliki o rozmiarach 1 042 i 12 504 000 bajtów.
Pierwszy obejmował jeden wiersz JSONL, drugi 12 000 jego powtórzeń.
Po każdej wysyłce pobrano zawartość i porównano ją bajt po bajcie.
Po zmianie wersji ponownie pobrano pliki zapisane przez poprzednią
wersję i przesłano kolejną parę. Wszystkie sześć odczytów było identycznych
z wejściem. API potwierdziło usunięcie czterech plików. Nie sprawdzano
fizycznego sprzątania obiektów przez GC.

Dla SQLite uruchomiono `basal database migrate` na bazie utworzonej
przez poprzednią wersję oraz na pustej bazie nowej wersji. Obie zgłosiły
schemat 4 i wynik `ok` w `PRAGMA integrity_check`.

Próba obejmuje lokalny endpoint zgodny z S3 i statyczne dane dostępowe
przez zmienne środowiskowe. Nie obejmuje AWS, rotacji poświadczeń,
awarii sieci, innych dostawców chmurowych ani wysokiej dostępności.
[Szczegóły lokalnej poprawki](../../vendor/README.md#apache-arrow-object-store-time-dependency-patch)
opisują jej pochodzenie, ograniczenia i sposób weryfikacji.
