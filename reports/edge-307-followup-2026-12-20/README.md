# Nano Q8 Edge i zgodność odpowiedzi Omni z Basalem 3.0.7

**RTX 4060 8 GB · MASSIVE PL · 20 grudnia 2026**

W Nano Q8 zmiana grupowania żądań w serwerze Rust podniosła przepustowość przy czterech klientach z **55,80 do 68,66 żądania/s** (+23,1%). Wszystkie porównane prawdopodobieństwa klasy kalendarza i pewności zapisane przez klienta miały identyczne bity przed i po zmianie. W porównaniu z upstreamem wszystkie 1263 wybory oraz kwalifikacje przy 90% były zgodne.

Dla Nano BF16 i Mini W8A16 dodaliśmy [osobny profil](../../docs/EDGE.md#opcjonalny-profil-dla-krótkich-tekstów) włączany przez `--omni-last-token`. Przy czterech klientach liczba różnych wyborów względem upstreamu zmalała z 5 do 1 w Nano oraz z 1 do 0 w Mini. **Zgodność z serwerem i trafność względem etykiet to różne miary.** Nano zmieniło cztery wybory na zgodne z upstreamem, ale miało o dwie poprawne odpowiedzi mniej niż dotychczasowy profil. Przy progu 90% doszła jedna różnica. Dlatego nie zmieniamy domyślnej arytmetyki ani progów.

## Nano Q8 przez bibliotekę Edge

Oba serwery używają tej samej biblioteki basal-edge 0.1.0 z CUDA z [Basala 3.0.7 Remka Kinasa](https://github.com/rkinas/basal/tree/f871378959c4dbe8c72fdc4af035fcb4ed73fafc). Zmieniliśmy planowanie po stronie basal-rs. Po obsłużeniu grupy serwer może dać powracającym klientom do 1 ms na zebranie następnej grupy. Po pojedynczym żądaniu, przy zaległej kolejce i po co najmniej 50 ms bezczynności nie czeka. Domyślne okno obowiązuje wyłącznie w Nano na CUDA, gdy biblioteka zgłosi `cuda_pack=verified` i `blocks=q8_0`. Można je wyłączyć przez `batch_window_ms: 0`.

Na pierwszych 512 poleceniach `fit` przy czterech klientach okna 0, 1 i 3 ms dały odpowiednio 56,50, 68,83 i 66,49 żądania/s. Wstępną próbę bez okna (`base2-fit`, 51,01) zakłócała kompilacja. Zachowujemy jej dane poza porównaniem. Po wyborze 1 ms uruchomiliśmy kolejno A, B, B, A z restartem przed każdą próbą. A to poprzedni Rust, B to wersja z oknem. Testowany wariant B włączał okno dla wszystkich zweryfikowanych pakietów CUDA. Po ograniczeniu warunku do Nano Q8 powtórzyliśmy pomiar (`confirm`).

| Serwer | C1 żąd./s | C4 żąd./s | C4 p99 [ms] | C8 żąd./s |
|---|---:|---:|---:|---:|
| A, bez okna | 43,67 | 55,80 | 76,87 / 75,90 | 66,54 |
| B, 1 ms | 43,63 | 68,66 | 60,45 / 60,19 | 69,43 |
| Potwierdzenie | 41,56 | 68,25 | 63,64 | 69,70 |
| Upstream, nowy przebieg | 41,96 | 66,83 | 63,57 | 69,14 |

Wszystkie przebiegi zajęły do 3122 MiB. Przy C1 brak powtarzalnego zysku. W C4 każdy serwer poprawnie odpowiedział w 1127 przypadkach, a 988 decyzji osiągnęło próg. Maksymalna różnica prawdopodobieństwa względem upstreamu wyniosła 0,000243 p.p. Jedna powtórka upstreamu nie wystarcza do wykazania trwałej przewagi rzędu kilku procent. W [pierwszej serii](../omni-307-rtx4060-2026-12-20/README.md) p99 upstreamu wyniosło 108–109 ms. W nowej próbie spadło do 63,57 ms.

## Nano BF16 i Mini W8A16 z tabelami na hoście

W obu serwerach zmiana rozmiaru partii może zmienić wynik. Przykładowo w samym upstreamie dla pierwszych 256 poleceń zmiana z C1 na C4a przesunęła prawdopodobieństwo klasy kalendarza średnio o 0,162 p.p. w Nano i 0,122 p.p. w Mini. Dlatego każdą konfigurację porównujemy przy tej samej liczbie klientów. Skład poszczególnych partii zależy od czasu powrotu klientów.

Podobnie jak [upstream](https://github.com/rkinas/basal/blob/f871378959c4dbe8c72fdc4af035fcb4ed73fafc/basal/gemma4_graph.py#L970-L990) wykorzystujemy współdzielenie kluczy i wartości przez końcowe warstwy. W Rust po uwadze ostatniego producenta KV wybieramy tylko ostatni rzeczywisty token każdego krótkiego wiersza. Zachowujemy pełne KV, maskę dopełnienia, pozycje obrotów i odpowiednie wiersze PLE. Profil zmienia też wyrównanie krótkich partii dwukierunkowych oraz kolejność redukcji FP32 w RMSNorm i softmaksie.

### Wybór wariantu

Na pierwszych 512 rekordach Nano z `fit` porównaliśmy różnice względem upstreamu przy C4. Miarą jest bezwzględna różnica prawdopodobieństwa klasy kalendarza w punktach procentowych. W ostatnich trzech wierszach zmieniliśmy też redukcję normy dla małej liczby wierszy. Szerokość 64 dała najmniejszą średnią i p95. Użyliśmy jej również dla Mini. Wcześniejsze wyniki `holdout` były już znane, więc to powtórzenie na publicznym zestawie, bez gwarancji przeniesienia wyniku na inne dane.

| Wariant w archiwum | Średnia | p95 | Inne wybory | Inne kwalifikacje |
|---|---:|---:|---:|---:|
| Baza `rs-nfit` | 0,1972 | 0,9807 | 1 | 3 |
| Softmax `soft-nfit` | 0,1943 | 0,9409 | 1 | 3 |
| Obie redukcje `new-nfit` | 0,1934 | 0,9441 | 2 | 0 |
| Z dopełnieniem 256 `pad-nfit` | 0,1730 | 0,8589 | 0 | 3 |
| Ostatni token `tail-nfit` | 0,1922 | 0,8901 | 2 | 1 |
| Ostatni token i 256 `padtail-nfit` | 0,1783 | 0,9079 | 0 | 3 |
| Wyrównanie 8 `p8-nfit` | 0,1858 | 0,8108 | 2 | 3 |
| Wyrównanie 64 `p64-nfit` | 0,1039 | 0,4337 | 0 | 2 |
| Wyrównanie 256 `p256-nfit` | 0,1784 | 0,9015 | 0 | 2 |

Wariant pośredni bez wyrównania (`nano-tail`, `mini-tail`) na 1263 rekordach dał odpowiednio 1 i 2 inne wybory oraz 5 i 1 innych kwalifikacji. W Mini było więc więcej różnych odpowiedzi niż w bazie. Próby diagnostyczne służyły do analizy numerycznej. Poniżej podajemy wydajność kompilacji release.

### Wydajność i trafność na holdoucie

Baza to dotychczasowe obliczenia Rust. Profil oznacza włączone `--omni-last-token`. Każdy przebieg C4 obejmuje te same 1263 rekordy. Wynik poprawności podajemy raz dla jednego zbioru. Obie próby dały te same wybory i kwalifikacje.

| Model i serwer | C1 żąd./s | C4 żąd./s razem | C4a / C4b p99 [ms] | VRAM [MiB] | Poprawne | Automatyczne |
|---|---:|---:|---:|---:|---:|---:|
| Nano BF16, upstream | 32,00 | 42,71 | 94,36 / 94,43 | 5742 | 1128 | 982 |
| Nano BF16, baza Rust | 36,37 | 51,38 | 91,52 / 89,01 | 3834 | 1129 | 985 |
| Nano BF16, profil Rust | 39,18 | 71,50 | 62,55 / 60,61 | 3846 | 1127 | 984 |
| Mini W8A16, upstream | 13,15 | 15,54 | 258,84 / 259,54 | 6840 | 1107 | 1050 |
| Mini W8A16, baza Rust | 11,57 | 16,59 | 284,90 / 268,84 | 4698 | 1106 | 1050 |
| Mini W8A16, profil Rust | 13,29 | 19,58 | 235,44 / 214,43 | 4710 | 1107 | 1050 |

### Zgodność z odpowiednim wariantem upstream

Różnice dotyczą tej samej fazy ruchu w obu serwerach. W kolumnach liczbowych podajemy punkty procentowe. Dwa ostatnie pola pokazują liczbę zmienionych wyborów i liczbę przekroczeń progu w dowolnym kierunku.

| Wariant | Faza | Średnia | p95 | Maksimum | Inne wybory | Inne kwalifikacje |
|---|---|---:|---:|---:|---:|---:|
| Nano BF16, baza Rust | c1 | 0,18945 | 0,99162 | 2,32494 | 0 | 0 |
| Nano BF16, baza Rust | c4a | 0,19443 | 0,96520 | 2,64237 | 5 | 3 |
| Nano BF16, baza Rust | c4b | 0,19444 | 0,96520 | 2,64237 | 5 | 3 |
| Nano BF16, profil Rust | c1 | 0,19290 | 0,91136 | 2,14293 | 0 | 2 |
| Nano BF16, profil Rust | c4a | 0,09396 | 0,43665 | 1,39898 | 1 | 4 |
| Nano BF16, profil Rust | c4b | 0,09414 | 0,43901 | 1,39898 | 1 | 4 |
| Mini W8A16, baza Rust | c1 | 0,14157 | 0,75799 | 1,82961 | 0 | 0 |
| Mini W8A16, baza Rust | c4a | 0,11139 | 0,56241 | 1,91205 | 1 | 2 |
| Mini W8A16, baza Rust | c4b | 0,11139 | 0,56241 | 1,91205 | 1 | 2 |
| Mini W8A16, profil Rust | c1 | 0,13447 | 0,77366 | 1,47515 | 0 | 0 |
| Mini W8A16, profil Rust | c4a | 0,11798 | 0,68372 | 2,20645 | 0 | 2 |
| Mini W8A16, profil Rust | c4b | 0,11798 | 0,68372 | 2,20645 | 0 | 2 |

W Nano przy C4 spadła średnia różnica prawdopodobieństwa, za to przy C1 nieznacznie wzrosła i pojawiły się dwie różnice przy progu. W Mini przy C4 mimo zgodnych wyborów wzrosły średnia, p95 i maksimum różnicy. Profil nie gwarantuje zgodności bitowej z upstreamem.

### Przypadki wymagające sprawdzenia

Tabela obejmuje sumę różnic wyborów i kwalifikacji obu profili w C1 i C4. C4A oznacza pierwsze z dwóch powtórzeń C4. Podajemy indeks od zera, wybór i pewność w procentach. K oznacza kalendarz, I inny temat. Ostatnie kolumny to wynik odrębnego obliczenia upstream FP32 z bazową kalibracją i etykieta MASSIVE PL. Tych przypadków wybranych po pomiarze nie należy używać do szacowania ogólnej trafności.

| Model | Faza | Indeks | Upstream | Baza Rust | Profil Rust | FP32 | Etykieta |
|---|---|---:|---:|---:|---:|---:|---:|
| Nano | C1 | 143 | K 89,892 | K 89,885 | K 90,420 | K 90,541 | I |
| Nano | C1 | 220 | I 90,471 | I 90,270 | I 89,954 | I 89,866 | I |
| Nano | C4A | 137 | K 50,556 | I 50,062 | K 51,030 | I 50,271 | I |
| Nano | C4A | 177 | K 50,653 | I 50,457 | K 51,287 | K 50,522 | I |
| Nano | C4A | 236 | I 89,995 | I 90,459 | I 90,220 | I 90,684 | I |
| Nano | C4A | 436 | I 90,241 | I 90,153 | I 89,945 | I 90,490 | I |
| Nano | C4A | 517 | I 89,791 | I 90,470 | I 90,142 | I 90,159 | I |
| Nano | C4A | 611 | I 50,107 | K 50,031 | K 50,289 | I 50,034 | I |
| Nano | C4A | 769 | I 89,893 | I 90,201 | I 90,182 | I 89,950 | I |
| Nano | C4A | 1094 | K 51,449 | I 50,111 | K 50,132 | I 50,094 | I |
| Nano | C4A | 1250 | I 52,179 | K 50,463 | I 51,902 | I 50,583 | I |
| Mini | C4A | 313 | I 89,991 | I 90,129 | I 90,042 | I 89,820 | I |
| Mini | C4A | 377 | I 50,130 | K 50,318 | I 50,230 | K 50,628 | I |
| Mini | C4A | 405 | I 90,091 | I 89,853 | I 89,830 | I 89,784 | I |

W C4 przy progu 90% liczba błędnych automatycznych odpowiedzi względem etykiet była taka sama w każdym porównaniu tego samego modelu. Było ich 61 w Nano Q8, 62 w Nano BF16 i 59 w Mini. W C1 na 256 poleceń nowy profil Nano BF16 podniósł tę liczbę z 9 do 10. Dla indeksu 143 model wybrał kalendarz z pewnością 90,420%, chociaż etykieta wskazuje inny temat. FP32 również przekroczyło tu próg z błędną odpowiedzią.

### Osobna próba FP32

Porównaliśmy 44 przykłady basal-bench, 134 opcje, jeden porządek. [Sposób obliczenia referencji FP32 na CPU](../omni-307-rtx4060-2026-12-20/README.md#osobne-porównanie-z-fp32) pozostał ten sam. Każdy wiersz porównuje dany wariant Rust z FP32 odpowiadającego mu modelu. Różnice `p_cal` w punktach procentowych liczymy po wszystkich opcjach.

| Wariant | Średnia | Maksimum | Maks. różnica logitu | Inne wybory | Inne kwalifikacje |
|---|---:|---:|---:|---:|---:|
| Nano BF16, baza | 0,15832 | 2,54616 | 0,175818 | 0 | 0 |
| Nano BF16, profil | 0,14868 | 1,70650 | 0,367424 | 0 | 0 |
| Mini W8A16, baza | 0,05962 | 0,98049 | 0,174288 | 0 | 0 |
| Mini W8A16, profil | 0,06579 | 0,69623 | 0,172905 | 0 | 0 |

W Nano maksymalna różnica logitu wzrosła mimo spadku maksymalnej różnicy prawdopodobieństwa. W Mini wzrosła średnia różnica prawdopodobieństwa. Żaden z tych wyników nie potwierdza pełnej zgodności numerycznej.

Bez flagi oba modele odtworzyły identyczne logity i `p_cal` z wcześniejszych eksportów Rust. Archiwum zawiera w `bench/` pliki obu modeli z końcówkami `fp32`, `base`, `default` (powtórka bez flagi) i `final` (profil). W `selected-nano.jsonl` i `selected-mini.jsonl` znajdują się wyniki FP32 dla spornych indeksów z MASSIVE PL.

## Warunki i odtworzenie

Użyliśmy [tego samego sprzętu, modeli, rewizji, zależności i kalibracji](../omni-307-rtx4060-2026-12-20/README.md#co-mierzymy) co w pierwszym raporcie. RTX 4060 SM89, 8188 MiB według sterownika 615.78.08, limit 115 W, Linux x86_64, CUDA 12.9.1, Rust release z `basal-cli/cuda`. Upstream 3.0.7 (`f8713789`) z PyTorch 2.11.0+cu128. Brak wiarygodnego licznika energii na tej karcie.

- W Edge baza to kod `c3468ca2`, zmiana planowania to `d26c5138`. W pomiarach Nano BF16 i Mini W8A16 użyliśmy wyników bazowych i upstreamu z pierwszej serii (`632183f5`). Ich kopie znajdują się też w nowym archiwum. Serie odbyły się w różnym czasie.
- Profil `omni-last-token.v1` z `4aac8288` zmierzyliśmy na kompilacji sprzed końcowej korekty obsługi `dtype: auto`, walidacji konfiguracji i ograniczenia długości dopełnienia do kontekstu. W pomiarach podaliśmy jawne BF16 dla Nano. Mini W8A16 działa w BF16. Badane prompty po dopełnieniu mieściły się w kontekście.
- [MASSIVE PL](../../examples/optimize-massive-pl/README.md) z jednym pytaniem o kalendarz i jednym porządkiem opcji. Przed każdą fazą 32 żądania rozgrzewki, następnie pierwsze 256 rekordów `holdout` dla C1, wszystkie 1263 dla C4 i pierwsze 512 dla C8. Klienci wysyłają różne żądania przez HTTP, każdy po odebraniu poprzedniej odpowiedzi. Cache odpowiedzi wyłączony. C1, C4 i C8 to liczby równoczesnych klientów. P99 to obserwacja na pozycji zaokrąglonej w górę. Przepustowość łączna to liczba żądań podzielona przez sumę czasów. VRAM to szczyt na całej karcie próbkowanej co 100 ms podczas ruchu i rozgrzewki.
- Zmierzyliśmy pracę całych serwerów na krótkich polskich poleceniach. Dane nie wystarczają do oceny innych kart, długich tekstów, innych języków ani zmiennego ruchu produkcyjnego.

### Publiczne archiwum

- URI `hf://buckets/itsoltech/basal-rs/measurements/edge-307-followup-2026-12-20/6c843f0d369845f6526fe8fea240fc487dc86f31e8792ed817fc37a8dd78fcf9/measurement-data.tar.gz`
- SHA-256 `6c843f0d369845f6526fe8fea240fc487dc86f31e8792ed817fc37a8dd78fcf9`

W katalogu `reports/edge-307-followup-2026-12-20/` znajdują się `summary.json`, skrypt audytu i klient HTTP. Dla Edge katalogi `base-a`, `win-a`, `win-b`, `base-b`, `up-a` i `confirm` odpowiadają opisanym przebiegom. Katalogi z końcówką `-fit` i `-nfit` dotyczą odpowiednio strojenia okna i wyboru wariantu Nano. Dla `nano-` i `mini-` końcówki `up`, `base`, `final` oznaczają upstream, poprzedni Rust i opcjonalny profil. W każdym katalogu `identity.json` podaje tryb, wagi i kalibrację, `c*.json` zawierają agregaty, a `c*.jsonl` wyniki kolejnych zapytań. W plikach `*.gpu` są kolejno MiB, wykorzystanie GPU w procentach, zegary SM i pamięci w MHz, temperatura w °C i limit mocy w W.

W katalogu głównym repozytorium wykonaj poniższe polecenia z zainstalowanym CLI `hf`.

```sh
set -eu
name=edge-307-followup-2026-12-20
sha=6c843f0d369845f6526fe8fea240fc487dc86f31e8792ed817fc37a8dd78fcf9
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

Aby ponowić pomiar, [uruchom jeden serwer i ustaw zmienne klienta](../omni-307-rtx4060-2026-12-20/README.md#powtórzenie-ruchu). Dla nowego profilu dodaj w Rust `--omni-last-token` do opcji z tabeli dla Nano BF16 lub Mini W8A16. W Edge użyj `batch_window_ms: 0` dla wariantu A i ustawienia domyślnego na zweryfikowanym CUDA dla wariantu B. Wybierz jedno z poleceń, za każdym razem z nowym katalogiem wyjściowym.

```sh
PHASES='c1:256 c4:1263 c8:512' python3 "$d/traffic.py" "$work/edge"
PHASES='c1:256 c4a:1263 c4b:1263' python3 "$d/traffic.py" "$work/omni"
SPLIT=fit PHASES='c4:512' python3 "$d/traffic.py" "$work/fit"
```
