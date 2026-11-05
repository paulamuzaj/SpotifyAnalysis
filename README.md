# spotify_v2 – analiza opinii o Spotify z Google Play

Część analityczna pracy inżynierskiej. Opinie z Google Play (1 003 116 z treścią, 22.09.2023–20.09.2026) → opinie negatywne → kategorie problemów + okresy wzmożonej reakcji po aktualizacjach + porównanie Premium i wersji bezpłatnej → wnioski dla menedżera produktu.

Analiza obejmuje **pełny zbiór**. Próba warstwowa (200 opinii) służy wyłącznie do ręcznej weryfikacji kategorii.

## Jak uruchomić

```
python -m pip install -r requirements.txt
python scrape_reviews.py              # 0. pobranie (pomija, jeśli dane już są; --force pobiera od nowa)
python opinion_trends.py              # 1. opinie negatywne w czasie + okresy wzmożonej reakcji
python topic_discovery.py 25          # 2. tematy NMF (źródło kategorii)
python tabela_nmf.py                  #    tabela tematów NMF do pracy
python problem_categories.py          # 3. kategorie problemów
python stratified_sampling.py         # 4. próba 200 opinii do ręcznej weryfikacji
python problem_categories.py --validate  #    precyzja i pełność po ręcznym oznaczeniu
python wave_terms.py                  # 5. frazy charakterystyczne dla fali (po kroku 1)
python wersje_uslugi.py              # 6. Premium vs wersja bezpłatna
python plan_users.py                  # 7. kategorie problemów wg planu
python review_length.py               # 8. długość opinii a ocena
```

Kroki 1–8 czytają ten sam zbiór. Ścieżka i wspólne ustawienia są w `opinion_trends.py`. `benchmark_batch.py` (test wielkości paczki) był uruchomiony jednorazowo przed pobraniem.

## Gdzie co jest

| Plik | Co robi | Wynik | W pracy |
|---|---|---|---|
| `scrape_reviews.py` | pobiera opinie paczkami po 4500, z punktem kontrolnym i wznawianiem | `data/raw/spotify_reviews.csv` | 3.2, tab. 3.1 |
| `benchmark_batch.py` | test wielkości paczki (200/1000/2000/4500); 4500 = limit biblioteki | `data/batch_benchmark.csv` | 3.2 (dlaczego 4500) |
| `opinion_trends.py` | **ustawienia wspólne** (źródło danych, definicja opinii negatywnej, opcja VADER); opinie kwartalnie; miesiące z aktualizacją (mediana krocząca + test dwumianowy); daty wersji | `opinie_negatywne_kwartalnie.png`, `okresy_wzmozonej_reakcji.png`, `aktualizacje_szacowane.csv` | 4, okresy wzmożonej reakcji |
| `topic_discovery.py` | tematy NMF w opiniach negatywnych (TF-IDF + NMF, 80 000 opinii ≥ 6 słów) | `tematy_nmf_25.csv`, `tematy_nmf_25_kwartalnie.csv` | 4, źródło kategorii |
| `tabela_nmf.py` | tematy NMF pogrupowane ręcznie (`GROUPS`) i przypisane do kategorii | `figures/tabela_nmf.tex` | 4, tab. tematów NMF |
| `problem_categories.py` | **słownik 15 kategorii + other** (tab. 2.1); przypisanie, udziały kwartalne; walidacja próby ręcznej | `kategorie_problemow_kwartalnie.png/.csv`, `walidacja_kategorie_wyniki.csv` | 2.1, 4, kategorie |
| `stratified_sampling.py` | 200 opinii negatywnych do ręcznej weryfikacji, warstwy = ocena (1–2★ / 3★) × kwartał, przydział proporcjonalny | `walidacja_kategorie.csv` | 4, weryfikacja |
| `wave_terms.py` | frazy nadreprezentowane w fali (log-odds, Monroe i in. 2008) | `fala_*_frazy.png/.csv` | 4/5 |
| `wersje_uslugi.py` | Premium vs bezpłatna: udział w opiniach negatywnych (deklaracja w 1. osobie + rozpoznanie pośrednie, filtr kontekstu hipotetycznego wg ConText); zestawienie z przychodami i użytkownikami (20-F za 2025 r.) | `wersje_odsetek_negatywnych.png`, `wersje_przychody_uzytkownicy_opinie.png`, `wersje_uslugi.csv`, `wersje_walidacja.csv` | 4.1 / 5 |
| `plan_users.py` | wzorce deklaracji planu (`classify`, `mentions`); kategorie problemów wg planu, trend kwartalny | `plan_kategorie.png/.csv`, `plan_kwartalnie.png/.csv` | 4/5 |
| `review_length.py` | długość opinii wg oceny | `dlugosc_recenzji.png/.csv` | 4.2 (opinie negatywne są bardziej opisowe) |
| `opracowanie_narzedzia.tex`, `rozdzial4_poprawiony.tex` | tekst rozdziału 4 | – | 4 |

Wykresy trafiają do `figures/` (tylko PNG, 300 dpi), tabele do `data/processed/`. Styl zgodny z wymaganiami WZ: Times 10 pkt, szerokość ≤ 15,5 cm, bez tytułów (opis w `\caption`). Wstawiać bez skalowania: `\includegraphics{figures/plik.png}`.

### Najczęściej zmieniane ustawienia

- źródło danych: `IN` w `opinion_trends.py` (pełny zbiór)
- definicja opinii negatywnej: `NEGATIVE_RATINGS` (1–3★) w `opinion_trends.py`; `VADER_FOR_3 = True` włącza opcję VADER dla ocen 3★ (próg `VADER_THRESHOLD`)
- wielkość próby do weryfikacji: `SAMPLE_N` w `stratified_sampling.py`
- słowa kluczowe kategorii: `CATEGORIES` w `problem_categories.py`
- wzorce planu: `PLAN_PATTERNS`, `HYPOTHETICAL` w `plan_users.py`; `PREMIUM_FEATURES`, `FREE_LIMITS` w `wersje_uslugi.py`
- okres fali do analizy fraz: `WAVE` w `wave_terms.py` albo `python wave_terms.py START KONIEC`

### Weryfikacja kategorii

```
python stratified_sampling.py                  # losuje 200 opinii negatywnych warstwowo (nie nadpisze istniejącego pliku)
python stratified_sampling.py --dodaj-3        # przebudowa próby do definicji 1–3★ (177 × 1–2★ z oznaczeniami + 23 × 3★); źródło: walidacja_kategorie_przed_3.csv
# w data/processed/walidacja_kategorie.csv, kolumna manual: klucze kategorii oddzielone ";", np. ads;basic_v, albo other
python problem_categories.py --validate        # precyzja, czułość, F1 -> walidacja_kategorie_wyniki.csv
```

Zasady oznaczania: tylko to, co wynika z tekstu (bez domysłów o planie autora); pochwały i tekst niezrozumiały → `other`; wydajność i zużycie zasobów (bateria, dane) → `bugs`.

## Co zostało zrobione

- **Pobranie danych:** 1 003 140 opinii (us, en, 3 lata), paczki po 4500 (test: 1500 opinii/s wobec 364 przy 200, 0 błędów w 80 zapytaniach), checkpoint po każdej paczce, bez pustych paczek i duplikatów; 24 opinie bez treści odrzucone.
- **Opinie negatywne:** 1–3★, łącznie 429 749 (42,8% opinii z treścią); 3★ stanowią 11,5%. VADER pozostawiony jako opcja – słownik ogólny nie rozpoznaje skarg typowych dla aplikacji („too many ads”).
- **Próba do weryfikacji:** 200 opinii 1–3★ (177 × 1–2★ + 23 × 3★, udział 3★ jak w populacji), warstwy = ocena × kwartał, przydział proporcjonalny metodą największej reszty.
- **Tematy NMF:** 25 tematów pogrupowanych w 9 grup; największe: ograniczenia wersji bezpłatnej 34,7%, ogólna ocena bez problemu 15,3%, reklamy 12,1%, aktualizacje 11,4%. Rzadszych kategorii NMF nie wyodrębnił – pochodzą z typologii Maaleja i in. i modelu biznesowego.
- **Kategorie:** 15 kategorii + `other`, ułożonych z typologii Maaleja i in., tematów NMF i modelu biznesowego. Udziały w `kategorie_problemow_kwartalnie.csv` – do przeliczenia po zmianie definicji opinii negatywnej.
- **Okresy wzmożonej reakcji:** 6 miesięcy (10–12.2023, 11.2025, 05–06.2026); wersje 8.9, 9.0, 9.1 z `app_version`. Fala 2023 dotyczy usuniętych funkcji odtwarzacza (*basic features*, *specific part*, *previous*, *repeat*). Wynik z definicji z VADER – do przeliczenia.
- **Premium vs bezpłatna:** plan rozpoznany w 25 963 opiniach negatywnych: wersja bezpłatna 72,4%, Premium 27,6%. Udział opinii negatywnych w grupie: bezpłatna 85,1%, Premium 76,8%. Wniosek ten sam przy definicji z VADER (73,3% / 26,7%).

## Do zrobienia

- [ ] oznaczyć 24 puste wiersze w `walidacja_kategorie.csv` (23 × 3★ + 1 × 1★), poprawić wskazane niespójności, uruchomić `--validate` i wpisać wyniki w TODO w rozdziale 4
- [ ] przeliczyć po zmianie definicji opinii negatywnej: `opinion_trends.py`, `problem_categories.py`, `wave_terms.py`, `plan_users.py`, `review_length.py`
- [ ] (opcjonalnie) oznaczyć `wersje_walidacja.csv` (kolumna `poprawny`: 1/0) – precyzja rozpoznania planu
- [ ] ujednolicić definicję opinii negatywnej w 2.4 i 4.2 (1–3★)
- [ ] 3.2: próba warstwowa służy do weryfikacji, nie „do dalszej analizy”; dopisać uzasadnienie paczki 4500 (tab. testu); „górnej granicy” → „dolnej granicy”, usunąć resztkę „Ekstrakcja Zapisano…”
- [ ] poprawić rys. 4.2 (BPMN): dobór próby w gałęzi weryfikacji, nie w głównym przepływie
- [ ] w pracy zmienić `\includegraphics{….pdf}` na `.png`
- [ ] bibliografia: Lee i Seung (1999), Monroe i in. (2008), Spotify 20-F za 2025 r.; Hutto i Gilbert (2014), jeśli VADER jest wspomniany jako opcja; brakujące klucze (`dcms2021`, `mironczuk2012`, `devlin2019`, `gao2018`, `li2020`, `villarroel2016`, `leys2013`)
- [ ] rozdział 5: wyniki i rekomendacje
