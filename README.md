# spotify_v2 – analiza opinii o Spotify z Google Play

Opinie z Google Play (22.09.2023–20.09.2026): 1 003 140 pobranych, po czyszczeniu 959 464, w tym 409 399 negatywnych (gwiazdki 1–3).

Wszystkie analizy liczone są na pełnym zbiorze po czyszczeniu. Na próbach liczone są tylko: NMF (80 000 opinii negatywnych liczących co najmniej 6 słów, pomocniczo do budowy kategorii) oraz ręczna weryfikacja (dwie próby warstwowe po 200 opinii dla kategorii, 100 opinii dla rozpoznania planu).

## Jak uruchomić

```
python -m pip install -r requirements.txt
python scrape_reviews.py                        # pobranie opinii (--force pobiera od nowa)
python clean_reviews.py                         # usunięcie opinii bez treści i nieangielskich (ok. 25 min)
python opinion_trends.py                        # okresy wzmożonej reakcji
python review_length.py                         # długość opinii wg oceny
python topic_discovery.py 25                    # tematy NMF
python nmf_table.py                             # tabela tematów NMF
python problem_categories.py                    # kategorie problemów, mapa ciepła
python stratified_sampling.py [--test]          # próba do ręcznej weryfikacji (pierwsza / testowa)
python problem_categories.py --validate [--test]  # precyzja, czułość, F1 po ręcznym oznaczeniu
python pareto.py                                # wykres Pareto
python categories_over_time.py                  # kategorie miesięcznie
python wave_terms.py                            # frazy charakterystyczne dla fali
python wave_topics.py                           # tematy fal
python plan_comparison.py                       # Premium vs wersja bezpłatna
```

Wspólne ustawienia (źródło danych, definicja opinii negatywnej) są w `opinion_trends.py`.

## Pliki

| Plik | Co robi | Wynik | W pracy |
|---|---|---|---|
| `scrape_reviews.py` | pobiera opinie paczkami po 4500, z punktem kontrolnym | `data/raw/spotify_reviews.csv` | 3.3 |
| `benchmark_batch.py` | jednorazowy test wielkości paczki przed pobraniem | `data/batch_benchmark.csv` | – |
| `clean_reviews.py` | odrzuca opinie bez treści i nieangielskie (`lingua`) | `data/processed/spotify_reviews_en.csv` | 3.7.2 |
| `opinion_trends.py` | wspólne ustawienia; okresy wzmożonej reakcji (mediana krocząca, test dwumianowy) | `okresy_wzmozonej_reakcji.png`, `aktualizacje_szacowane.csv` | rys. 4.1, tab. 4.1 |
| `review_length.py` | długość opinii wg oceny | `dlugosc_recenzji.png` | rys. 3.2 |
| `topic_discovery.py` | tematy NMF w opiniach negatywnych (TF-IDF + NMF) | `tematy_nmf_25.csv` | 3.9 |
| `nmf_table.py` | tematy NMF pogrupowane i przypisane do kategorii | `tabela_nmf.tex` | tab. 3.3 |
| `problem_categories.py` | słownik kategorii; przypisanie, udziały kwartalne, walidacja | `kategorie_problemow_kwartalnie.png`, `walidacja_*_wyniki.csv` | rys. 4.3, tab. 3.5 |
| `stratified_sampling.py` | próby warstwowe (kwartał × ocena) do ręcznej weryfikacji | `walidacja_kategorie.csv`, `walidacja_kategorie_test.csv` | 3.10 |
| `pareto.py` | liczba przypisań do kategorii i udział skumulowany | `pareto_kategorie.png` | rys. 4.2 |
| `categories_over_time.py` | udział kategorii w kolejnych miesiącach | `kategorie_w_czasie.png` | – |
| `wave_terms.py` | frazy nadreprezentowane w fali (funkcje używane przez `wave_topics.py`) | `fala_*_frazy.csv` | – |
| `wave_topics.py` | tematy opinii negatywnych w okresach wzmożonej reakcji | `fala_tematy.tex` | tab. 4.2 |
| `plan_users.py` | rozpoznanie deklaracji planu (`classify`, `mentions`) | `plan_kategorie.csv`, `plan_kwartalnie.csv` | 3.8 |
| `plan_comparison.py` | rozpoznanie planu (deklaracja + opis funkcji), profil skarg obu grup | `wersje_profil_skarg.png`, `wersje_uslugi.csv` | 3.8, rys. 4.4 |

Wykresy trafiają do `figures/`, tabele do `data/processed/`.
