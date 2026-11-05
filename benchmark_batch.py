"""Test wielkości paczki (count) dla nieoficjalnego endpointu opinii Google Play.

Użycie:  python benchmark_batch.py
Wynik:   data/batch_benchmark.csv  (jedno zapytanie = jeden wiersz) + podsumowanie w konsoli

Dla każdego rozmiaru paczki wykonuje REQUESTS zapytań jedno po drugim (z tokenem
kontynuacji, jak w prawdziwym pobieraniu). Cały cykl powtarza ROUNDS razy, a kolejność
rozmiarów jest w każdej rundzie losowa.
"""
import random
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
from google_play_scraper import Sort
from google_play_scraper.constants.request import Formats
from google_play_scraper.features.reviews import _fetch_review_items  # funkcja wewnętrzna biblioteki

APP_ID = "com.spotify.music"
SIZES = [200, 1000, 2000, 4500]
REQUESTS = 10        # zapytań na rozmiar w jednej rundzie
ROUNDS = 2
PAUSE = 1            # s między zapytaniami (jak w scrape_reviews.py)
PAUSE_SIZES = 10     # s między rozmiarami
OUT = Path("data/batch_benchmark.csv")

URL = Formats.Reviews.build(lang="en", country="us")


def run_size(size: int, rnd: int) -> list[dict]:
    rows, token = [], None
    for i in range(1, REQUESTS + 1):
        t0 = time.time()
        err, got = "", 0
        try:
            items, token = _fetch_review_items(URL, APP_ID, Sort.NEWEST.value, size, None, None, token)
            got = len(items)
        except Exception as e:
            err = type(e).__name__
        sec = time.time() - t0
        rows.append({"time": datetime.now().isoformat(timespec="seconds"), "round": rnd,
                     "batch_size": size, "request_no": i, "received": got,
                     "seconds": round(sec, 3), "error": err})
        print(f"  size={size:>5} #{i:>2}: received={got:>5} {sec:5.1f}s {err}", flush=True)
        if err or got == 0 or token is None:
            break  # błąd / koniec danych
        time.sleep(PAUSE)
    return rows


def summary(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("batch_size")
    s = pd.DataFrame({
        "requests": g.size(),
        "errors": g["error"].apply(lambda x: (x != "").sum()),
        "empty": g["received"].apply(lambda x: (x == 0).sum()),
        "avg_sec": g["seconds"].mean().round(2),
        "reviews_per_sec": (g["received"].sum() / g["seconds"].sum()).round(0),
    })
    failed = (df["error"] != "") | (df["received"] == 0)  # błąd i pusta paczka = jedno nieudane zapytanie
    s["error_rate_%"] = (failed.groupby(df["batch_size"]).mean() * 100).round(1)
    return s


def main():
    all_rows = []
    for rnd in range(1, ROUNDS + 1):
        order = random.sample(SIZES, len(SIZES))
        print(f"Runda {rnd}/{ROUNDS}, kolejność: {order}", flush=True)
        for size in order:
            all_rows += run_size(size, rnd)
            time.sleep(PAUSE_SIZES)
    df = pd.DataFrame(all_rows)
    OUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False)
    print("\n", summary(df).to_string())
    print(f"\nSurowe dane: {OUT}")


if __name__ == "__main__":
    main()
