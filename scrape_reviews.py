#raw data by google-play-scraper to csv; analyzing on raw data to have the same dataset
import json
import socket
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
from google_play_scraper import Sort, reviews
from google_play_scraper.features.reviews import _ContinuationToken

REQUEST_TIMEOUT = 30  # sekundy
socket.setdefaulttimeout(REQUEST_TIMEOUT)

APP_ID = "com.spotify.music"
LANG = "en"
COUNTRIES = ["us"]
YEARS = 3
BATCH = 4500  # upper limit and this number was tested, SIZES = [200, 1000, 2000, 4500]
MAX_EMPTY = 10    # pustych paczek z rzedu; w pobraniu nie wystapila zadna (data/raw/empty_events.csv)
MAX_ERRORS = 10
CHECKPOINT_EVERY = 1  # zapisuj co N paczek, żeby nie stracić danych przy przerwaniu
OUT = Path("data/raw/spotify_reviews.csv")
CHECKPOINT = Path("data/raw/spotify_reviews.partial.csv")
TOKEN_FILE = Path("data/raw/spotify_reviews.token.json")  # pozycja w strumieniu, zapisywana razem z checkpointem
EVENTS_OUT = Path("data/raw/empty_events.csv")
EVENTS: list[dict] = []

# google-play-scraper -> nazwy kolumn w zbiorze danych
COLUMN_MAP = {"reviewId": "review_id", "at": "date", "score": "rating", "content": "text",
              "thumbsUpCount": "thumbs_up", "reviewCreatedVersion": "app_version",
              "replyContent": "reply_content", "repliedAt": "replied_at"}
COLS = ["review_id", "date", "rating", "text", "thumbs_up", "app_version", "country",
        "reply_content", "replied_at"]


def to_df(rows: list[dict]) -> pd.DataFrame:
    """Ujednolica surowe rekordy z google_play_scraper do finalnego schematu kolumn."""
    df = pd.DataFrame(rows).drop_duplicates("reviewId")
    df = df.rename(columns=COLUMN_MAP)
    return df[COLS].sort_values("date", ascending=False)


def save_checkpoint(rows: list[dict], country: str, token: _ContinuationToken | None) -> None:
    """Zapisuje zebrane opinie i token wskazujący następną paczkę. Token jest ustawiany
    dopiero po dopisaniu paczki do rows, więc przy przerwaniu w środku paczki wznowienie
    najwyżej powtórzy część rekordów (usuwa je drop_duplicates), ale niczego nie pominie."""
    if not rows:
        return
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    to_df(rows).to_csv(CHECKPOINT, index=False, encoding="utf-8")
    save_token(country, token)


def save_token(country: str, token: _ContinuationToken | None) -> None:
    if token is None or token.token is None:
        return
    tokens = json.loads(TOKEN_FILE.read_text()) if TOKEN_FILE.exists() else {}
    tokens[country] = token.token
    TOKEN_FILE.write_text(json.dumps(tokens))


def load_token(country: str) -> _ContinuationToken | None:
    """Odtwarza token z pliku (biblioteka nie daje publicznego sposobu na jego serializację)."""
    if not TOKEN_FILE.exists():
        return None
    raw = json.loads(TOKEN_FILE.read_text()).get(country)
    if not raw:
        return None
    return _ContinuationToken(raw, LANG, country, Sort.NEWEST.value, BATCH, None, None)


def fetch_country(
    country: str,
    cutoff: datetime,
    all_rows: list[dict],
    progress: dict,
    resume_before: datetime | None = None,
    token: _ContinuationToken | None = None,
) -> None:
    """Pobiera recenzje dla jednego kraju, dopisując je na bieżąco do all_rows
    i zapisując checkpoint co CHECKPOINT_EVERY paczek.

    progress: słownik na zewnątrz funkcji ("oldest" - najstarsza zeskanowana data,
    "token" - pozycja po ostatniej paczce), żeby main() znał je też po przerwaniu.

    token: zapisany token z poprzedniego uruchomienia - pobieranie rusza od razu od
    miejsca przerwania. Jeśli Google go nie przyjmie (np. wygasł), wracamy do
    przewijania od najnowszych opinii.

    resume_before: dla tego przewijania - recenzje z datą >= resume_before są pomijane
    (już je mamy z checkpointu), ale trzeba je przewinąć, bo strumień nie ma dostępu
    losowego po dacie.
    """
    resumed = token is not None
    if resumed:
        print(f"  [{country}] wznawiam od zapisanego tokenu")
    empty = 0
    errors = 0
    batches_since_checkpoint = 0
    country_count = 0
    skipped = 0

    while True:
        try:
            batch, new_token = reviews(
                APP_ID, lang=LANG, country=country,
                sort=Sort.NEWEST, count=BATCH, continuation_token=token,
            )
        except Exception as e:
            if resumed:
                print(f"  [{country}] zapisany token nie działa ({e}) - przewijam od początku", flush=True)
                token, resumed = None, False
                continue
            errors += 1
            print(f"  [{country}] błąd ({errors}/{MAX_ERRORS}): {e}", flush=True)
            if errors >= MAX_ERRORS:
                print(f"  [{country}] {MAX_ERRORS}x błąd z rzędu - przerywam (dane niepełne)", flush=True)
                break
            time.sleep(15)
            continue

        errors = 0

        if not batch:
            if resumed:
                print(f"  [{country}] zapisany token nie działa (pusta paczka) - przewijam od początku", flush=True)
                token, resumed = None, False
                continue
            empty += 1
            print(f"  [{country}] pusta paczka {empty}/{MAX_EMPTY}", flush=True)
            if empty >= MAX_EMPTY:
                print(f"  [{country}] {MAX_EMPTY}x pusta paczka - kończę (dane niepełne?)", flush=True)
                EVENTS.append({"time": datetime.now().isoformat(timespec="seconds"),
                               "empty_in_row": empty, "outcome": "gave_up"})
                break
            time.sleep(30 * empty)
            continue

        if empty:
            EVENTS.append({"time": datetime.now().isoformat(timespec="seconds"),
                           "empty_in_row": empty, "outcome": "recovered"})
        empty, token, resumed = 0, new_token, False

        batch_oldest = min(r["at"] for r in batch)
        if progress["oldest"] is None or batch_oldest < progress["oldest"]:
            progress["oldest"] = batch_oldest

        stop = False
        for r in batch:
            if r["at"] < cutoff:
                stop = True
                break  # paczka posortowana NEWEST: kolejne rekordy też będą < cutoff

            if resume_before is not None and r["at"] >= resume_before:
                skipped += 1
                continue  # to już mamy z poprzedniego uruchomienia (checkpoint)

            r["country"] = country
            all_rows.append(r)
            country_count += 1
        progress["token"] = token  # dopiero po dopisaniu paczki - patrz save_checkpoint

        resume_note = f", pominięto (już w checkpoincie): {skipped}" if resume_before else ""
        print(
            f"  [{country}] {country_count} opinii zebranych "
            f"(zeskanowano do: {batch_oldest:%Y-%m-%d}{resume_note})",
            flush=True,
        )

        batches_since_checkpoint += 1
        if batches_since_checkpoint >= CHECKPOINT_EVERY:
            save_checkpoint(all_rows, country, progress["token"])
            batches_since_checkpoint = 0

        if stop or token.token is None:
            break
        time.sleep(1)

    if country_count == 0:
        print(f"  [{country}] UWAGA: nie pobrano żadnych opinii dla tego kraju", flush=True)


def load_checkpoint() -> tuple[list[dict], dict[str, datetime]]:
    """Wczytuje dane z poprzedniego, przerwanego uruchomienia (jeśli jest checkpoint)
    i wylicza dla każdego kraju najstarszą datę już zebraną - to punkt, od którego
    trzeba wznowić zbieranie (patrz resume_before w fetch_country)."""
    if not CHECKPOINT.exists():
        return [], {}

    df = pd.read_csv(CHECKPOINT, parse_dates=["date"])
    if df.empty:
        return [], {}

    print(f"Znaleziono checkpoint ({len(df)} opinii) - wznawiam zamiast zaczynać od zera.")
    resume_points = df.groupby("country")["date"].min().to_dict()
    for c, d in resume_points.items():
        print(f"  [{c}] wznowienie od: {d:%Y-%m-%d}")

    # z powrotem do "surowego" formatu (kolumny jak z google_play_scraper),
    # żeby dało się je scalić z nowo pobranymi wierszami przez to_df()
    df = df.rename(columns={v: k for k, v in COLUMN_MAP.items()})
    return df.to_dict("records"), resume_points


def main():
    if OUT.exists() and "--force" not in sys.argv:
        print(f"{OUT} już istnieje - pomijam pobieranie (użyj --force).")
        return

    cutoff = datetime.now() - timedelta(days=365 * YEARS)
    all_rows, resume_points = load_checkpoint()
    progress = {"country": None, "oldest": None, "token": None}

    try:
        for c in COUNTRIES:
            print(f"Kraj: {c}")
            progress["country"] = c
            fetch_country(c, cutoff, all_rows, progress,
                          resume_before=resume_points.get(c), token=load_token(c))
    finally:
        # zawsze zapisz to, co udało się zebrać - także przy Ctrl+C / wyjątku
        EVENTS_OUT.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(EVENTS, columns=["time", "empty_in_row", "outcome"]).to_csv(EVENTS_OUT, index=False)
        rec = [e["empty_in_row"] for e in EVENTS if e["outcome"] == "recovered"]
        print(f"Serie pustych paczek zakończone sukcesem: {len(rec)}, najdłuższa (R_max): {max(rec, default=0)}")

        if all_rows:
            df = to_df(all_rows)
            OUT.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(OUT, index=False, encoding="utf-8")
            # checkpoint zostaje (na razie nie usuwamy) i odpowiada stanowi OUT
            df.to_csv(CHECKPOINT, index=False, encoding="utf-8")
            save_token(progress["country"], progress["token"])

            no_text = (df["text"].fillna("").str.strip() == "").sum()
            print(f"Zapisano {len(df)} opinii ({df.date.min():%Y-%m-%d} – {df.date.max():%Y-%m-%d}) -> {OUT}")
            print(f"  w tym bez tekstu (same gwiazdki): {no_text} ({no_text / len(df):.1%})")

            # zasięg = najstarsza zeskanowana data (także ta poniżej cutoffu, której nie ma w danych)
            oldest = progress["oldest"] if progress["oldest"] is not None else df.date.min()
            reached = oldest <= cutoff
            status = "OK - osiągnięto cutoff" if reached else "UWAGA - NIE osiągnięto cutoffu 3 lat"
            print(f"  zasięg skanowania: do {oldest:%Y-%m-%d} (cutoff: {cutoff:%Y-%m-%d}) [{status}]")
        else:
            print("Brak pobranych danych - przerywam zapis.")


if __name__ == "__main__":
    main()
