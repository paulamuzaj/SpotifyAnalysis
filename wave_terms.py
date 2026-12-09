"""Co wyroznia fale negatywnych opinii: porownanie slow i fraz (1- i 2-wyrazowych)
w negatywnych recenzjach z okresu fali z negatywnymi recenzjami z okresu bazowego.

Okres bazowy = negatywne recenzje od BASELINE_START, bez miesiecy oznaczonych przez
detektor aktualizacji (data/processed/aktualizacje_szacowane.csv) i bez samej fali.

Uzycie: python wave_terms.py [START KONIEC]   (np. 2024-12-01 2024-12-31)
"""
import math
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

from opinion_trends import IN, TABLE_DIR, UPDATE_PATTERN, is_negative

WAVE = ("2023-09-22", "2023-12-31")  # domyslnie: fala z poczatku okresu (pocz. danych - koniec 2023 Q4)
BASELINE_START = "2024-04-01"       
UPDATES = TABLE_DIR / "aktualizacje_szacowane.csv"

MIN_DOCS_WAVE = 50 
PRIOR_SIZE = 1000   
MIN_RATIO = 2.0      
UPDATE_WORDS = ("new", "recent", "latest")

# stopwords bez negacji - "can't skip", "not working" maja zostac jako frazy
STOPWORDS = set("""
a about above after again all am an and any are as at be because been before being below
between both but by could did do does doing down during each few for from further had has
have having he her here hers herself him himself his how i i'm i've i'd i'll if in into is it
it's its itself just let's me more most my myself now of off on once only or other our ours
ourselves out over own same she should so some such than that that's the their theirs them
themselves then there there's these they they're this those through to too under until up
very was we we're were what when where which while who whom why will with would you you're
your yours yourself yourselves also get got even still really much one ve ll re im
""".split())

TOKEN_RE = re.compile(r"[a-z][a-z']*")


def terms(text: str) -> set[str]:
    """Zbior slow i bigramow w recenzji (bez stopwords; bigramy tylko z sasiednich slow)."""
    tokens = [t.strip("'") for t in TOKEN_RE.findall(text.lower().replace("’", "'"))]
    keep = [t if t and t not in STOPWORDS and len(t) > 1 else None for t in tokens]
    out = {t for t in keep if t}
    out.update(f"{a} {b}" for a, b in zip(keep, keep[1:]) if a and b)
    return out


def doc_freq(texts: pd.Series) -> Counter:
    c = Counter()
    for t in texts:
        c.update(terms(t))
    return c


def load() -> pd.DataFrame:
    print(f"Wczytuje {IN} ...", flush=True)
    df = pd.read_csv(IN, usecols=["date", "rating", "text"], parse_dates=["date"])
    df = df[df["text"].fillna("").str.strip() != ""]
    df = df[is_negative(df)]
    df["month"] = df["date"].dt.to_period("M")
    return df


def split(df: pd.DataFrame, start: str, end: str) -> tuple[pd.Series, pd.Series]:
    start, end = pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(days=1)
    in_wave = (df["date"] >= start) & (df["date"] < end)

    flagged = set()
    if UPDATES.exists():
        flagged = set(pd.PeriodIndex(pd.read_csv(UPDATES)["month"], freq="M"))
    base = (df["date"] >= pd.Timestamp(BASELINE_START)) & ~in_wave & ~df["month"].isin(flagged)
    excluded = sorted(str(m) for m in flagged if m.start_time >= pd.Timestamp(BASELINE_START))
    print(f"  fala: {in_wave.sum()} recenzji, okres bazowy: {base.sum()} recenzji "
          f"(od {BASELINE_START}, bez miesiecy z aktualizacja: {', '.join(excluded) or 'brak'})", flush=True)
    return df.loc[in_wave, "text"], df.loc[base, "text"]


def log_odds(wave: Counter, base: Counter, n_wave_docs: int, n_base_docs: int) -> pd.DataFrame:
    """Monroe i in. (2008), wzor 22: delta = log-odds(fala) - log-odds(baza), z = delta / sqrt(var)."""
    n1, n2 = sum(wave.values()), sum(base.values())
    total = n1 + n2
    rows = []
    for w, y1 in wave.items():
        if y1 < MIN_DOCS_WAVE:
            continue
        y2 = base.get(w, 0)
        a = PRIOR_SIZE * (y1 + y2) / total
        delta = (math.log((y1 + a) / (n1 + PRIOR_SIZE - y1 - a))
                 - math.log((y2 + a) / (n2 + PRIOR_SIZE - y2 - a)))
        z = delta / math.sqrt(1 / (y1 + a) + 1 / (y2 + a))
        rows.append({"term": w, "z": round(z, 2),
                     "n_wave": y1, "n_base": y2,
                     "wave_%": round(y1 / n_wave_docs * 100, 2),
                     "base_%": round(y2 / n_base_docs * 100, 2)})
    t = pd.DataFrame(rows).sort_values("z", ascending=False).reset_index(drop=True)
    t["ratio"] = (t["wave_%"] / t["base_%"].where(t["base_%"] > 0)).round(1)
    about_update = t["term"].str.contains(UPDATE_PATTERN, regex=True) | t["term"].isin(UPDATE_WORDS)
    t["on_plot"] = (t["z"] > 0) & ~about_update & (t["ratio"].isna() | (t["ratio"] >= MIN_RATIO))
    return t


def main():
    start, end = sys.argv[1:3] if len(sys.argv) >= 3 else WAVE
    slug = f"{pd.Timestamp(start):%Y%m%d}_{pd.Timestamp(end):%Y%m%d}"

    df = load()
    wave_texts, base_texts = split(df, start, end)
    print("  licze frazy ...", flush=True)
    t = log_odds(doc_freq(wave_texts), doc_freq(base_texts), len(wave_texts), len(base_texts))

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    t.to_csv(TABLE_DIR / f"fala_{slug}_frazy.csv", index=False, encoding="utf-8")

    pd.set_option("display.width", 140)
    print(f"\nNadreprezentowane w fali (top 40):\n{t.head(40).to_string(index=False)}")
    print(f"\nNiedoreprezentowane w fali (top 15):\n{t.tail(15).iloc[::-1].to_string(index=False)}")
    print(f"\nTabela -> {TABLE_DIR / f'fala_{slug}_frazy.csv'}")


if __name__ == "__main__":
    main()
