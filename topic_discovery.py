"""Odkrywanie tematow w negatywnych recenzjach (topic modeling) - pomocniczo, do
ulozenia slownika kategorii w problem_categories.py.

Metoda: TF-IDF (slowa + bigramy) i NMF (non-negative matrix factorization).
NMF przy stalym seedzie daje powtarzalne tematy, a kazdy temat to lista slow
o najwiekszych wagach - latwo go nazwac. Recenzje bardzo krotkie (< MIN_WORDS slow)
sa pomijane: "worst app ever" nie niesie informacji, o jaki problem chodzi.

Wynik: lista tematow z top slowami i przykladowymi recenzjami (konsola + CSV),
udzial tematow w kolejnych kwartalach (dominujacy temat recenzji).

Uzycie: python topic_discovery.py [LICZBA_TEMATOW]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from opinion_trends import IN, TABLE_DIR, is_negative

SEED = 42
N_TOPICS = 20        # domyslna liczba tematow - warto sprawdzic kilka wartosci (np. 12, 20, 30)
SAMPLE_N = 80_000    # losowa proba negatywnych recenzji (cala populacja liczy sie dlugo)
MIN_WORDS = 6        # pomijamy krotkie recenzje
MAX_FEATURES = 8000
TOP_TERMS = 15
N_EXAMPLES = 5

# negacje zostaja - "not working", "can't skip" to sedno problemu
STOPWORDS = sorted((ENGLISH_STOP_WORDS - {"not", "no", "cannot", "nothing", "off"})
                   | {"app", "spotify", "music", "song", "songs", "just", "like", "really", "im", "dont",
                      "doesnt", "didnt", "cant", "wont", "ive", "use", "using", "even", "get", "got"})


def load() -> pd.DataFrame:
    print(f"Wczytuje {IN} ...", flush=True)
    df = pd.read_csv(IN, usecols=["date", "rating", "text"], parse_dates=["date"])
    df = df.dropna(subset=["text"])
    df = df[is_negative(df)]
    df = df[df["text"].str.split().str.len() >= MIN_WORDS]
    print(f"  negatywne recenzje >= {MIN_WORDS} slow: {len(df)}", flush=True)
    if len(df) > SAMPLE_N:
        df = df.sample(n=SAMPLE_N, random_state=SEED)
    df["quarter"] = df["date"].dt.to_period("Q")
    return df.reset_index(drop=True)


def fit(texts: pd.Series, n_topics: int):
    vec = TfidfVectorizer(stop_words=STOPWORDS, ngram_range=(1, 2), min_df=20, max_df=0.5,
                          max_features=MAX_FEATURES, sublinear_tf=True,
                          # apostrofy usuwane, zeby "can't" i "cant" byly tym samym slowem
                          preprocessor=lambda t: t.lower().replace("'", "").replace("’", ""))
    X = vec.fit_transform(texts)
    nmf = NMF(n_components=n_topics, init="nndsvda", random_state=SEED, max_iter=400)
    W = nmf.fit_transform(X)  # recenzja x temat
    return vec.get_feature_names_out(), nmf.components_, W


def describe(terms, H, W, texts: pd.Series) -> pd.DataFrame:
    dominant = W.argmax(axis=1)
    has_topic = W.max(axis=1) > 0
    rows = []
    for k in range(H.shape[0]):
        top = terms[np.argsort(H[k])[::-1][:TOP_TERMS]]
        # przyklady: recenzje najsilniej przypisane do tematu, nie za dlugie
        order = np.argsort(W[:, k])[::-1]
        examples = [texts.iat[i] for i in order[:200] if len(texts.iat[i]) < 300][:N_EXAMPLES]
        rows.append({"topic": k,
                     "share_%": round(((dominant == k) & has_topic).mean() * 100, 2),
                     "top_terms": ", ".join(top),
                     "examples": " || ".join(examples)})
    return pd.DataFrame(rows).sort_values("share_%", ascending=False)


def main():
    n_topics = int(sys.argv[1]) if len(sys.argv) > 1 else N_TOPICS
    df = load()
    print(f"TF-IDF + NMF, {n_topics} tematow ...", flush=True)
    terms, H, W = fit(df["text"], n_topics)

    t = describe(terms, H, W, df["text"])
    df["topic"] = W.argmax(axis=1)
    by_quarter = pd.crosstab(df["quarter"], df["topic"], normalize="index").mul(100).round(1)

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    t.to_csv(TABLE_DIR / f"tematy_nmf_{n_topics}.csv", index=False, encoding="utf-8")
    # kazda opinia z proby z jej tematem dominujacym i waga - do recznego przejrzenia grup
    # (opinie bez zadnego slowa ze slownika maja wage 0 i nie naleza do zadnego tematu)
    df["weight"] = W.max(axis=1).round(4)
    df.loc[df["weight"] == 0, "topic"] = -1
    df.sort_values(["topic", "weight"], ascending=[True, False])[["topic", "weight", "rating", "text"]].to_csv(
        TABLE_DIR / f"tematy_nmf_{n_topics}_opinie.csv", index=False, encoding="utf-8-sig")
    by_quarter.to_csv(TABLE_DIR / f"tematy_nmf_{n_topics}_kwartalnie.csv", encoding="utf-8")

    for _, r in t.iterrows():
        print(f"\n[{r['topic']:>2}] {r['share_%']:5.1f}%  {r['top_terms']}")
        for ex in r["examples"].split(" || ")[:3]:
            print(f"       - {ex[:160]}")
    print(f"\nUdzial tematow (dominujacy temat) per kwartal [%]:\n{by_quarter.to_string()}")
    print(f"\nTabele -> {TABLE_DIR}/tematy_nmf_{n_topics}*.csv")


if __name__ == "__main__":
    main()
