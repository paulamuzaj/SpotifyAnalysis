"""Dlugosc opinii a ocena: rozklad liczby slow dla ocen 1-5 (wykres pudelkowy) i tabela.

Wynik: figures/dlugosc_recenzji.png, data/processed/dlugosc_recenzji.csv
Uzycie: python review_length.py
"""
import matplotlib.pyplot as plt
import pandas as pd

from opinion_trends import FIG_DIR, IN, TABLE_DIR, TEXT_WIDTH, THESIS_BAR_COLOR, THESIS_STYLE

RATINGS = [1, 2, 3, 4, 5]

# 1. Wczytanie opinii z trescia i liczba slow (tokeny rozdzielone spacjami)
df = pd.read_csv(IN, usecols=["rating", "text"])
df = df[df["text"].fillna("").str.strip() != ""].copy()
df["words"] = df["text"].str.split().str.len()

# 2. Tabela: liczba opinii, mediana i kwartyle liczby slow dla kazdej oceny
g = df.groupby("rating")["words"]
table = pd.DataFrame({"n": g.size(), "median_words": g.median(), "q1_words": g.quantile(0.25),
                      "q3_words": g.quantile(0.75), "mean_words": g.mean().round(1)}).reindex(RATINGS)
TABLE_DIR.mkdir(parents=True, exist_ok=True)
table.to_csv(TABLE_DIR / "dlugosc_recenzji.csv", encoding="utf-8")
print(table.to_string())

# 3. Wykres pudelkowy: kreska = mediana, pudelko = kwartyle, wasy = 1,5 x IQR, bez wartosci odstajacych
with plt.rc_context(THESIS_STYLE):
    fig, ax = plt.subplots(figsize=(0.7 * TEXT_WIDTH, 3.2))
    ax.boxplot([df.loc[df["rating"] == r, "words"] for r in RATINGS], tick_labels=[str(r) for r in RATINGS],
               showfliers=False, widths=0.55, patch_artist=True,
               boxprops={"facecolor": THESIS_BAR_COLOR, "edgecolor": "black", "linewidth": 0.8},
               medianprops={"color": "black", "linewidth": 1.6},
               whiskerprops={"color": "black", "linewidth": 0.8}, capprops={"color": "black", "linewidth": 0.8})
    for i, r in enumerate(RATINGS, start=1):
        ax.text(i + 0.33, table.at[r, "median_words"], f"{table.at[r, 'median_words']:.0f}", va="center")
    ax.set_xlim(0.5, 5.8)
    ax.set_ylabel("Liczba słów w opinii")
    ax.set_xlabel("Ocena (liczba gwiazdek)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="x", length=0)
    FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(FIG_DIR / "dlugosc_recenzji.png", dpi=300, bbox_inches="tight")
print(f"\nWykres -> {FIG_DIR / 'dlugosc_recenzji.png'}")
