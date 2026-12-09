"""Analiza Pareto kategorii problemow w opiniach negatywnych.

Opinia moze nalezec do kilku kategorii, wiec podstawa jest liczba przypisan kategorii
(suma po kategoriach), a nie liczba opinii. Grupa "inne" (brak konkretnego problemu) jest
pominieta - nie wskazuje obszaru do poprawy. Pominieto tez churning_users: na diagramie Ishikawy
rezygnacja jest skutkiem, a Pareto porzadkuje przyczyny. Slupki: udzial kategorii w przypisaniach [%],
linia: udzial skumulowany [%]; obie wielkosci na jednej osi 0-100%.

Wynik dla calego okresu (wykres) i, do porownania, dla ostatnich 4 pelnych kwartalow (tabela),
bo w calym okresie duza wage ma fala z IV kwartalu 2023 r.

Uzycie: python pareto.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from opinion_trends import (FIG_DIR, IN, TABLE_DIR, TEXT_WIDTH, THESIS_BAR_COLOR, THESIS_GRID, THESIS_STYLE,
                            is_negative)
from problem_categories import CATEGORIES, categorize

PARETO_LEVEL = 80  # [%] klasyczny prog zasady Pareto
LAST_QUARTERS = ["2025Q3", "2025Q4", "2026Q1", "2026Q2"]  # ostatnie 4 pelne kwartaly (2026Q3 niepelny)


# rezygnacja z uslugi to na diagramie Ishikawy (rys. 3.3) skutek, a nie przyczyna - poza rankingiem przyczyn
CAUSES = [k for k in CATEGORIES if k != "churning_users"]


def pareto(d: pd.DataFrame) -> pd.DataFrame:
    counts = d[CAUSES].sum().sort_values(ascending=False)
    t = pd.DataFrame({"przypisania": counts, "udzial_%": counts / counts.sum() * 100})
    t["skumulowany_%"] = t["udzial_%"].cumsum()
    t["opinie_negatywne_%"] = counts / len(d) * 100 
    return t.round(1)


df = pd.read_csv(IN, usecols=["date", "rating", "text"], parse_dates=["date"])
df = categorize(df[is_negative(df)].copy())
df["quarter"] = df["date"].dt.to_period("Q").astype(str)

full = pareto(df)
recent = pareto(df[df["quarter"].isin(LAST_QUARTERS)])
TABLE_DIR.mkdir(parents=True, exist_ok=True)
full.to_csv(TABLE_DIR / "pareto_kategorie.csv", encoding="utf-8")
recent.to_csv(TABLE_DIR / "pareto_kategorie_ostatnie_4_kw.csv", encoding="utf-8")
pd.set_option("display.width", 200)
print(f"Caly okres ({len(df)} opinii negatywnych):\n{full.to_string()}")
print(f"\nOstatnie 4 pelne kwartaly {LAST_QUARTERS[0]}-{LAST_QUARTERS[-1]}:\n{recent.to_string()}")

# wykres: caly okres
SHORT = {"free_v": "Wersja bezpłatna", "ads": "Reklamy", "bugs": "Błędy", "premium_v": "Cena Premium",
         "lyrics_problems": "Teksty utworów", "recommendations": "Rekomendacje", "ui_issues": "Interfejs",
         "shuffle_issues": "Losowe odtwarzanie", "missed_functionalities": "Brakujące funkcje",
         "queue_issues": "Kolejka", "bluetooth": "Urządzenia", "controversies": "Kontrowersje",
         "payment_issues": "Płatności", "ai_generated": "Treści AI"}
labels = [SHORT[k] for k in full.index]
x = np.arange(len(full))
n_top = int((full["skumulowany_%"] < PARETO_LEVEL).sum()) + 1  # kategorie do przekroczenia progu 80%
with plt.rc_context(THESIS_STYLE):
    # lewa os - liczba przypisan (slupki),
    # prawa os - udzial skumulowany [%] (linia), prog 80%
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH, 3.6))
    # odcien = grupa z diagramu Ishikawy (rys. 3.3)
    GROUPS = {"Monetyzacja": (["free_v", "ads", "premium_v", "payment_issues"], "#4d4d4d"),
              "Działanie aplikacji": (["bugs", "ui_issues", "queue_issues", "shuffle_issues"], "#a6a6a6"),
              "Pozostałe grupy": ([], "#f2f2f2")}
    group_of = {k: g for g, (keys, _) in GROUPS.items() for k in keys}
    colors = [GROUPS[group_of.get(k, "Pozostałe grupy")][1] for k in full.index]
    counts = full["przypisania"]
    ax.bar(x, counts, width=0.7, color=colors, edgecolor="black", linewidth=0.6, zorder=2)
    for i, (n, p) in enumerate(zip(counts, full["udzial_%"])):
        ax.text(i, n + counts.max() * 0.015, f"{p:.1f}%".replace(".", ","), ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0, counts.max() * 1.15)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v / 1000:.0f}")
    ax.set_ylabel("Liczba przypisań [tys.]")
    ax.set_xticks(x, labels, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.6, len(full) - 0.4)
    ax.spines[["top"]].set_visible(False)
    ax.tick_params(axis="x", length=0)
    ax2 = ax.twinx()
    ax2.plot(x, full["skumulowany_%"], color="black", linewidth=1.2, marker="o", markersize=3.5, zorder=3)
    ax2.axhline(PARETO_LEVEL, color="black", linewidth=0.6, linestyle="--")
    ax2.set_ylim(0, 105)
    ax2.set_yticks(range(0, 101, 20))
    ax2.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax2.set_ylabel("Udział skumulowany")
    ax2.spines[["top"]].set_visible(False)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=c, ec="black", lw=0.6) for _, c in GROUPS.values()],
              labels=list(GROUPS), loc="center right", bbox_to_anchor=(0.98, 0.45), fontsize=9)
    FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(FIG_DIR / "pareto_kategorie.png", dpi=300, bbox_inches="tight")
print(f"\nWykres -> {FIG_DIR / 'pareto_kategorie.png'}  (kategorie do progu {PARETO_LEVEL}%: {n_top})")
