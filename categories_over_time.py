"""udzial wybranych kategorii problemow w opiniach negatywnych miesiac po miesiacu,
z zaznaczonymi okresami wzmozonej reakcji (aktualizacje_szacowane.csv z opinion_trends.py).

Male wykresy jeden pod drugim (wspolna os czasu), kazdy z wlasna skala osi Y - kategorie roznia sie
udzialem kilkunastokrotnie, a chodzi o ksztalt zmian i zbieznosc z falami, nie o porownanie poziomow
(poziomy pokazuje mapa ciepla i Pareto). Kategorie: cztery z Pareto (80% przypisan) oraz dwie
o wyraznych jednorazowych wzrostach.

Wynik: figures/kategorie_w_czasie.png, data/processed/kategorie_miesiecznie.csv
Uzycie: python categories_over_time.py
"""
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from opinion_trends import FIG_DIR, IN, TABLE_DIR, TEXT_WIDTH, THESIS_GRID, THESIS_STYLE, is_negative, \
    partial_periods, save_thesis
from problem_categories import CATEGORIES, categorize

SHOWN = ["free_v", "ads", "bugs", "premium_v", "lyrics_problems", "controversies"]
UPDATES = TABLE_DIR / "aktualizacje_szacowane.csv"

df = pd.read_csv(IN, usecols=["date", "rating", "text"], parse_dates=["date"])
df = categorize(df[is_negative(df)].copy())
df["month"] = df["date"].dt.to_period("M")
partial = partial_periods(df, "month")
t = df[df["month"].map(lambda m: m not in partial)].groupby("month")[SHOWN].mean().mul(100)
t.round(2).to_csv(TABLE_DIR / "kategorie_miesiecznie.csv", encoding="utf-8")
waves = pd.PeriodIndex(pd.read_csv(UPDATES)["month"], freq="M")
x = t.index.to_timestamp() + pd.Timedelta(days=14)  # punkt w polowie miesiaca

with plt.rc_context(THESIS_STYLE):
    fig, axes = plt.subplots(len(SHOWN), 1, figsize=(TEXT_WIDTH, 1.25 * len(SHOWN)), sharex=True)
    for ax, k in zip(axes, SHOWN):
        for m in waves:  # okres wzmozonej reakcji - szare tlo na caly miesiac
            ax.axvspan(m.start_time, m.end_time, color="#d9d9d9", linewidth=0, zorder=0)
        ax.plot(x, t[k], color="black", linewidth=1.2, zorder=2)
        ax.set_ylim(0, t[k].max() * 1.2)
        ax.yaxis.set_major_locator(plt.MaxNLocator(3, integer=t[k].max() >= 3))
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}".replace(".", ","))
        ax.set_title(CATEGORIES[k][0], loc="left", fontsize=10, pad=2)
        ax.grid(axis="y", **THESIS_GRID)
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1].xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%m.%Y"))
    axes[-1].set_xlim(t.index[0].start_time, t.index[-1].end_time)
    fig.supylabel("Udział w opiniach negatywnych [%]", x=0.0)
    axes[0].legend(handles=[plt.Line2D([], [], color="black", linewidth=1.2),
                            plt.Rectangle((0, 0), 1, 1, color="#d9d9d9")],
                   labels=["udział kategorii w miesiącu", "okres wzmożonej reakcji"],
                   loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False)
    fig.tight_layout(h_pad=0.4)
    save_thesis(fig, FIG_DIR / "kategorie_w_czasie")
print(t.round(1).to_string())
print(f"\nWykres -> {FIG_DIR / 'kategorie_w_czasie.png'}")
