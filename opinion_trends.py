"""wspolne ustawienia narzedzia (zrodlo danych, definicja opinii negatywnej) oraz okresy
wzmozonej reakcji: liczba opinii negatywnych na miesiac i szacowanie miesiecy,
w ktorych pojawily sie aktualizacje aplikacji (rys. 4.1, tab. 4.1).

Aktualizacje szacowane sa na podstawie tekstu recenzji: liczymy odsetek opinii
wspominajacych o aktualizacji (UPDATE_PATTERN) w kazdym miesiacu i oznaczamy
miesiace, w ktorych ten odsetek wyraznie przekracza lokalny poziom bazowy
(mediana kroczaca z sasiednich miesiecy). Data aktualizacji w miesiacu to dzien
z najwieksza liczba takich wzmianek (suma kroczaca 7 dni). Przekroczenie poziomu
bazowego musi byc istotne (test dwumianowy, SPIKE_ALPHA). Dodatkowo, jako punkt odniesienia,
z kolumny app_version wyznaczany jest tydzien pierwszego pojawienia sie kazdej
glownej wersji (8.9, 9.0, 9.1 ...).

Uzycie: python opinion_trends.py                  # wykresy i tabele
        python opinion_trends.py --walidacja      # losuje 100 opinii z wzmianka o aktualizacji do recznej oceny
                                                  # (kolumna "dotyczy": 1 = opinia naprawde mowi o aktualizacji, 0 = nie);
                                                  # po oznaczeniu ponowne uruchomienie liczy precyzje UPDATE_PATTERN
"""
import sys
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import binom, binomtest

RAW = Path("data/raw/spotify_reviews.csv")  # surowe dane z scrape_reviews.py
IN = Path("data/processed/spotify_reviews_en.csv")  # po clean_reviews.py: z trescia, tylko po angielsku - wejscie wszystkich analiz
FIG_DIR = Path("figures")
TABLE_DIR = Path("data/processed")

NEGATIVE_RATINGS = [1, 2, 3] 
VADER_FOR_3 = False
VADER_THRESHOLD = -0.05

# wzmianki o aktualizacji (recenzje sa w jezyku angielskim, LANG="en" w scrape_reviews.py)
UPDATE_PATTERN = (
    r"\b(?:update[sd]?|updating|new version|latest version|recent version"
    r"|new (?:ui|layout|design|interface)|redesign(?:ed)?)\b"
)
BASELINE_WINDOW = 7    # miesiace (wysrodkowane) do mediany kroczacej = poziom bazowy
SPIKE_RATIO = 1.25     # miesiac = aktualizacja, gdy odsetek wzmianek >= 1.25 x poziom bazowy
# ...i wzrost jest istotny: test dwumianowy (jednostronny) liczby wzmianek wzgledem poziomu bazowego.
# Przy malej liczbie wzmianek (np. proba warstwowa) sam stosunek 1.25 lapie przypadkowe wahania
SPIKE_ALPHA = 0.05
MIN_VERSION_WEEKLY = 300  # wersja "pojawia sie", gdy w danym tygodniu ma >= tylu recenzji

TEXT_WIDTH = 15.5 / 2.54  # [cale]
THESIS_STYLE = {"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                "mathtext.fontset": "stix", "font.size": 10, "axes.labelsize": 10,
                "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
                "legend.frameon": False, "text.color": "black", "axes.labelcolor": "black",
                "axes.edgecolor": "black", "axes.linewidth": 0.8,
                "xtick.color": "black", "ytick.color": "black"}
THESIS_BAR_COLOR = "#e0e0e0"  
THESIS_GRID = {"color": "#b3b3b3", "linewidth": 0.5, "linestyle": (0, (4, 3)), "zorder": 0}


def thousands(v, _=None) -> str:
    return f"{int(v):,}".replace(",", " ")


def save_thesis(fig, out: Path) -> None:
    """Zapis wykresu do pracy: PNG, 300 dpi."""
    fig.savefig(out.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def vader_for_3() -> bool:
    return VADER_FOR_3 and 3 in NEGATIVE_RATINGS


def negative_label() -> str:
    """Np. [1, 2, 3] -> "1–3★", [1, 3] -> "1+3★", z VADER -> "1–2★ + 3★ (VADER ≤ −0,05)"."""
    r = sorted(x for x in NEGATIVE_RATINGS if not (vader_for_3() and x == 3))
    if len(r) >= 2 and r == list(range(r[0], r[-1] + 1)):
        label = f"{r[0]}–{r[-1]}★"
    else:
        label = "+".join(map(str, r)) + "★"
    return label + " + 3★ (VADER ≤ −0,05)" if vader_for_3() else label


def is_negative(df: pd.DataFrame) -> pd.Series:
    """Maska opinii negatywnych: ocena z NEGATIVE_RATINGS, a przy VADER_FOR_3 ocena 3
    tylko z ujemnym wskaznikiem compound. VADER liczony jest tylko dla ocen 3."""
    neg = df["rating"].isin(NEGATIVE_RATINGS)
    if not vader_for_3():
        return neg
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    analyzer = SentimentIntensityAnalyzer()
    three = df["rating"] == 3
    compound = df.loc[three, "text"].fillna("").map(lambda t: analyzer.polarity_scores(t)["compound"])
    neg.loc[three] = compound <= VADER_THRESHOLD
    return neg


def load() -> pd.DataFrame:
    print(f"Wczytuje {IN} ...", flush=True)
    df = pd.read_csv(IN, usecols=["date", "rating", "text", "app_version"], parse_dates=["date"])
    df["month"] = df["date"].dt.to_period("M")
    df["negative"] = is_negative(df)
    df["mentions_update"] = df["text"].fillna("").str.contains(UPDATE_PATTERN, case=False, regex=True)
    print(f"  {len(df)} recenzji, {df['date'].min():%Y-%m-%d} - {df['date'].max():%Y-%m-%d}", flush=True)
    return df


def partial_periods(df: pd.DataFrame, col: str) -> set:
    """Pierwszy i ostatni okres sa zwykle niepelne (cutoff i dzien uruchomienia skryptu)."""
    first, last = df["date"].min(), df["date"].max()
    out = set()
    if first > df[col].min().start_time + pd.Timedelta(days=1):
        out.add(df[col].min())
    if last < df[col].max().end_time - pd.Timedelta(days=1):
        out.add(df[col].max())
    return out


# miesiace i aktualizacje

def monthly_table(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("month")
    t = pd.DataFrame({
        "n_all": g.size(),
        "n_negative": g["negative"].sum(),
        "n_update_mentions": g["mentions_update"].sum(),
    }).fillna(0).astype(int)
    t["negative_%"] = (t["n_negative"] / t["n_all"] * 100).round(2)
    t["update_mentions_%"] = (t["n_update_mentions"] / t["n_all"] * 100).round(3)

    baseline = t["update_mentions_%"].rolling(BASELINE_WINDOW, center=True, min_periods=3).median()
    t["update_baseline_%"] = baseline.round(3)
    t["update_ratio"] = (t["update_mentions_%"] / baseline).round(3)
    # P(X >= k) dla X ~ Bin(n_all, poziom bazowy)
    t["update_p"] = binom.sf(t["n_update_mentions"] - 1, t["n_all"], baseline / 100).round(4)
    t["update_detected"] = (t["update_ratio"] >= SPIKE_RATIO) & (t["update_p"] < SPIKE_ALPHA)
    return t


def estimate_update_dates(df: pd.DataFrame, monthly: pd.DataFrame) -> pd.DataFrame:
    """Dla kazdego oznaczonego miesiaca: dzien z najwieksza suma wzmianek z 7 dni."""
    daily = df[df["mentions_update"]].set_index("date").resample("D").size()
    rolling = daily.rolling(7, center=True, min_periods=1).sum()
    # wersja (build) aplikacji: najczestsza wsrod opinii wspominajacych o aktualizacji +-3 dni od szacowanej
    # daty; data pierwszej opinii z ta wersja = przyblizona data wydania (dla 8 z 9 wersji z lat 2025-2026
    # zgodna z data publikacji pliku APK w serwisie APKMirror z dokladnoscia do 4 dni)
    first_seen = df.dropna(subset=["app_version"]).groupby("app_version")["date"].min()
    mentions = df[df["mentions_update"]].dropna(subset=["app_version"])
    rows = []
    for month in monthly.index[monthly["update_detected"]]:
        window = rolling[month.start_time:month.end_time]
        if window.empty:
            continue
        peak = window.idxmax().normalize()
        near = mentions[(mentions["date"] >= peak - pd.Timedelta(days=3)) & (mentions["date"] < peak + pd.Timedelta(days=4))]
        build = near["app_version"].mode().iat[0] if len(near) else None
        rows.append({"month": str(month), "estimated_date": peak,
                     "app_version": build,
                     "version_first_seen": first_seen[build].normalize() if build else None,
                     "update_mentions_%": monthly.at[month, "update_mentions_%"],
                     "baseline_%": monthly.at[month, "update_baseline_%"],
                     "ratio": monthly.at[month, "update_ratio"]})
    return pd.DataFrame(rows)


def major_version_releases(df: pd.DataFrame) -> pd.DataFrame:
    """Pierwszy tydzien, w ktorym glowna wersja (X.Y) ma >= MIN_VERSION_WEEKLY recenzji
    (data = koniec tygodnia). Prog odsiewa pojedyncze recenzje z nietypowych/starych buildow."""
    v = df.dropna(subset=["app_version"]).copy()
    v["major"] = v["app_version"].str.extract(r"^(\d+\.\d+)", expand=False)
    weekly = v.groupby(["major", pd.Grouper(key="date", freq="W")]).size()
    weekly = weekly[weekly >= MIN_VERSION_WEEKLY].reset_index()
    first = weekly.groupby("major")["date"].min().sort_values()
    # licza sie tylko wersje nowsze od kazdej wczesniej widzianej - starsze buildy
    # (np. 8.5-8.7 w 10.2023) przekraczaja prog tylko przy fali recenzji, nie przy wydaniu
    as_tuple = lambda s: tuple(map(int, s.split(".")))
    newest, keep = None, []
    for major, date in first.items():
        if newest is None or as_tuple(major) > newest:
            keep.append(major)
            newest = as_tuple(major)
    first = first[keep]
    # wersje obecne juz na poczatku danych nie maja widocznej daty wydania
    first = first[first > df["date"].min().normalize() + pd.Timedelta(days=7)]
    return first.rename("first_seen").reset_index()


def plot_monthly(t: pd.DataFrame, updates: pd.DataFrame, versions: pd.DataFrame,
                 partial: set, out: Path) -> None:
    """Gora: liczba opinii negatywnych w miesiacu. Dol: odsetek opinii o aktualizacji, poziom
    bazowy i wykryte miesiace. Linie pionowe: szacowane daty aktualizacji i wersje glowne.
    Daty szczegolowo podaje tabela w pracy (aktualizacje_szacowane.csv)."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    mid = [p.start_time + pd.Timedelta(days=14) for p in t.index]
    with plt.rc_context(THESIS_STYLE):
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(TEXT_WIDTH, 5.4), sharex=True,
                                       gridspec_kw={"height_ratios": [1, 1.3], "hspace": 0.08})
        colors = ["white" if p in partial else THESIS_BAR_COLOR for p in t.index]
        ax1.bar(mid, t["n_negative"], width=24, color=colors, edgecolor="black", linewidth=0.5, zorder=2)
        ax1.yaxis.set_major_formatter(thousands)
        ax1.set_ylabel("Opinie negatywne")
        ax1.set_ylim(0, t["n_negative"].max() * 1.2)

        ax2.plot(mid, t["update_mentions_%"], color="black", linewidth=1, marker="o", markersize=3,
                 markerfacecolor="white", zorder=3)
        ax2.plot(mid, t["update_baseline_%"], color="#6e6e6e", linewidth=1, linestyle="--", zorder=2)
        flagged = t[t["update_detected"]]
        ax2.scatter([p.start_time + pd.Timedelta(days=14) for p in flagged.index],
                    flagged["update_mentions_%"], s=28, color="black", zorder=4)
        ax2.set_ylabel("Opinie o aktualizacji [%]")
        ax2.set_ylim(0, t["update_mentions_%"].max() * 1.15)

        for ax in (ax1, ax2):
            for d in updates["estimated_date"]:
                ax.axvline(d, color="black", linewidth=0.6, zorder=1)
            for d in versions["first_seen"]:
                ax.axvline(d, color="black", linewidth=0.8, linestyle=":", zorder=1)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", **THESIS_GRID)
        for _, row in versions.iterrows():
            ax1.text(row["first_seen"], ax1.get_ylim()[1], f" v{row['major']}", va="top", ha="left")

        fig.legend(handles=[
            Patch(facecolor=THESIS_BAR_COLOR, edgecolor="black", linewidth=0.5, label="miesiąc pełny"),
            Patch(facecolor="white", edgecolor="black", linewidth=0.5, label="miesiąc niepełny"),
            Line2D([], [], color="black", linewidth=1, marker="o", markersize=3, markerfacecolor="white",
                   label="odsetek opinii o aktualizacji"),
            Line2D([], [], color="#6e6e6e", linewidth=1, linestyle="--",
                   label=f"poziom bazowy (mediana z {BASELINE_WINDOW} mies.)"),
            Line2D([], [], color="black", marker="o", linestyle="", markersize=5,
                   label="okres wzmożonej reakcji"),
            Line2D([], [], color="black", linewidth=0.6, label="szacowana data aktualizacji"),
            Line2D([], [], color="black", linewidth=0.8, linestyle=":",
                   label="pojawienie się wersji głównej")],
            loc="upper left", bbox_to_anchor=(0.0, 0.03), ncol=2)

        ax2.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
        ax2.xaxis.set_minor_locator(mdates.MonthLocator())
        ax2.xaxis.set_major_formatter(mdates.DateFormatter("%m.%Y"))
        plt.setp(ax2.get_xticklabels(), rotation=45, ha="right")
        save_thesis(fig, out)


UPDATE_VALIDATION_FILE = TABLE_DIR / "walidacja_aktualizacje.csv"
UPDATE_VALIDATION_N = 100


def validate_updates() -> None:
    """Precyzja UPDATE_PATTERN: odsetek wylosowanych wzmianek, ktore naprawde dotycza aktualizacji."""
    if not UPDATE_VALIDATION_FILE.exists():
        df = pd.read_csv(IN, usecols=["review_id", "date", "rating", "text"])
        df = df[df["text"].fillna("").str.contains(UPDATE_PATTERN, case=False, regex=True)]
        sample = df.sample(UPDATE_VALIDATION_N, random_state=42).sort_values("date").assign(dotyczy="")
        sample.to_csv(UPDATE_VALIDATION_FILE, index=False, encoding="utf-8-sig")
        print(f"Proba {len(sample)} z {len(df)} wzmianek -> {UPDATE_VALIDATION_FILE}; wpisz 1/0 w kolumnie dotyczy")
        return
    v = pd.read_csv(UPDATE_VALIDATION_FILE, keep_default_na=False)
    v = v[v["dotyczy"].astype(str).str.strip() != ""]
    k, n = int(v["dotyczy"].astype(int).sum()), len(v)
    ci = binomtest(k, n).proportion_ci()  # 95% przedzial Cloppera-Pearsona
    print(f"Precyzja wzmianek o aktualizacji: {k}/{n} = {k / n:.2f} (95% CI {ci.low:.2f}-{ci.high:.2f})")


def main():
    if "--walidacja" in sys.argv:
        return validate_updates()
    df = load()
    FIG_DIR.mkdir(exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    m = monthly_table(df)
    updates = estimate_update_dates(df, m)
    versions = major_version_releases(df)
    m.to_csv(TABLE_DIR / "opinie_miesiecznie.csv", encoding="utf-8")
    updates.to_csv(TABLE_DIR / "aktualizacje_szacowane.csv", index=False, encoding="utf-8")
    plot_monthly(m, updates, versions, partial_periods(df, "month"), FIG_DIR / "okresy_wzmozonej_reakcji")

    print("\nOszacowane aktualizacje (wzmianki w tekscie):")
    print(updates.to_string(index=False) if not updates.empty else "  brak")
    print("\nPierwsze pojawienie sie wersji glownych (app_version):")
    print(versions.to_string(index=False))
    print(f"\nWykresy -> {FIG_DIR}/, tabele -> {TABLE_DIR}/")


if __name__ == "__main__":
    main()
