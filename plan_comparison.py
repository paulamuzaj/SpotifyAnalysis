"""W ktorej grupie (Premium czy wersja bezplatna) jest wiecej opinii negatywnych?

Google Play nie podaje planu autora, wiec plan rozpoznano z tresci opinii,
dla obu grup ta sama metoda w dwoch krokach:
  1. deklaracja wprost - autor w 1. osobie mowi, ze sam jest uzytkownikiem danej wersji
     ("I pay for premium", "as a premium user" / "I don't have premium", "I use the free version");
     classify() z plan_users.py,
  2. jesli deklaracji brak: autor opisuje funkcje dostepna tylko w danej wersji
     - Premium: "my downloaded songs", "my family plan", "charged my card", limit 15 h audiobookow,
     - bezplatna: limit pominiec, wymuszone losowe odtwarzanie, "bez Premium".
     Opinie pasujace do obu list sa pomijane (niejednoznaczne).
W obu krokach pomijane sa wzmianki w kontekscie hipotetycznym/pytaniu ("why would I pay
for premium", "unless I have premium").
Wynik: tabela opinii negatywnych w obu grupach i wykres profilu skarg.

Uzycie: python plan_comparison.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from opinion_trends import FIG_DIR, IN, TEXT_WIDTH, THESIS_BAR_COLOR, THESIS_GRID, THESIS_STYLE, TABLE_DIR, is_negative
from plan_users import classify, mentions
from problem_categories import CATEGORIES, categorize, normalize

# funkcje dostepne tylko w Premium, opisane jako uzywane przez autora (1. osoba):
# "my downloaded songs", "my family plan", "charged my card" - nie samo "bring lossless"

PREMIUM_FEATURES = (r"\b(?:my (?:downloaded |offline )?(?:downloads|downloaded (?:songs|music|playlists?|albums?)"
                    r"|offline (?:songs|music|playlists?|mode))"
                    r"|i (?:downloaded|download|have downloaded) (?:all |my |the )?(?:songs|music|playlists?|albums?)"
                    r"|my (?:family|duo|student) (?:plan|account|subscription|membership)"
                    r"|(?:charged|billed) (?:me|my)|(?:took|taking) money from my"
                    r"|(?:15|fifteen) ?(?:hours|hrs)|audiobooks? (?:hours|time|limit|cap|allowance|listening (?:time|hours|limit))"
                    r"|(?:limit|cap|hours) (?:of|on|for|to) (?:listen(?:ing)? to )?audiobooks?|audiobooks? ?\+"
                    r"|top[- ]?ups? (?:for |of |on )?(?:audiobooks?|reading|listening)|(?:reading|listening) hours)\b")
# ograniczenia wersji bezplatnej - dotycza tylko jej uzytkownikow
FREE_LIMITS = (r"\b(?:without (?:the |a |buying |paying for |getting )?premium|unless (?:you|u|i|we) (?:pay|buy|get|have)"
               r"|forc\w* (?:me |us |you |people )?(?:to )?(?:buy|get|take|pay for|use|upgrade)\w* (?:to )?premium"
               r"|skip limit|limited skips|\d+ skips|six skips|only skip|skips? (?:per|an|a|every) hour"
               r"|(?:can'?t|cannot|won'?t let me) (?:turn off|disable|stop) (?:the )?shuffle|forced shuffle"
               r"|premium (?:only|required)|need (?:to (?:buy|get|pay for) )?premium (?:to|for|just))\b")
GROUPS = {"premium": "Wersja Premium", "free": "Wersja bezpłatna"}

# 1. Wczytanie opinii i rozpoznanie planu
df = pd.read_csv(IN, usecols=["date", "rating", "text"], parse_dates=["date"])
df = df[df["text"].fillna("").str.strip() != ""].copy()
text = normalize(df["text"])
df["plan"] = classify(df)                                   # krok 1: deklaracja wprost
df["metoda"] = df["plan"].notna().map({True: "deklaracja", False: "posrednio"})
is_premium = mentions(text, PREMIUM_FEATURES)              # bez kontekstu hipotetycznego
is_free = mentions(text, FREE_LIMITS)
no_plan = df["plan"].isna()
df.loc[no_plan & is_premium & ~is_free, "plan"] = "premium"  # krok 2: opis funkcji
df.loc[no_plan & is_free & ~is_premium, "plan"] = "free"
df = df[df["plan"].isin(GROUPS)].copy()
df["negative"] = is_negative(df)

# 2. Tabela: opinie negatywne w kazdej grupie (z podzialem na metode rozpoznania)
neg = df[df["negative"]]
table = pd.crosstab(neg["plan"], neg["metoda"], margins=True, margins_name="razem").reindex(list(GROUPS))
table["udzial_%"] = (table["razem"] / table["razem"].sum() * 100).round(1)
table["negatywne_w_grupie_%"] = (df.groupby("plan")["negative"].mean() * 100).round(1)
print(table.to_string())
TABLE_DIR.mkdir(parents=True, exist_ok=True)
table.to_csv(TABLE_DIR / "wersje_uslugi.csv", encoding="utf-8")

PREMIUM_COLOR = "#808080"
FIG_DIR.mkdir(exist_ok=True)

cat = categorize(neg.copy())
profile = cat.groupby("plan")[list(CATEGORIES)].mean().mul(100).T[["free", "premium"]]
profile["roznica_pp"] = profile["premium"] - profile["free"]
profile = profile.sort_values("roznica_pp", ascending=False)  # barh rysuje od dolu -> Premium na dole
print(f"\nProfil skarg [% opinii negatywnych w grupie]:\n{profile.round(1).to_string()}")
profile.round(1).to_csv(TABLE_DIR / "wersje_profil_skarg.csv", encoding="utf-8")

n_neg = neg["plan"].value_counts()
profile = profile.drop(["free_v", "premium_v", "controversies", "ai_generated", "payment_issues"])
with plt.rc_context(THESIS_STYLE):
    y = np.arange(len(profile))
    h = 0.38
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH, 0.3 * len(profile) + 1.2))
    for off, g, color in ((h / 2, "free", THESIS_BAR_COLOR), (-h / 2, "premium", PREMIUM_COLOR)):
        ax.barh(y + off, profile[g], height=h, color=color, edgecolor="black", linewidth=0.6,
                label=f"{GROUPS[g]} (n = {n_neg[g]:,})".replace(",", " "))
    split = (profile["roznica_pp"] > 0).sum() - 0.5  # granica: przewaga Premium / przewaga wersji bezplatnej
    ax.axhline(split, color="black", linewidth=0.6, linestyle="--")
    xmax = ax.get_xlim()[1]
    ax.text(xmax, split + 0.15, "częściej w wersji bezpłatnej ↑", ha="right", va="bottom", fontsize=8)
    ax.text(xmax, split - 0.15, "częściej w wersji Premium ↓", ha="right", va="top", fontsize=8)
    ax.set_yticks(y, [CATEGORIES[k][0] for k in profile.index])
    ax.set_ylim(-0.6, len(profile) - 0.4)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.set_xlabel("Udział w opiniach negatywnych grupy")
    ax.grid(axis="x", **THESIS_GRID)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="center right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "wersje_profil_skarg.png", dpi=300)
    print(f"Wykres -> {FIG_DIR / 'wersje_profil_skarg.png'}")

validation_file = TABLE_DIR / "wersje_walidacja.csv"
if validation_file.exists():
    print(f"{validation_file} juz istnieje - nie nadpisuje recznych oznaczen")
else:
    sample = df.groupby(["plan", "metoda"]).sample(25, random_state=0)
    sample.assign(poprawny="")[["plan", "metoda", "rating", "text", "poprawny"]].to_csv(
        validation_file, index=False, encoding="utf-8-sig")
    print(f"Proba do walidacji -> {validation_file}")
