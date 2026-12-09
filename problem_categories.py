"""Kategorie problemow w negatywnych recenzjach, kwartalnie.

Slownik kategorii (regex) ulozony na podstawie tematow z topic_discovery.py (NMF)
i czestosci wzorcow w recenzjach 1-3 gwiazdki. Recenzja moze nalezec do kilku
kategorii naraz (np. ads + premium_v), wiec udzialy w kwartale nie sumuja sie
do 100%. Recenzje, ktore nie pasuja do zadnego wzorca, trafiaja do "other" -
to w duzej czesci ogolne niezadowolenie bez konkretnego problemu ("worst app ever").

Udzial liczony jest wzgledem liczby negatywnych recenzji w kwartale, a nie jako
liczba - liczba recenzji zmienia sie miedzy kwartalami ponad trzykrotnie.

Uzycie:
  python problem_categories.py                  # tabela + heatmapa
  python problem_categories.py --validate       # precision/recall (v1 i v2) na probie z stratified_sampling.py
  python problem_categories.py --validate --test  # to samo na nowej probie testowej
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from opinion_trends import (FIG_DIR, IN, TABLE_DIR, TEXT_WIDTH, THESIS_STYLE,
                            save_thesis, is_negative,
                            negative_label, partial_periods)

# klucz -> (etykieta na wykresie, wzorzec); tekst jest zamieniany na male litery,
# a apostrof typograficzny na zwykly, wiec wzorce pisane sa malymi literami z "'"
CATEGORIES = {
    # propozycje zmian - typ "feature request" (Maalej i in., 2016)
    "missed_functionalities": ("Brakujące funkcje",
                                     r"\b(?:please (?:add|bring back|make it|let us|allow|give us|consider)"
                                     r"|i wish (?:there|you|it|they|spotify|i could)"
                                     r"|would be (?:nice|great|better|cool|awesome) (?:if|to)"
                                     r"|(?:should|could|need to) (?:add|bring back|allow|let us|make it possible)"
                                     r"|feature request|add (?:an? |the )?(?:option|feature|button|ability|setting)"
                                     r"|(?:an? |the )?option to)\b"),
    # typ "bug report" (Maalej i in., 2016); problemy z logowaniem to tez nieprawidlowe dzialanie
    "bugs": ("Błędy, zawieszanie, logowanie",
             r"\b(?:crash\w*|freez\w*|froze|glitch\w*|bugs?|buggy|lags?|lagging|laggy|stuck|error\w*|black screen"
             r"|not working|doesn'?t work|won'?t (?:load|open|play|work)|keeps? (?:closing|stopping|pausing)"
             r"|stops? playing|not loading|slow|battery"
             r"|can'?t (?:log ?in|sign ?in)|(?:log ?in|login|sign ?in) (?:problem|issue|error)s?|logg\w* (?:me )?out"
             r"|lost (?:my )?account|can'?t (?:access|open|get into) (?:my )?account"
             r"|account (?:\w+ )?(?:hacked|deleted|banned|suspended|disabled|locked|not opening)"
             # v2: ogolne opisy usterek z pominietych opinii proby walidacyjnej
             r"|broken|nothing works|(?:just |it )?stops|(?:won'?t|doesn'?t|does not|didn'?t|isn'?t|is not|not) (?:even )?"
             r"(?:load\w*|open\w*|play\w*|work\w*|log ?in|connect\w*|show\w*|respond\w*)"
             r"|takes? (?:ages|forever|so long|too long) to|(?:white|blank) screen|no sound|sound (?:is )?not"
             r"|disappear\w*|(?:please |pls )?fix (?:it|this|your|the)|plays? something else)\b"),
    "ads": ("Reklamy",
            r"\b(?:ads?|adds|advert\w*|commercials?)\b"),
    # tylko cena i sytuacja placacych; samo slowo "premium" pojawia sie w prawie kazdej skardze
    # na wersje bezplatna ("lyrics only for premium"), wiec nie wystarcza (walidacja: precyzja 0,12)
    "premium_v": ("Wersja Premium, cena",
                  r"\b(?:expensive|overpriced|prices?|pricing|price (?:increase|hike)s?|cost\w*|worth (?:it|the money)"
                  r"|rip ?off|family plan|student plan|duo plan|(?:i|we) (?:pay|paid|am paying|'m paying)"
                  r"|paying (?:for|customer|user|member)s?|(?:as a|i'?m a|i have) premium"
                  r"|premium (?:user|member|subscriber|plan)s?|cancel\w* (?:my )?(?:subscription|premium))\b"),
    # opisy ograniczen wersji bezplatnej: brak wyboru utworu, losowa kolejnosc, limit pominiec,
    # funkcje przeniesione do Premium
    "free_v": ("Wersja bezpłatna i jej ograniczenia",
                r"\b(?:free (?:version|users?|account|plan|tier|mode)|non[- ]?premium|without (?:a )?premium"
                r"|(?:don'?t|do not|didn'?t) have (?:a )?premium|unless (?:you|u|i) (?:pay|buy|get|have)"
                r"|not (?:a )?premium|for free|free to use|ad[- ]supported"
                r"|only (?:on |in )?shuffle|shuffle only|forc\w* (?:to |on |into )?shuffle"
                r"|(?:turn|take|switch) off (?:the )?shuffle|always (?:on )?shuffle|have to (?:use )?shuffle"
                r"|shuffle (?:mode|play)|stuck (?:on|in) shuffle"
                r"|skips?|skipping|in order|specific songs?|songs? (?:i|we) want|(?:choose|pick|select)\w*"
                r"|removed|removing|took away|taken away|basic features?|locked|paywall\w*"
                # v2: opisy ograniczen bez slow "free"/"premium" i zadania zaplaty (z pominietych opinii)
                r"|(?:songs?|music) (?:of )?(?:my|our|your) (?:own )?choice|choice (?:music|songs?)"
                r"|(?:particular|specific|favou?rite) (?:songs?|part|parts|lines?|lyrics|artists?)"
                r"|forwa?rd|backward|rewind\w*|rewin|preview\w*|repeat|limit\w*|restriction\w*"
                r"|(?:need|needs|have to|has to|asks?|asking|forc\w*) (?:\w+ )?(?:to )?(?:pay|buy|take|get) "
                r"(?:for )?(?:the )?premium|premium (?:package|feature|for)|(?:asks?|asking) (?:for )?money"
                r"|(?:everything|all|anything) (?:is )?(?:now )?(?:paid|premium)|pay for (?:the |every |my |a )?songs?"
                r"|(?:can'?t|cannot) afford|f2p|greedy|money hungry)\b"
                r"|can'?t (?:play|listen to) (?:the|a|my|any|what|specific)"),
    # z playlistami algorytmicznymi (dawne discover_weekly, 0,1% opinii) i skargami na brak
    # roznorodnosci: ciagle te same utwory, trudno odkryc cos nowego
    "recommendations": ("Rekomendacje i odkrywanie muzyki",
                        r"\b(?:recommendations?|recommended (?:songs|music|for you)|algorithm\w*|dj|ai (?:dj|playlists?)"
                        r"|suggestions?|autoplay\w*|radio|songs? i (?:didn'?t|did not|never) (?:ask|choose|want)"
                        r"|discover weekly|release radar|daily mix\w*|daylist"
                        r"|same (?:\d+ )?(?:songs|artists|tracks|music|stuff)|nothing new|no variety|lack of variety"
                        r"|(?:discover|find)\w* (?:any )?(?:new|different) (?:music|songs?|artists?))\b"),
    # muzyka i "artysci" generowani przez AI w katalogu, brak oznaczen i filtra (od 2025 Q3, Velvet Sundown);
    # AI DJ i playlisty AI zostaja w recommendations
    "ai_generated": ("Treści generowane przez AI",
                     r"\b(?:ai[- ](?:generated|music|songs?|slop|artists?|bands?|tracks?|covers?|content)"
                     r"|(?:generated|made|created) (?:by|with|using) ai|fake (?:artists?|bands?|music)"
                     r"|velvet sundown|(?:block|filter|label|hide) (?:out )?ai"
                     # v3: sprzeciw wobec AI w katalogu opisany ogolnie (z przegladu calego zbioru)
                     r"|generative ai|gen ?ai|(?:ban|remove|stop pushing|no more) ai"
                     r"|(?:full|filled|flooded|infested) (?:of|with) ai)\b"),
    # sprzeciw wobec decyzji firmy poza produktem (reklamy ICE, inwestycje w przemysl zbrojeniowy,
    # tresci polityczne); odbiorca: zarzad i komunikacja.
    "controversies": ("Kontrowersje wokół firmy",
                      r"\b(?:politic\w*|propaganda|immigration|deportation\w*|fascis\w*|nazis?|maga|genocide"
                      r"|ice (?:ads?|agents?|recruit\w*|propaganda)|ads? (?:for|from|by) (?:the )?ice"
                      r"|(?:supports?|supporting|funds?|funding|founding) (?:ice|war|wars|genocide|military|weapons)"
                      r"|military|weapons?|helsing|daniel ek|ceo|war (?:machine|crimes?|tech)"
                      r"|unethical|ethics?|moral(?:s|ly)?|complicit"
                      # v3: zasady wynagradzania tworcow (pkt 1.3.3), sprawa Rogana/dezinformacji, zwolnienia
                      # pracownikow - decyzje firmy poza produktem (z przegladu calego zbioru)
                      r"|pay(?:ing)? (?:the |your |their |real )?artists|artists? (?:get|are|aren'?t|don'?t get|not)"
                      r" (?:paid|getting paid)|underpa\w*|royalt\w*|rogan|misinformation|disinformation"
                      r"|neil young|lay(?:ing)? ?offs?|laid off)\b"),
    # deklaracja odejscia albo wskazanie konkurencji ("youtube music is better")
    "churning_users": ("Rezygnacja, przejście do konkurencji",
                       r"\b(?:uninstall\w*|delet\w* (?:this|the) app|deleting (?:it|spotify)"
                       r"|(?:switch\w*|mov\w*|go\w*) (?:back )?to (?:youtube|yt|apple|amazon|deezer|tidal|soundcloud"
                       r"|jio|gaana|wynk|another app|other apps?|a different app)"
                       r"|cancel\w* (?:my )?(?:subscription|premium|membership)|never (?:using|use) (?:it|this|spotify) again"
                       r"|leaving spotify|bye spotify|goodbye|i'?m done"
                       r"|(?:youtube|yt) music|apple music|amazon music|deezer|tidal|soundcloud|jio ?saavn|gaana|wynk|resso"
                       # v2: odejscie bez nazwy konkurenta (z pominietych opinii)
                       r"|(?:another|other|different|alternative|better) (?:music )?(?:streaming )?(?:apps?|application|platform|service)"
                       r"|alternatives?|youtube (?:premium|is|was)|(?:shift|switch)\w* to|cancel\w*"
                       r"|(?:stop|quit) using|won'?t (?:be )?us(?:e|ing)|spotify is over)\b"),
    "bluetooth": ("Bluetooth, urządzenia, samochód",
                  r"\b(?:bluetooth|car|android auto|carplay|chromecast|speakers?|smart ?watch|wear ?os"
                  r"|tv|spotify connect|bt devices?|headphones?|earbuds?)\b"),
    "lyrics_problems": ("Teksty utworów",
                        r"\blyrics?\b"),
    # bez samego "update" - wzmianki o aktualizacji wykorzystuje osobno detektor fal (opinion_trends.py)
    "ui_issues": ("Interfejs, układ aplikacji",
                  r"\b(?:new (?:ui|layout|design|interface|look)|redesign\w*|ui|interface"
                  r"|layout|design|home ?(?:page|screen)|clutter\w*|confusing|navigat\w*|buttons?|menu)\b"),
    "queue_issues": ("Kolejka odtwarzania",
                     r"\b(?:queue\w*|up next|play next)\b"),
    # shuffle dziala zle (powtarza te same utwory, nie jest losowy, Smart Shuffle) - dotyczy tez Premium;
    # wymuszony shuffle w wersji bezplatnej zostaje w free_v. Wzmianka o shuffle + opis usterki
    "shuffle_issues": ("Losowe odtwarzanie (shuffle)",
                       r"(?s)^(?=.*\bshuffl)(?=.*(?:\bsmart shuffle|same (?:\d+ )?(?:songs?|tracks?|artists?|order)"
                       r"|not (?:random|shuffl\w*)|isn'?t (?:random|shuffl\w*)|repeat\w* (?:the )?same|over and over"
                       r"|broken|doesn'?t (?:shuffle|work)|not working|algorithm|(?:truly|actually|true|real) (?:random|shuffle)"
                       r"|only plays? (?:the )?(?:same|\d+)|keeps? (?:turning|playing|repeating)))"),
    # problemy z sama transakcja, nie poziom ceny (ten trafia do premium_v)
    "payment_issues": ("Problemy z płatnością",
                       r"\b(?:charged|overcharg\w*|refund\w*|billing|billed|auto ?pay|auto[- ]?renew\w*"
                       r"|card (?:declined|rejected|not accepted)"
                       r"|payment (?:failed|failure|declined|method|issue|problem|error)s?"
                       r"|(?:can'?t|cannot|unable to) (?:pay|make (?:a )?payment|purchase|subscribe)"
                       r"|money (?:was )?(?:deducted|debited|taken)|deducted|debited|upi|paypal|gift card|transaction\w*)\b"),
}
OTHER = "other"

VALIDATION_FILE = TABLE_DIR / "walidacja_kategorie.csv"  # tworzy stratified_sampling.py; na niej poprawiano wzorce
TEST_FILE = TABLE_DIR / "walidacja_kategorie_test.csv"   # stratified_sampling.py --test; nowa proba do oceny v2
PATTERNS_V1 = TABLE_DIR / "wzorce_kategorii_v1.json"     # wzorce sprzed poprawy - do porownania przed/po

HEAT_CMAP = LinearSegmentedColormap.from_list(
    "seq_blue", ["#f7f6f2", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])


# v2: czeste literowki sprowadzane do jednej postaci przed dopasowaniem wzorcow
TYPOS = {r"\b(?:premuim|premiun|premum|primium|premeum|premiam|primum)\b": "premium",
         r"\bad'?s\b": "ads", r"\b(?:sportify|soptify|spotfy|spotiy)\b": "spotify"}


def normalize(text: pd.Series) -> pd.Series:
    text = text.fillna("").str.lower().str.replace("’", "'", regex=False)
    for typo, fix in TYPOS.items():
        text = text.str.replace(typo, fix, regex=True)
    return text


def categorize(df: pd.DataFrame) -> pd.DataFrame:
    text = normalize(df["text"])
    for key, (_, pattern) in CATEGORIES.items():
        df[key] = text.str.contains(pattern, regex=True)
    df[OTHER] = ~df[list(CATEGORIES)].any(axis=1)
    return df


def load() -> pd.DataFrame:
    print(f"Wczytuje {IN} ...", flush=True)
    df = pd.read_csv(IN, usecols=["date", "rating", "text"], parse_dates=["date"])
    df = df[is_negative(df)].copy()
    df["quarter"] = df["date"].dt.to_period("Q")
    print(f"  {len(df)} negatywnych recenzji ({negative_label()})", flush=True)
    return df


def quarterly_table(df: pd.DataFrame) -> pd.DataFrame:
    cols = list(CATEGORIES) + [OTHER]
    g = df.groupby("quarter")
    t = g[cols].mean().mul(100).round(2).add_suffix("_%")
    t.insert(0, "n_negative", g.size())
    counts = g[cols].sum().add_prefix("n_")
    return pd.concat([t, counts], axis=1)


EFFECT = "churning_users"


def plot_heatmap(t: pd.DataFrame, overall: pd.Series, partial: set, out: Path) -> None:
    """Udzial kategorii w opiniach negatywnych w kolejnych kwartalach, ostatnia kolumna - caly
    okres. Styl pracy (Times 10 pkt, niebieska skala, bez tytulu i legendy kolorow - wartosci
    sa w komorkach). Opinia moze nalezec do kilku kategorii, wiec kolumny nie sumuja sie do 100%."""
    import textwrap
    # bez "other" - nie wskazuje problemu; jego udzial podawany w tekscie/zrodle rysunku
    # churning_users na dole, za linia: na diagramie Ishikawy to skutek, a nie przyczyna (jak w pareto.py)
    order = list(overall.drop([OTHER, EFFECT]).sort_values(ascending=False).index) + [EFFECT]
    labels = {k: v[0] for k, v in CATEGORIES.items()}
    data = np.column_stack([t[[f"{k}_%" for k in order]].T.to_numpy(), overall[order].to_numpy()])
    xlabels = [f"{p.year} Q{p.quarter}" + ("*" if p in partial else "") for p in t.index] + ["Ogółem"]
    fmt = lambda v: (f"{v:.0f}" if v >= 10 else f"{v:.1f}").replace(".", ",")

    with plt.rc_context(THESIS_STYLE):
        fig, ax = plt.subplots(figsize=(TEXT_WIDTH - 0.45, 6.6))
        vmax = np.nanmax(data)
        ax.imshow(data, cmap=HEAT_CMAP, vmin=0, vmax=vmax, aspect="auto")
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                v = data[i, j]
                ax.text(j, i, fmt(v), ha="center", va="center",
                        color="white" if v > vmax * 0.55 else "black")
        ax.set_xticks(np.arange(-0.5, data.shape[1]), minor=True)
        ax.set_yticks(np.arange(-0.5, data.shape[0]), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.5)
        ax.axvline(data.shape[1] - 1.5, color="black", linewidth=1)
        ax.axhline(data.shape[0] - 1.5, color="black", linewidth=1)
        ax.tick_params(which="both", length=0)
        ax.set_xticks(range(len(xlabels)), xlabels, rotation=45, ha="right")
        ax.set_yticks(range(len(order)), [textwrap.fill(labels[k], 24) for k in order])
        for s in ax.spines.values():
            s.set_visible(False)
        if partial:
            fig.text(0.0, -0.02, "* kwartał niepełny (początek/koniec okresu pobierania)", ha="left")
        save_thesis(fig, out)


def scores(manual: pd.Series, pred: pd.DataFrame, keys: list) -> pd.DataFrame:
    rows = []
    for k in keys:
        truth = manual.apply(lambda s: k in s)
        p = pred[k]
        tp, fp, fn = (p & truth).sum(), (p & ~truth).sum(), (~p & truth).sum()
        prec = tp / (tp + fp) if tp + fp else np.nan
        rec = tp / (tp + fn) if tp + fn else np.nan
        rows.append({"category": k, "n_manual": truth.sum(), "n_predicted": p.sum(),
                     "precision": round(prec, 2), "recall": round(rec, 2),
                     "f1": round(2 * prec * rec / (prec + rec), 2) if prec + rec else np.nan})
    return pd.DataFrame(rows).set_index("category")


def validate(path: Path) -> None:
    """Precyzja, czulosc i F1 dla wzorcow przed poprawa (v1) i po poprawie (v2) na recznie oznaczonej probie."""
    df = pd.read_csv(path, keep_default_na=False)
    df = df[df["manual"].str.strip() != ""]
    # proby losowano przed filtrem jezyka (clean_reviews.py) - opinie nie po angielsku pomijane
    df = df[df["review_id"].isin(pd.read_csv(IN, usecols=["review_id"])["review_id"])]
    if df.empty:
        raise SystemExit(f"Brak oznaczonych wierszy w {path} (kolumna manual).")
    keys = list(CATEGORIES) + [OTHER]
    manual = df["manual"].str.split(";").apply(
        lambda xs: {x.strip() for x in xs if x.strip()})  # pomija "ads;" na koncu
    unknown = set().union(*manual) - set(keys)
    if unknown:
        raise SystemExit(f"Nieznane klucze w kolumnie manual: {', '.join(sorted(unknown))}")

    text_v1 = df["text"].fillna("").str.lower().str.replace("’", "'", regex=False)
    pred_v1 = pd.DataFrame({k: text_v1.str.contains(p, regex=True)
                            for k, p in json.loads(PATTERNS_V1.read_text(encoding="utf-8")).items()})
    pred_v1[OTHER] = ~pred_v1.any(axis=1)
    t = scores(manual, pred_v1, keys).join(
        scores(manual, categorize(df.copy()), keys).drop(columns="n_manual"), lsuffix="_v1", rsuffix="_v2")
    out = TABLE_DIR / f"{path.stem}_wyniki.csv"
    t.to_csv(out, encoding="utf-8")
    print(f"Oznaczone recenzje: {len(df)} ({path})\n\n{t.to_string()}\n\n-> {out}")


def main():
    if "--validate" in sys.argv:
        return validate(TEST_FILE if "--test" in sys.argv else VALIDATION_FILE)

    df = categorize(load())
    t = quarterly_table(df)
    overall = df[list(CATEGORIES) + [OTHER]].mean().mul(100)

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(exist_ok=True)
    t.to_csv(TABLE_DIR / "kategorie_problemow_kwartalnie.csv", encoding="utf-8")
    plot_heatmap(t, overall, partial_periods(df, "quarter"), FIG_DIR / "kategorie_problemow_kwartalnie")

    pd.set_option("display.width", 200)
    print(f"\nUdzial w calym okresie [%]:\n{overall.round(2).sort_values(ascending=False).to_string()}")
    print(f"\nKwartalnie [%]:\n{t.filter(like='_%').to_string()}")
    print(f"\nTabela -> {TABLE_DIR / 'kategorie_problemow_kwartalnie.csv'}, "
          f"wykres -> {FIG_DIR / 'kategorie_problemow_kwartalnie.png'}")


if __name__ == "__main__":
    main()
