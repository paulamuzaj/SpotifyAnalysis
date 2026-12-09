"""Tabela do pracy: tematy fal wzmozonej reakcji (zamiast wykresu pojedynczych fraz z wave_terms.py).

Frazy nadreprezentowane w fali (wave_terms.py, kolumna on_plot) pogrupowano recznie w tematy (THEMES).
Ogolne slowa oceny (worst, best, disappointed...) pominieto - nie mowia, czego dotyczyla reakcja.
Dla tematu: odsetek opinii negatywnych z fali i z okresu bazowego, w ktorych wystepuje co najmniej
jedna fraza tematu, oraz ich iloraz (xN). Okres bazowy jak w wave_terms.py.
Przyklad: krotki fragment opinii z fali, wybrany recznie sposrod kandydatow wypisanych przez skrypt.

Wynik: figures/fala_tematy.tex 
Uzycie: python wave_topics.py
"""
import pandas as pd

from opinion_trends import FIG_DIR
from wave_terms import load, split, terms

SEED = 42
# fala: (start, koniec, etykieta, {temat: (frazy, przyklad)})
WAVES = [
    ("2023-09-22", "2023-12-31", "IX--XII 2023", {
        "Brak wyboru utworu i jego fragmentu w~wersji bezpłatnej": (
            ["basic features", "specific part", "previous song", "forward", "basic feature", "basic things",
             "specific parts", "favourite part", "rewind", "backward", "can't repeat", "requires premium"], "won't even let me play the previous song"),
        "Odinstalowanie, przejście do konkurencji": (["uninstall", "uninstalling", "wynk"], "I'd rather use wynk than Spotify"),
        "Pogorszenie względem dawnej wersji": (["ruined", "old spotify"], "Bring back old Spotify"),
    }),
    ("2025-11-01", "2025-11-30", "XI 2025", {
        "Awarie: zamykanie się i brak uruchomienia aplikacji": (
            ["crashing", "won't open", "closes", "reinstalled", "crashes", "keeps crashing", "reinstall",
             "cache", "cleared"], "crashes immediately after opening"),
        "Reklamy rekrutacyjne ICE": (["ice", "ice ads"], "unsubscribed until ICE ads are removed"),
        "Wycofanie aplikacji Spotify Lite": (["lite"], "my phone don't support the main app"),
        "Dźwięk bezstratny tylko w~droższym planie": (["lossless"], "lossless is behind another paywall"),
    }),
]


def share(term_sets: pd.Series, phrases: list[str]) -> pd.Series:
    return term_sets.map(lambda s: any(p in s for p in phrases))


df = load()
rows = []
for start, end, label, themes in WAVES:
    wave, base = split(df, start, end)
    wave_terms, base_terms = wave.map(terms), base.map(terms)
    for name, (phrases, example) in themes.items():
        in_wave, in_base = share(wave_terms, phrases), share(base_terms, phrases)
        w, b = in_wave.mean() * 100, in_base.mean() * 100
        rows.append((label, name, phrases, w, b, w / b, example))
        cand = wave[in_wave & wave.str.len().between(30, 110)]
        print(f"\n[{label}] {name}: fala {w:.2f}%, baza {b:.2f}%, x{w / b:.1f}  (n={in_wave.sum()})")
        for t in cand.sample(min(8, len(cand)), random_state=SEED):
            print(f"   - {t}")

num = lambda v, d=1: f"{v:.{d}f}".replace(".", ",")
lines = [r"\begin{table}[H]", r"\centering",
         r"\caption{Tematy opinii negatywnych wyróżniające okresy wzmożonej reakcji}",
         r"\label{tab:fala_tematy}", r"\renewcommand{\arraystretch}{1.2}", r"\small",
         r"\begin{tabularx}{\textwidth}{@{}>{\raggedright\arraybackslash}p{3.6cm}>{\raggedright\arraybackslash}Xrrr>{\raggedright\arraybackslash}p{3.4cm}@{}}",
         r"\toprule",
         r"\textbf{Temat} & \textbf{Frazy} & \textbf{Fala [\%]} & \textbf{Baza [\%]} & \textbf{$\times N$} & \textbf{Przykład} \\",
         r"\midrule"]
for i, (label, name, phrases, w, b, ratio, example) in enumerate(rows):
    if i == 0 or rows[i - 1][0] != label:
        if i:
            lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{6}}{{@{{}}l}}{{\textit{{Fala {label}}}}} \\")
    lines.append(rf"{name} & \textit{{{', '.join(phrases[:4])}}} & {num(w)} & {num(b)} & "
                 rf"{num(ratio)} & \textit{{{example}}} \\")
lines += [r"\bottomrule", r"\end{tabularx}",
          r"\par\smallskip\footnotesize Źródło: opracowanie własne na podstawie danych z~serwisu Google Play; "
          r"Fala, Baza -- odsetek opinii negatywnych zawierających co najmniej jedną frazę tematu w~okresie fali "
          r"i~w~okresie bazowym (od IV 2024 r., bez miesięcy wzmożonej reakcji); $\times N$ -- iloraz obu odsetków; "
          r"w~kolumnie „Frazy” podano wybrane frazy tematu.",
          r"\end{table}"]
(FIG_DIR / "fala_tematy.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"\n-> {FIG_DIR / 'fala_tematy.tex'}")
