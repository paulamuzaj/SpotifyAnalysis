"""tematy NMF (topic_discovery.py) pogrupowane i przypisane do kategorii problemow.

Grupowanie tematow jest reczne (GROUPS) i dotyczy pliku tematy_nmf_25.csv - po ponownym
uruchomieniu topic_discovery.py numery tematow sie zmienia i GROUPS trzeba ulozyc od nowa.
Udzial grupy = suma udzialow jej tematow (udzial tematu = % opinii, w ktorych jest dominujacy).

Wynik: figures/tabela_nmf.tex 

Uzycie: python nmf_table.py
"""
import pandas as pd

from opinion_trends import FIG_DIR, TABLE_DIR

SOURCE = TABLE_DIR / "tematy_nmf_25.csv"
OUT = FIG_DIR / "tabela_nmf.tex"
# grupa tematow: (numery tematow, charakterystyczne slowa, kategoria w problem_categories.py)
# slowa wybrane recznie z top_terms tematow grupy - skrypt sprawdza, ze kazde tam wystepuje
GROUPS = {
    # grupowanie dla tematow z oczyszczonych danych (clean_reviews.py, tylko jezyk angielski), 21.11.2026
    "Ograniczenia wersji bezpłatnej": ([4, 6, 7, 8, 11, 15, 19, 23, 24],
                                       "play order, choice, free version, basic features, forcing buy", r"\texttt{free\_v}"),
    "Ogólna ocena bez wskazania problemu": ([1, 5, 9, 21], "worst, bad, good, experience", r"\texttt{other}"),
    "Reklamy": ([2, 16, 18], "ads, annoying, 30 minutes, ad free", r"\texttt{ads}"),
    "Aktualizacje": ([3, 13, 14], "new update, ruined, getting worse", "okresy wzmożonej reakcji"),
    "Niedziałające funkcje": ([0, 10], "not working, not able, fix, keeps", r"\texttt{bugs}"),
    "Playlisty i losowe odtwarzanie": ([20], "playlist, shuffle, smart shuffle, random", r"\texttt{shuffle\_issues}"),
    "Temat mieszany": ([22], "subscription, download, waste, youtube", "kilka kategorii"),
    "Chciwość, cena": ([12], "money hungry, greedy, asking money", r"\texttt{premium\_v}"),
    "Teksty utworów": ([17], "lyrics, not showing, premium lyrics, limit", r"\texttt{lyrics\_problems}"),
}

topics = pd.read_csv(SOURCE).set_index("topic")
all_ids = [t for ids, _, _ in GROUPS.values() for t in ids]
if sorted(all_ids) != sorted(topics.index):
    raise SystemExit("GROUPS musi zawierac kazdy temat z pliku dokladnie raz.")

rows = []
for name, (ids, terms, category) in GROUPS.items():
    group_terms = {w for t in topics.loc[ids, "top_terms"] for w in t.split(", ")}
    missing = [w for w in terms.split(", ") if w not in group_terms]
    if missing:
        raise SystemExit(f"{name}: slow {missing} nie ma w top_terms tematow {ids}")
    rows.append((name, topics.loc[ids, "share_%"].sum(), terms, category))
rows.sort(key=lambda r: -r[1])

pct = lambda v: f"{v:.1f}".replace(".", ",") + r"\%"
lines = [r"\begin{table}[H]", r"\centering",
         r"\caption{Tematy wykryte metodą NMF w~opiniach negatywnych i~odpowiadające im kategorie problemów}",
         r"\label{tab:tematy_nmf}", r"\renewcommand{\arraystretch}{1.25}",
         r"\begin{tabularx}{\textwidth}{@{}>{\raggedright\arraybackslash}p{4.2cm}r>{\raggedright\arraybackslash}Xl@{}}",
         r"\toprule",
         r"\textbf{Grupa tematów} & \textbf{Udział} & \textbf{Charakterystyczne słowa} & \textbf{Kategoria} \\",
         r"\midrule"]
lines += [rf"{name} & {pct(share)} & \textit{{{terms}}} & {cat} \\" for name, share, terms, cat in rows]
lines += [r"\bottomrule", r"\end{tabularx}",
          r"\par\smallskip\footnotesize Źródło: opracowanie własne; 25 tematów NMF na losowej próbie "
          r"80~000 opinii negatywnych (co najmniej 6 słów), udział = odsetek opinii, w~których "
          r"temat jest dominujący.",
          r"\end{table}"]

OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
for name, share, terms, cat in rows:
    print(f"{share:5.1f}%  {name:<38} {terms}")
print(f"\nRazem: {sum(r[1] for r in rows):.1f}%  ->  {OUT}")
