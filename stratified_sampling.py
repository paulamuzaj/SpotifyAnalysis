"""Proba warstwowa opinii negatywnych do recznej weryfikacji kategorii: warstwy = kwartaly,
przydzial proporcjonalny do liczby opinii negatywnych w kwartale (metoda najwiekszej reszty),
losowanie bez zwracania ze stalym ziarnem.

Wynik: data/processed/walidacja_kategorie.csv
Potem: python problem_categories.py --validate

Uzycie: python stratified_sampling.py            # nowa proba
       python stratified_sampling.py --dodaj-3  # dodanie warstwy opinii 3 gwiazdki
       python stratified_sampling.py --test     # nowa proba testowa (bez opinii z pierwszej proby)
                                                 # do sprawdzenia slow kluczowych po poprawie (v2)
"""
import sys

import numpy as np
import pandas as pd

from opinion_trends import IN, is_negative
from problem_categories import TEST_FILE, VALIDATION_FILE

SEED = 42  # powtarzalnosc losowania miedzy uruchomieniami
SAMPLE_N = 200  # liczba opinii do recznego oznaczenia
STRATA_COL = "quarter"


def allocate_proportional(counts: pd.Series, n: int) -> pd.Series:
    """Rozdziela n obserwacji na warstwy proporcjonalnie do counts (liczebnosci
    warstw w populacji), metoda najwiekszej reszty: najpierw czesc calkowita
    z podzialu, potem brakujace do n sztuk dostaja warstwy z najwieksza czescia
    ulamkowa. Suma wyniku = n dokladnie (o ile n <= counts.sum())."""
    if n > counts.sum():
        raise ValueError(f"SAMPLE_N={n} wiekszy niz populacja ({counts.sum()} wierszy)")

    exact = counts / counts.sum() * n
    base = np.floor(exact).astype(int)
    missing = n - base.sum()

    remainders = (exact - base).sort_values(ascending=False)
    base.loc[remainders.index[:missing]] += 1
    return base


def sample_strata(df: pd.DataFrame, strata_col: str, sizes: pd.Series, seed: int) -> pd.DataFrame:
    """Losuje z kazdej warstwy liczbe wierszy wskazana w sizes (indeks = wartosc
    warstwy). Losowanie bez zwracania w obrebie warstwy."""
    parts = []
    for stratum_value, k in sizes.items():
        group = df[df[strata_col] == stratum_value]
        parts.append(group.sample(n=k, random_state=seed))
    return pd.concat(parts, ignore_index=True)


def summarize(pop_counts: pd.Series, sample_counts: pd.Series) -> pd.DataFrame:
    out = pd.DataFrame({
        "populacja_n": pop_counts,
        "populacja_%": (pop_counts / pop_counts.sum() * 100).round(2),
        "proba_n": sample_counts,
    })
    out["proba_%"] = (out["proba_n"] / out["proba_n"].sum() * 100).round(2)
    return out.sort_index()


def add_3_stars():
    backup = VALIDATION_FILE.with_name(VALIDATION_FILE.stem + "_przed_3.csv")
    if not backup.exists():
        pd.read_csv(VALIDATION_FILE, keep_default_na=False).to_csv(backup, index=False, encoding="utf-8")
    old = pd.read_csv(backup, keep_default_na=False, parse_dates=["date"])
    old = old[old["rating"] != 3].copy()

    df = pd.read_csv(IN, usecols=["review_id", "date", "rating", "text"], parse_dates=["date"])
    df = df[(df["text"].fillna("").str.strip() != "") & df["rating"].isin([1, 2, 3])].copy()
    df[STRATA_COL] = df["date"].dt.to_period("Q").astype(str)
    old[STRATA_COL] = old["date"].dt.to_period("Q").astype(str)
    is_3 = df["rating"] == 3
    n_3 = round(SAMPLE_N * is_3.mean())  # udzial 3* w probie = udzial w populacji
    n_12 = SAMPLE_N - n_3

    # 1-2*: przydzial wg populacji 1-2*, opinie wybierane z juz oznaczonych
    sizes_12 = allocate_proportional(df.loc[~is_3, STRATA_COL].value_counts().sort_index(), n_12)
    have = old[STRATA_COL].value_counts()
    if (sizes_12 > have.reindex(sizes_12.index, fill_value=0)).any():
        raise SystemExit("W ktoryms kwartale za malo oznaczonych opinii 1-2*.")
    part_12 = sample_strata(old, STRATA_COL, sizes_12, SEED)

    # 3*: nowe losowanie ze wszystkich opinii 3*
    sizes_3 = allocate_proportional(df.loc[is_3, STRATA_COL].value_counts().sort_index(), n_3)
    part_3 = sample_strata(df[is_3], STRATA_COL, sizes_3, SEED).assign(manual="")

    sample = pd.concat([part_12, part_3], ignore_index=True).drop(columns=[STRATA_COL]).sort_values("date")
    sample.to_csv(VALIDATION_FILE, index=False, encoding="utf-8")
    print(f"Proba {len(sample)} opinii 1-3*: {n_12} opinii 1-2* (oznaczone) + {n_3} opinii 3* "
          f"(do oznaczenia; udzial 3* w populacji {is_3.mean():.1%}) -> {VALIDATION_FILE}")


def main():
    if "--dodaj-3" in sys.argv:
        return add_3_stars()
    test = "--test" in sys.argv
    out = TEST_FILE if test else VALIDATION_FILE
    if out.exists():
        raise SystemExit(f"{out} juz istnieje - nie nadpisuje recznych oznaczen. "
                         "Zmien nazwe pliku albo usun go recznie.")

    print(f"Wczytuje {IN} ...", flush=True)
    df = pd.read_csv(IN, usecols=["review_id", "date", "rating", "text"], parse_dates=["date"])
    df = df[df["text"].fillna("").str.strip() != ""]
    df = df[is_negative(df)].copy()
    if test:  # slowa kluczowe poprawiano na pierwszej probie, wiec test na opiniach, ktorych w niej nie bylo
        df = df[~df["review_id"].isin(pd.read_csv(VALIDATION_FILE)["review_id"])]
    df[STRATA_COL] = df["date"].dt.to_period("Q").astype(str)  # np. "2024Q3"
    print(f"  {len(df)} opinii negatywnych z tekstem", flush=True)

    pop_counts = df[STRATA_COL].value_counts().sort_index()
    sizes = allocate_proportional(pop_counts, SAMPLE_N)
    sample = sample_strata(df, STRATA_COL, sizes, SEED + test).sort_values("date").reset_index(drop=True)
    sample = sample.drop(columns=[STRATA_COL])
    sample["manual"] = ""

    out.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(out, index=False, encoding="utf-8")
    print(f"\nZapisano {len(sample)} opinii -> {out}\n")
    print(summarize(pop_counts, sizes).to_string())


if __name__ == "__main__":
    main()
