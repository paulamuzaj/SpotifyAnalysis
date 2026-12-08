"""Czyszczenie zbioru: usuniecie opinii bez tresci i opinii nie po angielsku.

Parametr LANG="en" w scrape_reviews.py ustawia tylko jezyk interfejsu sklepu, wiec w danych sa
tez opinie w innych jezykach (hinglish, indonezyjski, hiszpanski, ...).
Wzorce kategorii sa angielskie, wiec takie opinie trafialyby do grupy "inne".

Opinia zostaje, gdy jest w alfabecie lacinskim i spelnia co najmniej jeden warunek:
  1. ma najwyzej 3 slowa - detektor jezyka przy tak krotkim tekscie zgaduje losowo, a opinie 
  pochodza ze sklepu anglojezycznego,
  2. detektor lingua rozpoznal jezyk angielski (wybor sposrod 20 jezykow wystepujacych w sklepie),
  3. co najmniej 20% slow to angielskie slowa funkcyjne (the, for, is... - lista ze scikit-learn);
     chroni przed pomylkami detektora w krotkich zdaniach.
Opinie skladajace sie z samych emoji tez odpadaja (brak tekstu do analizy).
Sprawdzenie na 3000 losowych opiniach: odrzucono 4,1%, w tym 3 opinie angielskie.

Dodatkowo odpada opinia, w ktorej co najmniej 30% slow to typowe slowa hinglish (hindi zapisany
alfabetem lacinskim: hai, nahi, bhai, bekar, bakwas...). lingua nie zna hindi w zapisie lacinskim,
a krotkich opinii nie sprawdza warunek 2 - bez tej reguly zostawalo ok. 0,8% opinii negatywnych
w hinglish ("Bekar hai bhai", "Ghatiya app").

Uzycie: python clean_reviews.py
"""
import unicodedata

import pandas as pd
from lingua import Language as L
from lingua import LanguageDetectorBuilder
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from opinion_trends import IN, RAW

LANGUAGES = [L.ENGLISH, L.SPANISH, L.PORTUGUESE, L.FRENCH, L.GERMAN, L.ITALIAN, L.INDONESIAN, L.MALAY,
             L.TAGALOG, L.HINDI, L.ARABIC, L.ROMANIAN, L.DUTCH, L.TURKISH, L.RUSSIAN, L.URDU, L.BENGALI,
             L.VIETNAMESE, L.POLISH, L.SWAHILI]
MAX_SHORT_WORDS = 3
MIN_STOPWORD_SHARE = 0.2
# czeste slowa hinglish (bez slow, ktore sa tez angielskie, np. "me", "hi", "ho", "log", "sab" zostawiono,
# bo regula wymaga az 30% takich slow w opinii)
HINGLISH = {"hai", "h", "hi", "nahi", "nhi", "nai", "nahin", "ka", "ki", "ke", "ko", "se", "mein", "mai", "me",
            "bhai", "bhaiya", "kya", "kyu", "kyun", "bahut", "bohot", "bhut", "accha", "acha", "achha", "bekar",
            "bakwas", "bakwaas", "ghatiya", "yaar", "aur", "ho", "kr", "kar", "karo", "krna", "tum", "ye", "yeh",
            "wo", "woh", "raha", "rha", "rahi", "gaana", "gana", "gaane", "gane", "lowda", "lauda", "chutiya",
            "bkl", "mc", "bc", "saala", "salo", "sala", "bilkul", "faltu", "pura", "sab", "kuch", "matlab", "log",
            "apna", "apni", "mera", "meri", "tera", "teri", "hota", "hoti", "jata", "jati", "wala", "wali",
            "diya", "kiya", "liya", "dena", "lena", "paisa", "paise"}
MAX_HINGLISH_SHARE = 0.3


def is_english(text: pd.Series) -> pd.Series:
    # NFKC zamienia ozdobne kroje (np. "𝐓𝐡𝐢𝐬 𝐢𝐬") na zwykle litery
    text = text.map(lambda t: unicodedata.normalize("NFKC", t))
    words = text.str.lower().str.findall(r"[^\W\d_]+")
    n_words = words.str.len()
    latin = text.str.count(r"[A-Za-z]") >= 0.5 * text.str.count(r"[^\W\d_]").clip(lower=1)
    stop_share = words.map(lambda w: sum(x in ENGLISH_STOP_WORDS for x in w) / max(len(w), 1))
    hinglish_share = words.map(lambda w: sum(x in HINGLISH for x in w) / max(len(w), 1))
    detector = LanguageDetectorBuilder.from_languages(*LANGUAGES).with_preloaded_language_models().build()
    detected = pd.Series(detector.detect_languages_in_parallel_of(text.tolist()), index=text.index)
    return ((n_words > 0) & latin & (hinglish_share < MAX_HINGLISH_SHARE)
            & ((n_words <= MAX_SHORT_WORDS) | (detected == L.ENGLISH) | (stop_share >= MIN_STOPWORD_SHARE)))


def main():
    df = pd.read_csv(RAW)
    n_raw = len(df)
    df = df[df["text"].fillna("").str.strip() != ""].copy()
    n_text = len(df)
    print(f"{n_raw} opinii, z trescia {n_text}, wykrywanie jezyka ...", flush=True)
    df = df[is_english(df["text"])]
    print(f"Po angielsku: {len(df)} (odrzucono {n_text - len(df)}, {(n_text - len(df)) / n_text:.1%} opinii z trescia)")
    IN.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(IN, index=False, encoding="utf-8")
    print(f"-> {IN}")


if __name__ == "__main__":
    main()
