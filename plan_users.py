"""Reguly rozpoznawania deklaracji planu (Premium / wersja bezplatna) w tresci opinii.

Google Play nie podaje planu autora opinii, wiec plan rozpoznawany jest z tresci -
gdy autor sam go deklaruje ("I pay for premium", "as a free user", "I don't have premium").
Modul nie jest uruchamiany samodzielnie: z classify() i mentions() korzysta plan_comparison.py.

Grupy (deklaracja w tekscie):
  premium - autor obecnie placi za Premium,
  free    - autor korzysta z wersji bezplatnej / nie zamierza placic,
  former  - autor zrezygnowal z Premium (w porownaniu wersji pomijany).
Opinie pasujace jednoczesnie do premium i free sa pomijane (niejednoznaczne);
"former" ma pierwszenstwo (np. "I used to pay for premium, now I'm a free user").
"""
import pandas as pd

from problem_categories import normalize

PLAN_PATTERNS = {
    "former": (r"\b(?:i (?:used to|use to) (?:have|pay for|be on) (?:the |a |spotify )?(?:premium|subscription|family plan)"
               r"|i (?:used to|use to) be (?:a )?(?:premium|paying|subscribed)"
               r"|(?:cancel\w*|ended|stopped paying for|unsubscribed from|got rid of) (?:my |the )?(?:premium|subscription)"
               r"|(?:after|since|when) my (?:premium|subscription|trial) (?:ended|expired|finished|ran out|was over)"
               r"|my (?:premium|subscription|trial) (?:ended|expired|finished|ran out)"
               r"|(?:was|used to be|been) a (?:\w+ )?(?:premium|paying) (?:user|member|subscriber|customer) (?:until|before|but now)"
               r"|no longer (?:pay|paying|premium|a premium))\b"),
    "premium": (r"\b(?:i(?:'?m| am)? (?:have|pay(?:ing)? for|paid for|bought|purchased|subscribed to|subscribe to)"
                r" (?:the |a |spotify )?(?:premium|subscription|family plan|duo|student plan)"
                r"|(?:as a|i'?m a|i am a|being a|a paying) (?:\w+ )?(?:premium|paying|paid) (?:user|member|subscriber|customer)"
                r"|i(?:'?ve| have) (?:been|had) (?:a )?premium (?:user|member|subscriber|customer|for|since)"
                r"|i(?:'?m| am) (?:paying|a subscriber)"
                r"|i pay (?:monthly|every month|\$|\d|for (?:premium|spotify|the|a|my|this|it|family|duo|student|\$|\d))"
                r"|my (?:premium (?:account|subscription|plan|membership)|subscription|family plan)"
                r"|even though i (?:have|pay for) premium)\b"),
    "free": (r"\b(?:(?:as a|i'?m a|i am a|being a|for us) (?:\w+ )?(?:free|non[- ]?premium) (?:user|member|listener|account)"
             r"|i (?:use|have|am using|'?m using|only use) (?:the |a )?free (?:version|account|plan|tier)"
             r"|i (?:don'?t|do not|can'?t|cannot|couldn'?t) (?:have|afford|pay for|buy|get) (?:the |a )?premium"
             r"|i(?:'?m| am) not (?:a )?premium"
             r"|i(?:'?m| am) not (?:paying|going to pay) (?:for (?:the |spotify |a )?(?:premium|subscription)|\$|\d)"
             r"|i(?:'ll|'?m| am| will)? (?:won'?t|will not|refuse to|not going to|never) (?:pay|buy|get) (?:for )?(?:the )?premium)\b"),
}
# kontekst hipotetyczny / pytanie (jak w algorytmie ConText, Harkema i in. 2009, J Biomed Inform 42(5)): "why would I pay for premium",
# "unless I have premium" - autor NIE deklaruje swojego planu; do 2 slow miedzy wyzwalaczem a wzmianka
HYPOTHETICAL = r"\b(?:if|unless|why|would|should|wish|whether|nor|could|might|wanna|want to|have to|need to|make me|force me)\b"


def mentions(text: pd.Series, pattern: str) -> pd.Series:
    """True, gdy w tekscie jest choc jedna wzmianka pasujaca do wzorca poza kontekstem hipotetycznym."""
    hypothetical = rf"{HYPOTHETICAL}(?:\W+\w+){{0,2}}?\W+(?:{pattern})"
    return text.str.count(pattern) > text.str.count(hypothetical)


def classify(df: pd.DataFrame) -> pd.Series:
    """Plan zadeklarowany wprost w tresci opinii (bez sygnalow posrednich)."""
    text = normalize(df["text"])
    hit = {k: mentions(text, p) for k, p in PLAN_PATTERNS.items()}
    plan = pd.Series(pd.NA, index=df.index, dtype="object")
    plan[hit["premium"] & ~hit["free"]] = "premium"
    plan[hit["free"] & ~hit["premium"]] = "free"
    plan[hit["former"]] = "former"
    return plan
