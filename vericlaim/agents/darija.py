"""Rule-based fact extraction from Moroccan Darija transcripts (Arabic script, with French words).

Input: a transcript from the Darija speech model (MoulSot), e.g.
    "نهار سبعطاش نونبر ألفين وستة وعشرين ضربت فواحد البوطو بالجنب الليسر ... تمنطاش ألف وخمسمية درهم"
Output: the same fact dictionary as ``audio_agent.extract_facts`` (date, type, zone, amount, weak),
each fact with the verbatim words it comes from.

Darija is written without a standard spelling, attaches small words to the next one
("فالباركينغ" = "in the parking", "بالجنب" = "with the side") and says numbers in its own words
("سبعطاش" = 17, "تمنطاش ألف وخمسمية" = 18 500). The extractor therefore works on normalised
tokens with their prefixes removed, has a Darija number reader, and knows the everyday money units:
1 dirham = 20 rials = 100 centimes, and "مليون" said alone about money means a million centimes
(10 000 dirhams). French words written in Latin letters are read with the shared French vocabulary.

No model is involved: every fact is a word-list or number match that a reviewer can check against
the quote. What is not on the lists is not extracted, and the agent then sends the statement to a
handler instead of guessing.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from ..zones import strip_accents, zones_in

# --------------------------------------------------------------------------- normalisation

_DIACRITICS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭـ]")  # harakat, shadda, tatweel
_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_PUNCT = re.compile(r"[،؛؟.,;:!?\"'«»()\[\]…]")


def normalise(text: str) -> str:
    """One spelling for letters that Darija writers use interchangeably."""
    t = unicodedata.normalize("NFKC", text or "").translate(_ARABIC_DIGITS)
    t = _DIACRITICS.sub("", t)
    t = re.sub("[أإآٱ]", "ا", t)
    t = (t.replace("ة", "ه").replace("ى", "ي").replace("ؤ", "و").replace("ئ", "ي")
          .replace("گ", "ك").replace("ڭ", "ك").replace("ڤ", "ف").replace("پ", "ب").replace("ژ", "ز"))
    return strip_accents(t)


# Small words written attached to the next one: "و" and, "ف" in, "ب" with, "ل" to, "د" of, "ك" like,
# plus the article "ال". Longest first, and a stem must keep at least 2 letters.
_PREFIXES = ("وال", "فال", "بال", "كال", "دال", "لل", "ال", "و", "ف", "ب", "ل", "د", "ك")


def stems(token: str) -> set[str]:
    """The token and what is left once attached prefixes are removed."""
    out = {token}
    frontier = [token]
    for _ in range(2):  # at most two prefixes, e.g. "و" + "ال"
        nxt = []
        for t in frontier:
            for p in _PREFIXES:
                if t.startswith(p) and len(t) - len(p) >= 2:
                    nxt.append(t[len(p):])
        out.update(nxt)
        frontier = nxt
    return out


def tokens(text: str) -> tuple[list[str], list[str]]:
    """(original tokens, normalised tokens), aligned. Digit groups are joined: "18 500" -> "18500"."""
    text = re.sub(r"(?<=\d)[ .,  ](?=\d{3}(?!\d))", "", text or "")
    original = [w for w in text.split() if _PUNCT.sub("", w)]
    return original, [_PUNCT.sub("", normalise(w)) for w in original]


def _quote(original: list[str], start: int, end: int, pad: int = 4) -> str:
    return " ".join(original[max(0, start - pad): min(len(original), end + pad)])


# --------------------------------------------------------------------------- numbers

_UNITS = {
    # Short forms that are also ordinary words are left out: "تمن" (price), "ست" (lady), "ربع" (quarter),
    # "سبع" (lion), "واحد" in "فواحد البوطو" (a pole) is kept but cannot become a date or an amount alone.
    "واحد": 1, "وحده": 1, "جوج": 2, "زوج": 2, "اثنين": 2, "اتنين": 2, "تلاته": 3, "ثلاثه": 3, "ثلاث": 3,
    "ربعه": 4, "اربعه": 4, "اربع": 4, "خمسه": 5, "سته": 6, "سبعه": 7,
    "تمنيه": 8, "ثمانيه": 8, "تمانيه": 8, "ثمان": 8, "تسعود": 9, "تسعه": 9, "عشره": 10, "عشر": 10,
    "حضاش": 11, "حداش": 11, "احداش": 11, "احدعشر": 11, "طناش": 12, "اطناش": 12, "تناش": 12, "اثناعشر": 12,
    "تلطاش": 13, "تلتطاش": 13, "ربعطاش": 14, "اربعطاش": 14, "خمسطاش": 15, "سطاش": 16, "ستطاش": 16,
    "سبعطاش": 17, "تمنطاش": 18, "تمنتاش": 18, "تسعطاش": 19,
    "عشرين": 20, "عشرون": 20, "تلاتين": 30, "ثلاثين": 30, "ربعين": 40, "اربعين": 40, "خمسين": 50, "ستين": 60,
    "سبعين": 70, "تمانين": 80, "ثمانين": 80, "تسعين": 90,
    "ميه": 100, "مايه": 100, "ميت": 100, "ميتين": 200, "مايتين": 200, "تلتميه": 300, "تلاتميه": 300, "ثلاثمايه": 300,
    "ربعميه": 400, "اربعمايه": 400, "خمسميه": 500, "خمسمايه": 500, "ستميه": 600, "ستمايه": 600, "سبعميه": 700,
    "سبعمايه": 700, "تمنميه": 800, "ثمانمايه": 800, "تسعميه": 900, "تسعمايه": 900,
}
# Standard Arabic ordinals for days ("السابع عشر" = the 17th). Only used in dates.
_ORDINALS = {"اول": 1, "ثاني": 2, "ثالث": 3, "رابع": 4, "خامس": 5, "سادس": 6, "سابع": 7, "ثامن": 8, "تاسع": 9,
             "عاشر": 10, "حادي": 1}
_THOUSAND = {"الف": 1000, "الاف": 1000, "الفين": 2000, "الفا": 1000, "ملايين": 1_000_000, "مليون": 1_000_000,
             "مليونين": 2_000_000}


def _number_word(tok: str) -> tuple[str, int] | None:
    """('unit'|'big'|'digits', value) for a number token, trying it without prefixes."""
    for s in sorted(stems(tok), key=len, reverse=True):
        if s.isdigit():
            return "digits", int(s)
        if s in _UNITS:
            return "unit", _UNITS[s]
        if s in _THOUSAND:
            return "big", _THOUSAND[s]
    return None


def numbers(norm: list[str]) -> list[tuple[int, int, int]]:
    """Every number said in the text, as (first token, last token + 1, value).

    "ألفين وستة وعشرين" -> 2026, "تمنطاش ألف وخمسمية" -> 18500, "مليون وتمنمية وخمسين ألف" -> 1850000.
    """
    out = []
    i = 0
    while i < len(norm):
        first = _number_word(norm[i])
        if not first:
            i += 1
            continue
        start, total, current = i, 0, 0
        while i < len(norm):
            w = _number_word(norm[i])
            if not w:
                # "عشر" in "السابع عشر" (seventeenth) is handled by the ordinal reader, not here
                break
            kind, value = w
            if kind == "digits":
                if i > start:  # "2026" after a word number is a new number
                    break
                current = value
            elif kind == "unit":
                if value == 100 and current and current < 10:  # "تلت مية" = 300
                    current *= 100
                else:
                    current += value
            else:  # thousand / million
                if value in (2000, 2_000_000):  # "ألفين" is already 2000: it multiplies nothing
                    total += value + current
                    current = 0
                else:
                    total += (current or 1) * value
                    current = 0
            i += 1
        out.append((start, i, total + current))
    return out


# --------------------------------------------------------------------------- dates

_MONTHS = {
    "يناير": 1, "ينير": 1, "جانفي": 1, "فبراير": 2, "فبرير": 2, "فيفري": 2, "مارس": 3, "ابريل": 4, "ابريل": 4,
    "افريل": 4, "ماي": 5, "مايو": 5, "يونيو": 6, "يونيه": 6, "يونيوز": 6, "جوان": 6, "يوليوز": 7, "يوليو": 7,
    "يوليوز": 7, "جويليه": 7, "غشت": 8, "اغسطس": 8, "اوت": 8, "شتنبر": 9, "سبتمبر": 9, "اكتوبر": 10, "كتوبر": 10,
    "نونبر": 11, "نوفمبر": 11, "نوفنبر": 11, "دجنبر": 12, "دسمبر": 12, "ديسمبر": 12,
    # French and English month names, written in Latin letters inside a Darija sentence
    "janvier": 1, "fevrier": 2, "mars": 3, "avril": 4, "mai": 5, "juin": 6, "juillet": 7, "aout": 8,
    "septembre": 9, "octobre": 10, "novembre": 11, "decembre": 12, "january": 1, "february": 2, "march": 3,
    "april": 4, "may": 5, "june": 6, "july": 7, "august": 8, "september": 9, "october": 10, "november": 11,
    "december": 12,
}
_MONTH_WORD = {"شهر", "الشهر"}


def _month_at(norm: list[str], i: int) -> int | None:
    return next((_MONTHS[s] for s in stems(norm[i]) if s in _MONTHS), None)


def _ordinal_day(norm: list[str], end: int) -> tuple[int, int] | None:
    """'السابع عشر من' before a month -> (17, first token). Standard Arabic dates (variant C)."""
    j = end - 1
    if j >= 0 and norm[j] in ("من",):
        j -= 1
    if j >= 0 and any(s in ("عشر",) for s in stems(norm[j])):
        k = j - 1
        if k >= 0:
            base = next((_ORDINALS[s] for s in stems(norm[k]) if s in _ORDINALS), None)
            if base:
                return 10 + base, k
    if j >= 0:
        # "الرابع والعشرين" = 24
        if any(s == "عشرين" for s in stems(norm[j])) and j - 1 >= 0:
            base = next((_ORDINALS[s] for s in stems(norm[j - 1]) if s in _ORDINALS), None)
            if base:
                return 20 + base, j - 1
        base = next((_ORDINALS[s] for s in stems(norm[j]) if s in _ORDINALS), None)
        if base:
            return base, j
    return None


def find_date(original: list[str], norm: list[str], nums: list[tuple[int, int, int]]) -> dict | None:
    by_end = {e: (s, v) for s, e, v in nums}
    by_start = {s: (e, v) for s, e, v in nums}
    for i in range(len(norm)):
        month = _month_at(norm, i)
        month_end = i + 1
        day_end = i
        if month is None and stems(norm[i]) & _MONTH_WORD and i + 1 in by_start:
            e, v = by_start[i + 1]  # "فالشهر حداش" = in month 11
            if 1 <= v <= 12:
                month, month_end = v, e
        if month is None:
            continue
        day = None
        first = i
        if day_end in by_end and 1 <= by_end[day_end][1] <= 31:
            first, day = by_end[day_end]
        else:
            o = _ordinal_day(norm, day_end)
            if o:
                day, first = o
        if day is None:
            continue
        year = None
        last = month_end
        j = month_end + (1 if month_end < len(norm) and norm[month_end] == "سنه" else 0)
        if j in by_start and 1990 <= by_start[j][1] <= 2100:
            last, year = by_start[j]
        try:
            from datetime import date as _d
            _d(year or 2000, month, day)
        except ValueError:
            continue
        return {"day": day, "month": month, "year": year,
                "date": f"{year:04d}-{month:02d}-{day:02d}" if year else None,
                "span": " ".join(original[first:last]), "quote": _quote(original, first, last)}
    return None


# --------------------------------------------------------------------------- amounts

_CURRENCY = {"درهم": "MAD", "دراهم": "MAD", "دريهم": "MAD", "dh": "MAD", "dhs": "MAD", "mad": "MAD",
             "ريال": "RIAL", "ريالات": "RIAL", "ريال": "RIAL", "سنتيم": "CENTIME", "centimes": "CENTIME",
             "اورو": "EUR", "يورو": "EUR", "euro": "EUR", "euros": "EUR", "eur": "EUR", "€": "EUR"}
_TO_MAD = {"MAD": 1.0, "RIAL": 1 / 20, "CENTIME": 1 / 100}


def _currency_at(norm: list[str], i: int) -> str | None:
    if i >= len(norm):
        return None
    return next((_CURRENCY[s] for s in stems(norm[i]) if s in _CURRENCY), None)


def find_amount(original: list[str], norm: list[str], nums: list[tuple[int, int, int]]) -> dict | None:
    for s, e, v in nums:
        unit = _currency_at(norm, e)
        said_million = any("مليون" in stems(norm[k]) or "مليونين" in stems(norm[k]) for k in range(s, e))
        if unit is None and said_million:
            unit = "CENTIME"  # "مليون" alone about money: a million centimes = 10 000 dirhams
        if unit is None or v <= 0:
            continue
        end = e + (1 if _currency_at(norm, e) else 0)
        fact = {"said": " ".join(original[s:end]), "unit": unit, "span": " ".join(original[s:end]),
                "quote": _quote(original, s, end)}
        if unit == "EUR":
            fact["amount_eur"] = float(v)
        else:
            fact["amount_mad"] = round(v * _TO_MAD[unit], 2)
        return fact
    return None


# --------------------------------------------------------------------------- zones, type, circumstances

_ZONE_WORDS: dict[str, set[str]] = {
    "left": {"ليسر", "يسار", "يسري", "ايسر", "شمال", "يسره"},
    "right": {"ليمن", "يمين", "يمني", "ايمن", "ليمين"},
    "front": {"قدام", "قدامي", "قداميه", "قدامني", "امامي", "اماميه", "امام", "كابو", "كبو", "مقدمه"},
    "rear": {"لور", "لوراني", "لورانيه", "خلفي", "خلفيه", "خلف", "مور", "كوفر", "صندوق"},
    "side": {"جنب", "جانب", "باب", "بيبان", "بورتيير", "جناح"},
    "glass": {"زاج", "جاج", "زجاج", "باربريز"},
    "roof": {"سقف"},
    "engine": {"موطور", "محرك", "موتور"},
}
_DOOR = {"باب", "بيبان", "بورتيير"}
# A word for "rear" that is about the direction of the car, not about the damaged part.
_REVERSING = re.compile(r"(راجع|كنرجع|رجعت|نرجع|كانرجع)\s+(\S+\s+)?(اللور|لور|لللور)")


def find_zones(original: list[str], norm: list[str], text_latin: str) -> dict | None:
    found: dict[str, int] = {}
    for i, tok in enumerate(norm):
        st = stems(tok)
        for zone, words in _ZONE_WORDS.items():
            if st & words and zone not in found:
                found[zone] = i
    # "en reculant / راجع اللور" says how the car moved, not where it is damaged
    joined = " ".join(norm)
    if "rear" in found and _REVERSING.search(joined):
        rear_hits = [i for i, t in enumerate(norm) if stems(t) & _ZONE_WORDS["rear"]]
        reversing_tokens = {i for i, t in enumerate(norm) if _REVERSING.search(" ".join(norm[max(0, i - 2):i + 1]))}
        if set(rear_hits) <= reversing_tokens:
            del found["rear"]
    zones = set(found) | zones_in(text_latin)  # French words in Latin letters ("côté gauche", "arrière")
    if not zones:
        return None
    door = any(stems(t) & _DOOR for t in norm) or "portiere" in text_latin or "door" in text_latin
    if {"side", "front"} <= zones and door:
        zones.discard("front")  # front-left door: a side impact, as in the French vocabulary
    if zones & {"left", "right"}:
        zones.add("side")
    idx = sorted(found.values()) or [0]
    return {"zones": sorted(zones), "quotes": [_quote(original, idx[0], idx[-1] + 1, pad=3)]}


_COLLISION = {"ضربت", "ضربني", "ضربتني", "ضرباتني", "ضربات", "ضربو", "تضربت", "ضربه", "تصادمت", "تصدمت", "صدمت",
              "صدمني", "صدماتني", "صدمه", "تصادم", "اصطدمت", "اصطدام", "اصطدم", "خبطت", "تخبطت", "حكيت", "تحكيت",
              "choc", "collision", "accroche", "heurte", "percute"}
# "حادثة" / "accident" is left out on purpose: every statement opens with "بغيت نصرح بواحد الحادثة"
# (I want to report an incident), engine failures included.
_MECHANICAL = re.compile(
    r"(موطور|محرك|موتور|moteur)\S*\s+(\S+\s+){0,2}?(تخسر|خسر|حبس|تحبس|حبسات|وقف|توقف|طفا|طفي|تقطع|lache)"
    r"|(تخسر|خسر|حبس|تحبس|وقف|توقف|طفا|طفي)\s+(\S+\s+){0,1}?(ال)?(موطور|محرك|موتور)"
    r"|(حبسات|تحبسات|تعطلت|تعطل|طاحت|طاح)\s+(\S+\s+){0,2}?(عليا|بيا|السياره|الطوموبيل|فالبان|panne)"
    r"|\b(panne|فالبان|لابان|فلبان)\b")
_THEFT = {"سرقو", "سرقوها", "تسرقات", "تسرق", "سرقات", "سرقه", "شفرو", "شفروها", "تشفرات", "vol", "vole", "volee"}
# "ما ضربت فحتى شي حاجة", "ما كان حتى شي تصادم", "بلا ما نضرب", "ماضربتش", "ولم يقع أي اصطدام"
_NEG_WORDS = {"ما", "بلا", "لم", "لا", "ماشي", "pas", "sans", "aucun"}  # not "حتى": it also means "even", "until"
_NEG_LEAD = re.compile(r"^(ما|ماكان|ماكانش|ماكانتش|ماوقع|ماوقعش|ماشي)$")


def _negated(norm: list[str], i: int) -> bool:
    tok = norm[i]
    if tok.startswith("ما") and tok.endswith("ش") and len(tok) > 4:
        return True
    window = norm[max(0, i - 4):i]
    return any(stems(w) & _NEG_WORDS or _NEG_LEAD.match(w) for w in window)


def find_type(original: list[str], norm: list[str]) -> dict | None:
    hits: dict[str, list[str]] = {}
    joined = " ".join(norm)
    for m in _MECHANICAL.finditer(joined):
        hits.setdefault("mechanical_failure", []).append(m.group(0))
    for i, tok in enumerate(norm):
        st = stems(tok) | {tok[2:]} if tok.startswith("ما") and tok.endswith("ش") else stems(tok)
        st |= {s[:-1] for s in st if s.endswith("ش") and len(s) > 3}  # "ماضربتش" -> "ضربت"
        if st & _COLLISION and not _negated(norm, i):
            hits.setdefault("collision", []).append(original[i])
        if st & _THEFT and not _negated(norm, i):
            hits.setdefault("theft", []).append(original[i])
    if not hits:
        return None
    ranked = sorted(hits.items(), key=lambda kv: len(kv[1]), reverse=True)
    if len(ranked) > 1 and len(ranked[0][1]) == len(ranked[1][1]):
        return None  # as many words for two types: do not pick one
    return {"incident_type": ranked[0][0], "keywords": ranked[0][1]}


# Patterns below are written in the normalised spelling (ى -> ي, ة -> ه, أ -> ا), as the text they search.
_WEAK = (
    ("night", re.compile(r"(^|\s)(ف|ب|في)?(ال)?ليل(\s|$)|nuit|night")),
    ("no witness", re.compile(r"ما\s?كان\s+حتي\s+(شي\s+)?(واحد|حد|شاهد)|ما\s?شاف(ني|ها)?\s+(حد|حتي\s+واحد)|"
                              r"حتي\s+واحد\s+ما\s?شاف|بلا\s+شهود|temoin|witness")),
    ("unknown", re.compile(r"ما\s?عرفتش\s+(مزيان\s+)?(كيفاش|شكون)|مجهول|inconnu|unknown")),
)


def find_weak(original: list[str], norm: list[str], latin: str) -> dict | None:
    joined = " ".join(norm) + " " + latin
    words = [label for label, rx in _WEAK if rx.search(joined)]
    return {"words": words, "quotes": [" ".join(original)]} if words else None


# --------------------------------------------------------------------------- entry point

def extract_facts(text: str, t_start: float, t_end: float) -> dict[str, dict[str, Any]]:
    """Facts of a Darija transcript, in the shape ``audio_agent.extract_facts`` returns."""
    original, norm = tokens(text)
    latin = strip_accents(" ".join(w for w in original if re.search("[A-Za-z]", w)))
    nums = numbers(norm)
    where = {"segment": 0, "t_start": round(t_start, 1), "t_end": round(t_end, 1)}
    facts: dict[str, dict[str, Any]] = {}
    d = find_date(original, norm, nums)
    if d:
        facts["date"] = {**d, **where}
    a = find_amount(original, norm, nums)
    if a:
        facts["amount"] = {**a, **where}
    z = find_zones(original, norm, latin)
    if z:
        facts["zone"] = {**z, "t_start": where["t_start"], "t_end": where["t_end"]}
    ty = find_type(original, norm)
    if ty:
        facts["type"] = ty
    w = find_weak(original, norm, latin)
    if w:
        facts["weak"] = w
    return facts
