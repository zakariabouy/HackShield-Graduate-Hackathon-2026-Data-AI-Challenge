"""Vehicle-zone vocabulary shared by the form, document and image agents (FR + EN)."""

from __future__ import annotations

import re
import unicodedata

# canonical zone -> keywords (accents stripped, lower case)
_ZONE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "front": ("front", "avant", "de face", "pare-chocs avant", "bumper", "capot", "hood", "headlight", "phare"),
    "rear": ("rear", "arriere", "back", "coffre", "trunk", "pare-chocs arriere", "tailgate"),
    "left": ("left", "gauche", "driver side"),
    "right": ("right", "droit", "droite", "passenger side"),
    "side": ("lateral", "side", "cote", "portiere", "door", "aile", "fender", "flank"),
    "roof": ("roof", "toit"),
    "glass": ("windshield", "pare-brise", "vitre", "window", "glass"),
    "engine": ("engine", "moteur", "gearbox", "boite de vitesse", "mechanical", "mecanique"),
}


def strip_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c)).lower()


# Moroccan Darija in Latin letters, as people type it ("mn lor", "jiha lisriya"). Whole words only.
_DARIJA_LATIN: dict[str, tuple[str, ...]] = {
    "rear": ("lor", "lour", "llor", "lcoffre", "lkofr", "kofr", "lmalle"),
    "front": ("l9eddam", "9eddam", "lqeddam", "qeddam", "l9dam", "9dam", "lgeddam", "lcapot", "capot"),
    "left": ("lisser", "liser", "lisr", "isser", "ysser", "lissr", "lisriya", "lisria", "liseria", "lgauche"),
    "right": ("limen", "limn", "imen", "ymen", "limna", "limniya", "limnia", "ldroite"),
    "side": ("jenb", "jnb", "ljenb", "ljnb", "lbab", "bab", "lportiere"),
    "glass": ("zaj", "zzaj", "jaj", "ljaj", "lparebrise"),
    "engine": ("lmoteur", "moteur", "lmotor"),
}
_DARIJA_LATIN_HINTS = {"wahed", "wa7ed", "dyal", "dial", "kont", "kent", "drebni", "drbatni", "drbni", "tomobil", "tonobil",
                       "f", "mn", "w", "had", "bzaf", "t3wej", "tharres", "mcha", "ana", "chi", "lli", "3la", "m3a", "ma",
                       "kan", "kanet", "jat", "ja", "tsedmat", "tsdem", "ksida", "wa9ef", "wa9fa", "l7mer", "dow"}
_FR_EN_HINTS = {"the", "a", "an", "and", "of", "to", "in", "on", "at", "my", "was", "is", "with", "while", "i", "it", "car",
                "le", "la", "les", "un", "une", "des", "de", "du", "et", "en", "au", "sur", "ma", "mon", "je", "j", "est",
                "a", "dans", "avec", "pendant", "lors", "par", "vehicule", "voiture", "impact", "choc", "collision",
                "damage", "dommage", "after", "apres", "no", "sans", "without", "failure", "panne", "theft", "vol",
                "accident", "sinistre", "incident", "front", "rear", "left", "right", "avant", "arriere", "gauche", "droite"}


def darija_zones(text: str) -> set[str]:
    """Zones named in Darija, in Latin or Arabic letters."""
    t = strip_accents(text or "")
    words = set(re.findall(r"[a-z0-9']+", t))
    found = {zone for zone, vocab in _DARIJA_LATIN.items() if words & set(vocab)}
    if any("\u0600" <= c <= "\u06ff" for c in text or ""):
        from .agents import darija  # Arabic-letter lexicon shared with the recorded statements

        fact = darija.extract_facts(text, 0.0, 0.0).get("zone")
        found |= set(fact.get("zones", []) if isinstance(fact, dict) else fact or [])
    return found


def language_read(text: str) -> bool:
    """False when a description of some length has no French or English word the rules know and
    no zone could be read from it: the system cannot claim to have checked it."""
    t = strip_accents(text or "")
    words = re.findall(r"[a-z']+", t)
    arabic = sum("\u0600" <= c <= "\u06ff" for c in text or "")
    if len(words) < 4 and arabic < 8:
        return True  # too short to judge
    known = sum(w in _FR_EN_HINTS for w in words)
    return known >= max(2, len(words) // 8) and arabic <= len(t) * 0.3


def zones_in(text: str) -> set[str]:
    """Return the canonical zones mentioned in a free-text string."""
    t = strip_accents(text or "")
    found: set[str] = set()
    for zone, words in _ZONE_KEYWORDS.items():
        for w in words:
            if re.search(r"(?<![a-z])" + re.escape(w) + r"(?![a-z])", t):
                found.add(zone)
                break
    # "pare-chocs arriere" also contains "avant"? no; but "avant gauche" on a door means a side panel.
    if {"side", "front"} <= found and ("portiere" in t or "door" in t or "aile" in t or "fender" in t):
        found.discard("front")  # front-left door/fender is a side impact, not a frontal one
    if "left" in found or "right" in found:
        found.add("side")
    return found


SIDES = frozenset({"left", "right"})


def compatible(a: set[str], b: set[str]) -> bool:
    """True when two zone sets can describe the same damage (empty means unknown).

    ``zones_in`` adds "side" to every left or right zone, so opposite sides are checked first:
    without that, {"left", "side"} and {"right", "side"} would agree through "side"."""
    if not a or not b:
        return True
    sa, sb = a & SIDES, b & SIDES
    if sa and sb and not sa & sb:
        return False
    if a & b:
        return True
    return False


def describe(zones) -> str:
    """Zones in words for a handler: {"right", "side"} -> "the right side",
    {"front", "glass"} -> "the front and the glass"."""
    z = set(zones)
    parts = [f"the {s} side" for s in sorted(z & SIDES)]
    if parts:
        z -= SIDES | {"side"}
    parts += [f"the {w}" for w in sorted(z)]
    return " and ".join(parts) or "no zone"
