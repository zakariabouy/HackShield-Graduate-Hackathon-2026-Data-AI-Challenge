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


def compatible(a: set[str], b: set[str]) -> bool:
    """True when two zone sets can describe the same damage (empty means unknown)."""
    if not a or not b:
        return True
    if a & b:
        return True
    return False
