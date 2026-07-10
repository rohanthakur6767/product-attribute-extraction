"""Phrase matching for color, embellishment and single-attribute fallback."""

import re
from typing import Dict, List, Optional

from .normalize import clean
from .schema import SINGLE_ATTRS, vocab

# Extra surface forms mapped to canonical labels (canonical -> cleaned variants).
SINGLE_SYNONYMS: Dict[str, List[str]] = {
    # silhouette
    "fitted": ["fitted", "form fitting", "body con", "bodycon"],
    # neckline
    "v-neck": ["v neck", "v neckline", "deep v neckline", "deep v"],
    "off-shoulder": ["off shoulder", "off the shoulder"],
    "one-shoulder": ["one shoulder"],
    "high-neck": ["high neck", "high neckline"],
    "bateau": ["boat neck", "boat neckline", "bateau"],
    "cowl": ["cowl neck", "cowl neckline"],
    "scoop": ["scoop neck", "scoop neckline"],
    "sweetheart": ["sweetheart"],
    "illusion": ["illusion neckline"],
    # sleeve
    "cap sleeves": ["cap sleeve", "cap sleeves"],
    "long sleeves": ["long sleeve", "long sleeves"],
    "short sleeves": ["short sleeve", "short sleeves"],
    "puff sleeves": ["puff sleeve", "puff sleeves"],
    "bell sleeves": ["bell sleeve", "bell sleeves"],
    "flutter sleeves": ["flutter sleeve", "flutter sleeves"],
    "three-quarter sleeves": ["three quarter sleeve", "three quarter sleeves", "3 4 sleeve"],
    "spaghetti straps": ["spaghetti strap", "spaghetti straps"],
    # length
    "high-low": ["high low", "hi low"],
}

EMBELLISHMENT_SYNONYMS: Dict[str, List[str]] = {
    "pleated bodice": ["pleated bodice"],
    "corset bodice": ["corset bodice"],
    "corset back": ["corset back", "lace up corset back"],
    "lace-up back": ["lace up back"],
    "ruched waist": ["ruched waist"],
    "ruched bodice": ["ruched bodice"],
    "beaded waist": ["beaded waist"],
    "beaded bodice": ["beaded bodice"],
    "beaded neckline": ["beaded neckline"],
    "sequin detail": ["sequin detail"],
    "feather trim": ["feather trim"],
    "floral embroidery": ["floral embroidery"],
    "floral applique": ["floral applique", "floral appliqu"],
    "scalloped hem": ["scalloped hem"],
    "scalloped neckline": ["scalloped neckline", "scalloped v neckline"],
    "layered skirt": ["layered skirt", "layered tulle skirt"],
    "tiered skirt": ["tiered skirt"],
    "open back": ["open back"],
    "keyhole back": ["keyhole back"],
    "keyhole neckline": ["keyhole neckline"],
    "cowl back": ["cowl back"],
    "side slit": ["side slit"],
    "high slit": ["high slit", "thigh high slit", "thigh slit"],
    "draped bodice": ["draped bodice"],
    "draped": ["draped"],
    "sweep train": ["sweep train"],
    "chapel train": ["chapel train"],
    "bow": ["bow"],
    "sash": ["sash"],
    "ruffles": ["ruffles", "ruffle detail", "ruffle"],
    "rhinestone waist": ["rhinestone waist", "rhinestone"],
    "fringe hem": ["fringe hem"],
    "fringe": ["fringe"],
    "illusion back": ["illusion back"],
    "illusion sleeves": ["illusion sleeves", "illusion long sleeves", "long illusion sleeves"],
}

# Canonical color -> surface forms (gold-set shades plus a small base palette).
COLOR_SYNONYMS: Dict[str, List[str]] = {
    "royal navy": ["royal navy"],
    "navy blue": ["navy blue"],
    "navy": ["navy"],
    "dusty blue": ["dusty blue"],
    "dusty rose": ["dusty rose"],
    "rose gold": ["rose gold"],
    "forest green": ["forest green"],
    "blush pink": ["blush pink"],
    "blush": ["blush"],
    "sage": ["sage"],
    "ivory": ["ivory"],
    "champagne": ["champagne"],
    "burgundy": ["burgundy"],
    "emerald": ["emerald"],
    "mauve": ["mauve"],
    "wine": ["wine"],
    "teal": ["teal"],
    "lavender": ["lavender"],
    "coral": ["coral"],
    "gold": ["gold"],
    "silver": ["silver"],
    "black": ["black"],
    "white": ["white"],
    "red": ["red"],
    "pink": ["pink"],
    "blue": ["blue"],
    "green": ["green"],
    "purple": ["purple"],
    "peach": ["peach"],
    "nude": ["nude"],
}


def _surface_forms(canonical: str, extra: Dict[str, List[str]]) -> List[str]:
    # Canonical value's own cleaned form plus its synonyms.
    forms = {clean(canonical)}
    for syn in extra.get(canonical, []):
        forms.add(clean(syn))
    return [f for f in forms if f]


def _compile(value_to_forms: Dict[str, List[str]]) -> List[tuple]:
    # Longest surface forms first so "navy blue" wins over "blue".
    entries = []
    for canonical, forms in value_to_forms.items():
        for form in forms:
            pattern = re.compile(r"\b" + re.escape(form) + r"\b")
            entries.append((canonical, form, pattern))
    entries.sort(key=lambda e: len(e[1]), reverse=True)
    return [(canonical, pattern) for canonical, _, pattern in entries]


class Gazetteer:
    """Phrase matcher built from the schema vocabulary and synonym tables."""

    def __init__(self) -> None:
        # Single-value attribute matchers (used only as a fallback).
        self._single = {}
        for attr in SINGLE_ATTRS:
            mapping = {v: _surface_forms(v, SINGLE_SYNONYMS) for v in vocab(attr)}
            self._single[attr] = _compile(mapping)

        emb = {v: _surface_forms(v, EMBELLISHMENT_SYNONYMS)
               for v in set(EMBELLISHMENT_SYNONYMS) | set(vocab("embellishment"))}
        self._embellishment = _compile(emb)

        col = {v: _surface_forms(v, COLOR_SYNONYMS) for v in COLOR_SYNONYMS}
        self._colors = _compile(col)

    # -- single value (first / longest match wins) --
    def match_single(self, attr: str, cleaned_text: str) -> Optional[str]:
        for canonical, pattern in self._single.get(attr, []):
            if pattern.search(cleaned_text):
                return canonical
        return None

    # -- multi value (all non-overlapping matches, longest first) --
    def _match_multi(self, entries, cleaned_text: str) -> List[str]:
        found, remaining = [], cleaned_text
        for canonical, pattern in entries:
            if canonical in found:
                continue
            m = pattern.search(remaining)
            if m:
                found.append(canonical)
                # Blank the matched span so shorter sub-phrases don't re-match.
                remaining = remaining[: m.start()] + " " * (m.end() - m.start()) + remaining[m.end():]
        return found

    def match_embellishment(self, cleaned_text: str) -> List[str]:
        return self._match_multi(self._embellishment, cleaned_text)

    def match_color(self, cleaned_text: str) -> List[str]:
        return self._match_multi(self._colors, cleaned_text)

    def mask_embellishment(self, cleaned_text: str) -> str:
        # Blank embellishment phrases before fabric matching so trims like
        # "sequin detail" or "lace-up back" aren't mistaken for the material.
        remaining = cleaned_text
        for _, pattern in self._embellishment:
            m = pattern.search(remaining)
            while m:
                remaining = remaining[: m.start()] + " " * (m.end() - m.start()) + remaining[m.end():]
                m = pattern.search(remaining)
        return remaining
