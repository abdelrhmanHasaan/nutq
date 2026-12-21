"""Arabic text normalisation for ASR scoring.

Two profiles are supported and both are reported in the README:

  identity : lowercase-free, punctuation-free, whitespace-collapsed only.
             Diacritics, tatweel and alef variants are left exactly as written.
  ar       : the full Arabic normalisation used for the headline table.

The profile is a scoring decision, not a preprocessing decision: the raw
hypothesis and the raw reference are always stored next to the normalised ones,
so any number in the results table can be recomputed under either profile.
"""

import re
import unicodedata

# Harakat / tanwin / shadda / sukun / superscript alef (U+0670) and the
# Quranic annotation block (U+06D6-U+06ED). These carry pronunciation but not
# identity, and models almost never emit them.
DIACRITICS = re.compile("[\u064B-\u065F\u0670\u06D6-\u06ED]")
TATWEEL = "\u0640"

ALEF_VARIANTS = {"\u0623": "\u0627", "\u0625": "\u0627", "\u0622": "\u0627", "\u0671": "\u0627"}
YA_VARIANTS = {"\u0649": "\u064A", "\u06CC": "\u064A"}
TA_MARBUTA = {"\u0629": "\u0647"}
HAMZA_CARRIERS = {"\u0624": "\u0648", "\u0626": "\u064A"}

ARABIC_INDIC = {chr(0x0660 + i): str(i) for i in range(10)}
EXTENDED_ARABIC_INDIC = {chr(0x06F0 + i): str(i) for i in range(10)}

_WS = re.compile(r"\s+")


def _strip_punct_and_symbols(text):
    out = []
    for ch in text:
        cat = unicodedata.category(ch)
        if cat[0] in ("P", "S") or cat in ("Cf", "Cc", "Mn", "Me"):
            out.append(" ")
        else:
            out.append(ch)
    return "".join(out)


def normalize(text, profile="ar"):
    """Return the scoring form of `text` under `profile`."""
    if text is None:
        return ""
    if profile == "identity":
        t = _strip_punct_and_symbols(text)
        return _WS.sub(" ", t).strip()

    if profile != "ar":
        raise ValueError("unknown profile: %r" % (profile,))

    t = DIACRITICS.sub("", text)
    t = t.replace(TATWEEL, "")
    for src, dst in ALEF_VARIANTS.items():
        t = t.replace(src, dst)
    for src, dst in YA_VARIANTS.items():
        t = t.replace(src, dst)
    for src, dst in HAMZA_CARRIERS.items():
        t = t.replace(src, dst)
    for src, dst in TA_MARBUTA.items():
        t = t.replace(src, dst)
    for src, dst in ARABIC_INDIC.items():
        t = t.replace(src, dst)
    for src, dst in EXTENDED_ARABIC_INDIC.items():
        t = t.replace(src, dst)
    t = _strip_punct_and_symbols(t)
    return _WS.sub(" ", t).strip()


def tokens(text, profile="ar"):
    return normalize(text, profile).split()
