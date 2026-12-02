"""Sorani text normalisation.

The network works with 33 characters. Internally the letter heh is ھ (U+06BE), because ه and ھ look the same
in handwriting and were merged for training. For output, see to_standard().
"""
import unicodedata


def normalize(s):
    """Normalisation used for the training labels and for word lists (internal form)."""
    s = unicodedata.normalize("NFC", str(s))
    s = s.replace("ي", "ی").replace("ى", "ی").replace("ك", "ک").replace("ـ", "")
    for z in ("‌", "‍", "‎", "‏"):
        s = s.replace(z, "")
    s = s.replace("ه", "ھ")
    return "".join(ch for ch in s if not ch.isspace())


def to_standard(s):
    """Internal form -> standard Sorani spelling for display.

    Word-final ھ is the vowel ە (the same rule as in version 2 of the Sorani-HWord labels); every other ھ is
    written as ه (U+0647).
    """
    if s.endswith("ھ"):
        s = s[:-1] + "ە"
    return s.replace("ھ", "ه")
