"""Phonetic Roman-to-Devanagari transliteration fallback engine for Hinglish.

Handles vowel length (a/aa, i/ee, u/oo, e/ai, o/au), aspiration (kh, gh, chh,
jh, tth, th, ddh, dh, ph, bh, sh), nukta consonants (q, z, f, kh., gh., r., rh.),
and Hindi schwa / virama (halant) elision rules without external binaries.
"""

from __future__ import annotations

import re
import unicodedata

VIRAMA = "\u094d"
ANUSVARA = "\u0902"
NUKTA = "\u093c"

# Ordered longest-first for greedy matching.
VOWEL_RULES: list[tuple[str, str, str]] = [
    ("aa", "आ", "ा"),
    ("ā", "आ", "ा"),
    ("ee", "ई", "ी"),
    ("ii", "ई", "ी"),
    ("ī", "ई", "ी"),
    ("oo", "ऊ", "ू"),
    ("uu", "ऊ", "ू"),
    ("ū", "ऊ", "ू"),
    ("ai", "ऐ", "ै"),
    ("ae", "ऐ", "ै"),
    ("au", "औ", "ौ"),
    ("ou", "औ", "ौ"),
    ("aw", "औ", "ौ"),
    ("a", "अ", ""),
    ("i", "इ", "ि"),
    ("u", "उ", "ु"),
    ("e", "ए", "े"),
    ("o", "ओ", "ो"),
]

# Ordered longest-first so aspirated/nukta clusters match before single consonants.
CONSONANT_RULES: list[tuple[str, str]] = [
    ("chh", "छ"),
    ("tth", "ठ"),
    ("ddh", "ढ"),
    ("ksh", "क्ष"),
    ("shh", "ष"),
    ("kh.", "ख" + NUKTA),
    ("gh.", "ग" + NUKTA),
    ("rh.", "ढ" + NUKTA),
    ("ph.", "फ" + NUKTA),
    ("khh", "ख" + NUKTA),
    ("ghh", "ग" + NUKTA),
    ("kh", "ख"),
    ("gh", "घ"),
    ("ch", "च"),
    ("jh", "झ"),
    ("th", "थ"),
    ("dh", "ध"),
    ("ph", "फ"),
    ("bh", "भ"),
    ("sh", "श"),
    ("zh", "ज" + NUKTA),
    ("r.", "ड" + NUKTA),
    ("j.", "ज" + NUKTA),
    ("q", "क" + NUKTA),
    ("z", "ज" + NUKTA),
    ("f", "फ" + NUKTA),
    ("k", "क"),
    ("g", "ग"),
    ("j", "ज"),
    ("t", "त"),
    ("d", "द"),
    ("n", "न"),
    ("p", "प"),
    ("b", "ब"),
    ("m", "म"),
    ("y", "य"),
    ("r", "र"),
    ("l", "ल"),
    ("v", "व"),
    ("w", "व"),
    ("s", "स"),
    ("h", "ह"),
]

_ASCII_WORD_RE = re.compile(r"[A-Za-z]+(?:\.[A-Za-z]*)*")


def _match_vowel(word: str, pos: int) -> tuple[str, str, str] | None:
    for roman, indep, matra in VOWEL_RULES:
        if word.startswith(roman, pos):
            return roman, indep, matra
    return None


def _match_consonant(word: str, pos: int) -> tuple[str, str] | None:
    if word[pos] == "c":
        next_ch = word[pos + 1] if pos + 1 < len(word) else ""
        if word.startswith("chh", pos):
            return "chh", "छ"
        if word.startswith("ch", pos):
            return "ch", "च"
        return ("c", "स") if next_ch in {"e", "i", "y"} else ("c", "क")

    if word[pos] == "x":
        if pos == 0:
            return "x", "ज" + NUKTA
        return "x", "क" + VIRAMA + "स"

    for roman, dev in CONSONANT_RULES:
        if word.startswith(roman, pos):
            return roman, dev
    return None


def transliterate_word(word: str) -> str:
    """Transliterate a single Romanized Hindi/Hinglish token to NFC Devanagari."""
    if not word:
        return word
    if not re.search(r"[A-Za-z]", word):
        return unicodedata.normalize("NFC", word)

    w = word.lower().strip()
    if w.endswith("'s"):
        base = transliterate_word(w[:-2])
        return unicodedata.normalize("NFC", base + "्स")
    w = w.replace("'", "")

    out: list[str] = []
    pos = 0
    n = len(w)
    pending_consonant = False

    while pos < n:
        ch = w[pos]
        if ch == ".":
            pos += 1
            continue

        # Handle nasalization cluster 'ng' after a vowel/schwa-bearing syllable.
        if (
            not pending_consonant
            and w.startswith("ng", pos)
            and pos > 0
            and (pos + 2 == n or w[pos + 2] not in {"n"})
        ):
            out.append(ANUSVARA)
            out.append("ग")
            pos += 2
            pending_consonant = True
            continue

        v_match = _match_vowel(w, pos)
        if v_match is not None:
            roman, indep, matra = v_match
            is_final_short_a = roman == "a" and pos + 1 == n
            if pending_consonant:
                if is_final_short_a:
                    # Word-final '-a' in Romanized Hindi (e.g. mera, zara, faisla) denotes 'ा'.
                    out.append("ा")
                elif matra:
                    out.append(matra)
                pending_consonant = False
            else:
                out.append("आ" if is_final_short_a and pos > 0 else indep)
            pos += len(roman)
            continue

        c_match = _match_consonant(w, pos)
        if c_match is not None:
            roman, dev = c_match
            if pending_consonant:
                out.append(VIRAMA)
            out.append(dev)
            pos += len(roman)
            pending_consonant = True
            continue

        # Unknown non-ASCII or digit character passthrough.
        if pending_consonant:
            pending_consonant = False
        out.append(ch)
        pos += 1

    # Word-final consonant drops trailing virama in standard Hindi orthography.
    return unicodedata.normalize("NFC", "".join(out))


def transliterate_text(text: str) -> str:
    """Transliterate Romanized tokens in text while keeping Devanagari and punctuation."""
    normalized = unicodedata.normalize("NFC", text)
    return _ASCII_WORD_RE.sub(lambda m: transliterate_word(m.group(0)), normalized)
