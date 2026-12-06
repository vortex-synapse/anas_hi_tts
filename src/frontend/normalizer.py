"""Hinglish-to-Devanagari text normalizer for canonical TTS input.

Unifies Romanized Hindi, Indian English loanwords, Arabic/Devanagari numerals,
currencies, percentages, and Indian abbreviations into NFC Devanagari while
preserving prosody punctuation (',', '.', '!', '?', '...', '।').
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

from src.frontend.transliterator import transliterate_word

DEFAULT_OVERRIDES_PATH = (
    Path(__file__).resolve().parents[2] / "configs" / "hinglish_overrides.json"
)

_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

# Canonical Hindi spoken words for 0..99.
_HINDI_0_TO_99 = [
    "शून्य", "एक", "दो", "तीन", "चार", "पांच", "छह", "सात", "आठ", "नौ",
    "दस", "ग्यारह", "बारह", "तेरह", "चौदह", "पंद्रह", "सोलह", "सत्रह", "अठारह", "उन्नीस",
    "बीस", "इक्कीस", "बाईस", "तेईस", "चौबीस", "पच्चीस", "छब्बीस", "सत्ताईस", "अट्ठाईस", "उनतीस",
    "तीस", "इकतीस", "बत्तीस", "तैंतीस", "चौंतीस", "पैंतीस", "छत्तीस", "सैंतीस", "अड़तीस", "उनतालीस",
    "चालीस", "इकतालीस", "बयालीस", "तैंतालीस", "चवालीस", "पैंतालीस", "छियालीस", "सैंतालीस", "अड़तालीस", "उनचास",
    "पचास", "इक्यावन", "बावन", "तिरपन", "चौवन", "पचपन", "छप्पन", "सत्तावन", "अट्ठावन", "उनसठ",
    "साठ", "इकसठ", "बासठ", "तिरसठ", "चौंसठ", "पैंसठ", "छियासठ", "सड़सठ", "अड़सठ", "उनहत्तर",
    "सत्तर", "इकहत्तर", "बहत्तर", "तिहत्तर", "चौहत्तर", "पचहत्तर", "छिहत्तर", "सतहत्तर", "अठहत्तर", "उन्यासी",
    "अस्सी", "इक्यासी", "बयासी", "तिरासी", "चौरासी", "पचासी", "छियासी", "सत्तासी", "अट्ठासी", "नवासी",
    "नब्बे", "इक्यानबे", "बानवे", "तिरानवे", "चौरानवे", "पचानवे", "छियानवे", "सत्तानवे", "अट्ठानवे", "निन्यानवे",
]

_CURRENCY_SCALES: dict[str, str] = {
    "k": "हज़ार",
    "lakh": "लाख",
    "lakhs": "लाख",
    "lac": "लाख",
    "lacs": "लाख",
    "crore": "करोड़",
    "crores": "करोड़",
    "cr": "करोड़",
    "million": "मिलियन",
    "billion": "बिलियन",
}

_ABBREVIATIONS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bDr\.?(?=\s|$)", re.IGNORECASE), "डॉक्टर"),
    (re.compile(r"\bMrs\.?(?=\s|$)", re.IGNORECASE), "मिसेज़"),
    (re.compile(r"\bMr\.?(?=\s|$)", re.IGNORECASE), "मिस्टर"),
    (re.compile(r"\bMs\.?(?=\s|$)", re.IGNORECASE), "मिस"),
    (re.compile(r"\bProf\.?(?=\s|$)", re.IGNORECASE), "प्रोफ़ेसर"),
    (re.compile(r"\bEr\.?(?=\s|$)", re.IGNORECASE), "इंजीनियर"),
    (re.compile(r"\bSmt\.?(?=\s|$)", re.IGNORECASE), "श्रीमती"),
    (re.compile(r"\bShri\b|\bSh\.", re.IGNORECASE), "श्री"),
    (re.compile(r"\bSr\.?(?=\s|$)", re.IGNORECASE), "सीनियर"),
    (re.compile(r"\bJr\.?(?=\s|$)", re.IGNORECASE), "जूनियर"),
    (re.compile(r"\bNo\.(?=\s*\d|\s|$)", re.IGNORECASE), "नंबर"),
    (re.compile(r"\bPvt\.?(?=\s|$)", re.IGNORECASE), "प्राइवेट"),
    (re.compile(r"\bLtd\.?(?=\s|$)", re.IGNORECASE), "लिमिटेड"),
    (re.compile(r"\bGovt\.?(?=\s|$)", re.IGNORECASE), "गवर्नमेंट"),
    (re.compile(r"\bDept\.?(?=\s|$)", re.IGNORECASE), "डिपार्टमेंट"),
    (re.compile(r"\bApprox\.?(?=\s|$)", re.IGNORECASE), "अप्रॉक्स"),
    (re.compile(r"\be\.g\.", re.IGNORECASE), "जैसे"),
    (re.compile(r"\bi\.e\.", re.IGNORECASE), "यानी"),
    (re.compile(r"\betc\.?", re.IGNORECASE), "आदि"),
    (re.compile(r"\bvs\.?(?=\s|$)", re.IGNORECASE), "बनाम"),
    (re.compile(r"(?<=\d)\s*km\.?\b", re.IGNORECASE), " किलोमीटर"),
    (re.compile(r"(?<=\d)\s*kg\.?\b", re.IGNORECASE), " किलोग्राम"),
    (re.compile(r"(?<=\d)\s*hrs?\.?\b", re.IGNORECASE), " घंटे"),
    (re.compile(r"(?<=\d)\s*mins?\.?\b", re.IGNORECASE), " मिनट"),
    (re.compile(r"(?<=\d)\s*secs?\.?\b", re.IGNORECASE), " सेकंड"),
]

_TOKEN_RE = re.compile(
    r"(\.\.\.|[,\.!\?।]|[\u0900-\u097F]+|[A-Za-z]+(?:'[A-Za-z]+)?|\s+)"
)


def int_to_hindi(n: int) -> str:
    """Convert a non-negative integer into spoken Hindi words using Indian grouping."""
    if n < 0:
        return "माइनस " + int_to_hindi(-n)
    if n < 100:
        return _HINDI_0_TO_99[n]

    parts: list[str] = []
    units = [
        (10_000_000_000, "खरब"),
        (1_000_000_000, "अरब"),
        (10_000_000, "करोड़"),
        (100_000, "लाख"),
        (1_000, "हज़ार"),
        (100, "सौ"),
    ]
    rem = n
    for divisor, label in units:
        if rem >= divisor:
            q, rem = divmod(rem, divisor)
            if divisor >= 10_000_000 and q >= 100:
                parts.append(int_to_hindi(q))
            else:
                parts.append(_HINDI_0_TO_99[q])
            parts.append(label)
    if rem > 0:
        parts.append(_HINDI_0_TO_99[rem])
    return " ".join(parts)


def number_str_to_hindi(num_str: str) -> str:
    """Convert an integer or decimal numeric string into spoken Devanagari Hindi."""
    cleaned = num_str.replace(",", "").strip()
    if not cleaned:
        return ""
    if cleaned.startswith("-"):
        return "माइनस " + number_str_to_hindi(cleaned[1:])
    if "." in cleaned:
        int_part, frac_part = cleaned.split(".", 1)
        head = int_to_hindi(int(int_part)) if int_part else _HINDI_0_TO_99[0]
        frac_words = " ".join(_HINDI_0_TO_99[int(d)] for d in frac_part if d.isdigit())
        return f"{head} दशमलव {frac_words}".strip()
    return int_to_hindi(int(cleaned))


class HinglishNormalizer:
    """Canonical Hinglish-to-Devanagari frontend normalizer."""

    def __init__(self, overrides_path: Path | str | None = None) -> None:
        path = Path(overrides_path) if overrides_path else DEFAULT_OVERRIDES_PATH
        with path.open("r", encoding="utf-8") as fh:
            raw: dict[str, str] = json.load(fh)
        self.overrides: dict[str, str] = {
            k.strip().lower(): unicodedata.normalize("NFC", v.strip())
            for k, v in raw.items()
        }

    def _expand_currency(self, text: str) -> str:
        pattern = re.compile(
            r"(?:₹\s*|Rs\.?\s*|INR\s*)(\d+(?:\.\d+)?)"
            r"(?:\s*(k|lakhs?|lacs?|crores?|cr|million|billion)\b)?",
            re.IGNORECASE,
        )

        def _repl(match: re.Match[str]) -> str:
            num_str = match.group(1)
            scale = match.group(2)
            if scale:
                scale_word = _CURRENCY_SCALES[scale.lower()]
                return f"{number_str_to_hindi(num_str)} {scale_word} रुपये"
            if "." in num_str:
                rupee_part, paise_part = num_str.split(".", 1)
                rupee_val = int(rupee_part) if rupee_part else 0
                rupee_unit = "रुपया" if rupee_val == 1 else "रुपये"
                if len(paise_part) <= 2:
                    paise_val = int(paise_part.ljust(2, "0"))
                    if paise_val == 0:
                        return f"{int_to_hindi(rupee_val)} {rupee_unit}"
                    return f"{int_to_hindi(rupee_val)} {rupee_unit} {int_to_hindi(paise_val)} पैसे"
                return f"{number_str_to_hindi(num_str)} रुपये"
            val = int(num_str)
            unit = "रुपया" if val == 1 else "रुपये"
            return f"{int_to_hindi(val)} {unit}"

        return pattern.sub(_repl, text)

    def _expand_time(self, text: str) -> str:
        pattern = re.compile(
            r"\b(\d{1,2}):(\d{2})(?:\s*(AM|PM))?\b", re.IGNORECASE
        )

        def _repl(match: re.Match[str]) -> str:
            hh = int(match.group(1))
            mm = int(match.group(2))
            meridiem = match.group(3)
            spoken = int_to_hindi(hh) + (" बजे" if mm == 0 else f" बजकर {int_to_hindi(mm)} मिनट")
            if meridiem:
                spoken += " ए एम" if meridiem.upper() == "AM" else " पी एम"
            return spoken

        return pattern.sub(_repl, text)

    def _expand_percentages(self, text: str) -> str:
        return re.sub(
            r"(\d+(?:\.\d+)?)\s*%",
            lambda m: f"{number_str_to_hindi(m.group(1))} प्रतिशत",
            text,
        )

    def _expand_ordinals_and_numbers(self, text: str) -> str:
        ordinal_map = {"1st": "फर्स्ट", "2nd": "सेकंड", "3rd": "थर्ड"}

        def _ord_repl(match: re.Match[str]) -> str:
            token = match.group(0).lower()
            if token in ordinal_map:
                return ordinal_map[token]
            digits = match.group(1)
            return f"{int_to_hindi(int(digits))}वां"

        text = re.sub(r"\b(\d+)(?:st|nd|rd|th)\b", _ord_repl, text, flags=re.IGNORECASE)
        text = re.sub(r"(?<=\d)\s*-\s*(?=\d)", " से ", text)
        return re.sub(
            r"(?:(?<=^)|(?<=\s))-\d+(?:\.\d+)?|\d+(?:\.\d+)?",
            lambda m: number_str_to_hindi(m.group(0)),
            text,
        )

    def _normalize_word(self, token: str) -> str:
        lower = token.lower()
        if lower in self.overrides:
            return self.overrides[lower]
        if lower.endswith("'s") and lower[:-2] in self.overrides:
            return self.overrides[lower[:-2]] + "्स"
        return transliterate_word(token)

    def normalize(self, text: str) -> str:
        """Normalize Hinglish/Hindi input into canonical NFC Devanagari."""
        if not text or not text.strip():
            return ""

        s = unicodedata.normalize("NFC", text)
        s = s.translate(_DEVANAGARI_DIGITS)
        s = s.replace("…", "...").replace("—", ", ").replace("–", " ")

        # Strip formatting commas inside numbers (e.g. 1,25,000 -> 125000).
        s = re.sub(r"(?<=\d),(?=\d)", "", s)

        s = self._expand_currency(s)
        s = self._expand_time(s)
        s = self._expand_percentages(s)

        for pat, replacement in _ABBREVIATIONS:
            s = pat.sub(replacement, s)

        s = self._expand_ordinals_and_numbers(s)

        # Normalize hyphens/slashes between words into spaces for clean tokenization.
        s = re.sub(r"[-/]+", " ", s)

        pieces: list[str] = []
        for match in _TOKEN_RE.finditer(s):
            tok = match.group(0)
            if tok.isspace():
                pieces.append(" ")
            elif tok in {",", ".", "!", "?", "...", "।"}:
                pieces.append(tok)
            elif re.fullmatch(r"[\u0900-\u097F]+", tok):
                pieces.append(tok)
            elif re.search(r"[A-Za-z]", tok):
                pieces.append(self._normalize_word(tok))

        joined = "".join(pieces)
        # Collapse whitespace and tighten spaces before prosody punctuation.
        joined = re.sub(r"\s+", " ", joined).strip()
        joined = re.sub(r"\s+([,\.!\?।]|\.\.\.)", r"\1", joined)
        # Ensure space after punctuation when immediately followed by Devanagari text.
        joined = re.sub(r"(\.\.\.|[,\.!\?।])(?=[\u0900-\u097F])", r"\1 ", joined)
        return unicodedata.normalize("NFC", joined)


_DEFAULT_NORMALIZER: HinglishNormalizer | None = None


def normalize_text(text: str, overrides_path: Path | str | None = None) -> str:
    """Convenience wrapper using a cached default HinglishNormalizer."""
    global _DEFAULT_NORMALIZER
    if overrides_path is not None:
        return HinglishNormalizer(overrides_path=overrides_path).normalize(text)
    if _DEFAULT_NORMALIZER is None:
        _DEFAULT_NORMALIZER = HinglishNormalizer()
    return _DEFAULT_NORMALIZER.normalize(text)
