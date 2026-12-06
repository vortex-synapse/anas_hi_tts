"""Unit tests for the Hinglish text normalization and transliteration frontend."""

from __future__ import annotations

import json
import re
from pathlib import Path

from src.frontend.normalizer import HinglishNormalizer, normalize_text
from src.frontend.transliterator import transliterate_word


def test_overrides_has_at_least_100_entries() -> None:
    cfg_path = Path("configs/hinglish_overrides.json")
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert len(data) >= 100
    for required in ("mai", "main", "hu", "hoon", "nahi", "office", "meeting", "boss", "leave"):
        assert required in data


def test_pure_hindi_preserved_with_prosody_punctuation() -> None:
    src = "नमस्ते, आज का मौसम बहुत अच्छा है। क्या तुम आओगे?"
    out = normalize_text(src)
    assert out == src


def test_pure_romanized_hinglish() -> None:
    src = "Bhai, kal mai office nahi aaunga kyunki meeting hai!"
    out = normalize_text(src)
    assert "भाई," in out
    assert "कल मैं ऑफिस नहीं आऊंगा क्योंकि मीटिंग है!" in out
    assert not re.search(r"[A-Za-z0-9]", out)


def test_mixed_script_hinglish_sentence() -> None:
    src = "Boss को बता देना kal मैं leave पर रहूँगा"
    out = normalize_text(src)
    assert out == "बॉस को बता देना कल मैं लीव पर रहूँगा"
    assert not re.search(r"[A-Za-z0-9]", out)


def test_numbers_currency_percentages_and_devanagari_digits() -> None:
    norm = HinglishNormalizer()
    assert norm.normalize("₹500") == "पांच सौ रुपये"
    assert norm.normalize("Rs. 1,250") == "एक हज़ार दो सौ पचास रुपये"
    assert norm.normalize("₹150.50") == "एक सौ पचास रुपये पचास पैसे"
    assert norm.normalize("२५% discount") == "पच्चीस प्रतिशत डिस्काउंट"
    assert norm.normalize("₹५००") == "पांच सौ रुपये"
    assert norm.normalize("Dr. Sharma 10:30 AM par ready hain.") == (
        "डॉक्टर शर्मा दस बजकर तीस मिनट ए एम पर रेडी हैं."
    )
    assert norm.normalize("10-15 mins aur -5 degree") == "दस से पंद्रह मिनट और माइनस पांच डिग्री"


def test_ellipsis_and_prosody_punctuation_preserved() -> None:
    out = normalize_text("Yaar... kya problem hai?! Batao, please.")
    assert out == "यार... क्या प्रॉब्लम है?! बताओ, प्लीज़."


def test_transliterator_vowel_length_nukta_aspiration_and_halant() -> None:
    # Vowel length contrast
    assert transliterate_word("kam") == "कम"
    assert transliterate_word("kaam") == "काम"
    assert transliterate_word("din") == "दिन"
    assert transliterate_word("deen") == "दीन"
    assert transliterate_word("pul") == "पुल"
    assert transliterate_word("pool") == "पूल"

    # Aspiration contrast
    assert transliterate_word("kaal") == "काल"
    assert transliterate_word("khaal") == "खाल"
    assert transliterate_word("taal") == "ताल"
    assert transliterate_word("thaal") == "थाल"
    assert transliterate_word("pal") == "पल"
    assert transliterate_word("phal") == "फल"

    # Nukta preservation (ज़, फ़, क़)
    assert transliterate_word("zara") == "ज़रा"
    assert transliterate_word("baaz") == "बाज़"
    assert transliterate_word("saaf") == "साफ़"
    assert transliterate_word("qalam") == "क़लम"

    # Consonant clusters / halant and schwa deletion at word end
    assert transliterate_word("dost") == "दोस्त"
    assert transliterate_word("kismat") == "किस्मत"
    assert transliterate_word("shakti") == "शक्ति"
    assert transliterate_word("pyaar") == "प्यार"
