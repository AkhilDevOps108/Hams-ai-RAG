from __future__ import annotations

import re
import unicodedata


MOJIBAKE_MARKERS = ("Ø", "Ù", "Â", "â", "ï")


def _text_score(text: str) -> int:
    arabic = sum(1 for char in text if "\u0600" <= char <= "\u06ff")
    bad = sum(text.count(marker) for marker in MOJIBAKE_MARKERS)
    return arabic * 4 - bad * 3


def _repair_fragment(text: str) -> str:
    best = text
    best_score = _text_score(text)
    for encoding in ("latin-1", "cp1252"):
        try:
            candidate = text.encode(encoding).decode("utf-8")
        except UnicodeError:
            continue
        candidate_score = _text_score(candidate)
        if candidate_score > best_score:
            best = candidate
            best_score = candidate_score
    return best


def repair_text(text: str) -> str:
    return "\n".join(_repair_fragment(line) for line in text.splitlines())


def normalize_search_text(text: str) -> str:
    text = repair_text(text)
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u0640", "")
    text = re.sub(r"[\u064B-\u065F\u0670\u06D6-\u06ED]", "", text)
    text = re.sub("[\u0625\u0623\u0622\u0671]", "\u0627", text)
    text = text.replace("\u0649", "\u064A")
    text = text.replace("\u0624", "\u0648").replace("\u0626", "\u064A")
    text = text.replace("\u0629", "\u0647")
    text = text.translate(str.maketrans("\u0660\u0661\u0662\u0663\u0664\u0665\u0666\u0667\u0668\u0669\u06F0\u06F1\u06F2\u06F3\u06F4\u06F5\u06F6\u06F7\u06F8\u06F9", "01234567890123456789"))
    return text
