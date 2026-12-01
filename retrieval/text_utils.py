"""Chuẩn hóa và tách từ cho BM25.

Tiếng Việt được tách theo **âm tiết** (khoảng trắng): "điện thoại" -> ["điện", "thoại"].
Cách này đơn giản và đủ dùng cho BM25; nhược điểm là từ ghép bị tách rời
(vd "thoại" khớp cả "điện thoại" lẫn "hội thoại") — một điểm có thể nêu khi phân tích lỗi.
"""
from __future__ import annotations

import re
import unicodedata

STOPWORDS = {
    "vi": {
        "và", "của", "là", "có", "một", "các", "những", "đang", "trong", "với", "cho",
        "này", "đó", "được", "thì", "mà", "ở", "tại", "bị", "lên", "xuống", "ra", "vào",
        "rất", "cũng", "nhau", "khi", "đã", "sẽ", "nhiều", "ít",
    },
    "en": {
        "a", "an", "the", "and", "or", "of", "in", "on", "at", "to", "with", "is", "are",
        "was", "were", "be", "being", "his", "her", "their", "its", "this", "that", "for",
        "by", "from", "as", "into", "while", "there", "some", "two", "one",
    },
}

_TOKEN = re.compile(r"\w+", re.UNICODE)


def normalize(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").lower()


def tokenize(text: str, lang: str = "vi", remove_stopwords: bool = True) -> list[str]:
    tokens = _TOKEN.findall(normalize(text))
    tokens = [t for t in tokens if not t.isdigit()]
    if remove_stopwords:
        stop = STOPWORDS.get(lang, set())
        tokens = [t for t in tokens if t not in stop]
    return tokens
