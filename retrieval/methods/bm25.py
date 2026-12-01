"""Phương pháp A — Tìm theo từ khóa: BM25 trên caption của ảnh.

Ý tưởng: ảnh được tìm thấy nếu caption của nó **chứa đúng các từ** trong câu truy vấn.
Điểm của một caption d với truy vấn q:

    score(q, d) = Σ_{t ∈ q}  IDF(t) · f(t,d)·(k1+1) / ( f(t,d) + k1·(1 − b + b·|d|/avgdl) )

- f(t,d): số lần từ t xuất hiện trong caption d
- IDF(t) = ln(1 + (N − n_t + 0.5)/(n_t + 0.5)): từ càng hiếm (ít caption chứa) càng có trọng số cao
- k1 = 1.5: từ lặp lại nhiều lần thì điểm tăng chậm dần (bão hòa)
- b = 0.75: caption dài bị giảm điểm (dài thì dễ chứa từ hơn một cách ngẫu nhiên)

Điểm yếu: không hiểu từ đồng nghĩa / cách diễn đạt khác ("xe đạp" ≠ "xe đạp địa hình" thì vẫn
khớp một phần, nhưng "điện thoại" ≠ "smartphone" thì không khớp gì cả).
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Sequence

import numpy as np

from .. import config as C
from ..text_utils import tokenize


class BM25Search:
    name = "BM25"

    def __init__(self, k1: float = C.BM25_K1, b: float = C.BM25_B):
        self.k1, self.b = k1, b
        self.lang = C.DEFAULT_LANG
        self.ids: list[str] = []
        self.doc_tf: list[Counter] = []
        self.doc_len = np.zeros(0)
        self.idf: dict[str, float] = {}
        self.avgdl = 0.0

    def fit(self, ids: Sequence[str], captions: Sequence[str], lang: str = C.DEFAULT_LANG) -> "BM25Search":
        self.lang = lang
        self.ids = list(ids)
        docs = [tokenize(c, lang) for c in captions]
        self.doc_tf = [Counter(d) for d in docs]
        self.doc_len = np.array([len(d) for d in docs], dtype=np.float64)
        self.avgdl = float(self.doc_len.mean()) if len(docs) else 0.0
        n = len(docs)
        df = Counter(t for d in docs for t in set(d))
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        return self

    def fit_dataset(self, ds, lang: str) -> "BM25Search":
        return self.fit(ds.image_ids, ds.captions(lang), lang)

    def term_contributions(self, query: str, i: int) -> dict[str, float]:
        """Điểm đóng góp của từng từ trong truy vấn vào caption thứ i (dùng để giải thích thứ hạng)."""
        tf, dl = self.doc_tf[i], self.doc_len[i]
        out = {}
        for t in dict.fromkeys(tokenize(query, self.lang)):  # bỏ trùng, giữ thứ tự
            f = tf.get(t, 0)
            if f == 0:
                continue
            denom = f + self.k1 * (1 - self.b + self.b * dl / max(self.avgdl, 1e-9))
            out[t] = self.idf.get(t, 0.0) * f * (self.k1 + 1) / denom
        return out

    def scores(self, query: str) -> np.ndarray:
        return np.array([sum(self.term_contributions(query, i).values()) for i in range(len(self.ids))])

    def explain(self, query: str, i: int) -> str:
        contrib = self.term_contributions(query, i)
        if not contrib:
            return "không khớp từ nào"
        return ", ".join(f"“{t}” {v:.2f}" for t, v in sorted(contrib.items(), key=lambda x: -x[1]))

    @staticmethod
    def format_score(score: float) -> str:
        return f"{score:.2f}"
