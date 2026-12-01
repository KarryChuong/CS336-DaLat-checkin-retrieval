"""Phương pháp B — CLIP: so khớp câu mô tả **trực tiếp với ảnh**, không dùng caption.

Ý tưởng:
1. CLIP gồm 2 bộ mã hóa: một cho ảnh, một cho chữ. Mô hình được huấn luyện trên khoảng
   400 triệu cặp (ảnh, chú thích) từ internet sao cho ảnh và câu mô tả đúng của nó có
   vector gần nhau -> ảnh và chữ nằm chung một không gian 512 chiều.
2. Chuẩn bị: đưa 50 ảnh qua bộ mã hóa ảnh (ViT-B/32) -> 50 vector, chuẩn hóa độ dài 1.
3. Khi tìm: đưa câu truy vấn qua bộ mã hóa chữ -> 1 vector, so cosine với 50 vector ảnh.

Bộ mã hóa chữ:
- Tiếng Anh: bộ mã hóa chữ gốc của CLIP (`clip-ViT-B-32`).
- Tiếng Việt: `clip-ViT-B-32-multilingual-v1` — mô hình đa ngôn ngữ (có tiếng Việt) được
  huấn luyện để bắt chước bộ mã hóa chữ tiếng Anh của CLIP, nên dùng chung được vector ảnh.

Khác BM25: không cần caption, nhìn được cả chi tiết caption bỏ sót (màu sắc, bố cục).
Nhưng không biết thông tin không nhìn thấy được (tên địa danh, "có ổ điện dưới bàn"),
và với tiếng Việt thường kém hơn tiếng Anh. Cosine giữa ảnh và chữ của CLIP thường chỉ
khoảng 0.2–0.35, nên nhìn khoảng cách giữa các ảnh hơn là giá trị tuyệt đối.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image, ImageOps

from .. import config as C


def _load_image(path: str | Path) -> Image.Image:
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


class CLIPSearch:
    name = "CLIP"

    def __init__(
        self,
        image_model: str = C.CLIP_IMAGE_MODEL,
        text_model_vi: str = C.CLIP_TEXT_MODEL_VI,
        shared: "CLIPSearch | None" = None,
    ):
        """shared: dùng lại mô hình và vector ảnh của một đối tượng đã fit (tránh tải lại)."""
        if shared is not None:
            self._models = shared._models
            self.ids, self.image_emb = shared.ids, shared.image_emb
        else:
            from sentence_transformers import SentenceTransformer

            self._models = {"image": SentenceTransformer(image_model), "vi": None, "vi_name": text_model_vi}
            self.ids, self.image_emb = [], None
        self.lang = C.DEFAULT_LANG

    def _text_model(self):
        if self.lang == "en":
            return self._models["image"]  # mô hình CLIP gốc mã hóa được cả chữ tiếng Anh
        if self._models["vi"] is None:
            from sentence_transformers import SentenceTransformer

            self._models["vi"] = SentenceTransformer(self._models["vi_name"])
        return self._models["vi"]

    def fit(self, ids: Sequence[str], image_paths: Sequence[str | Path], lang: str = C.DEFAULT_LANG) -> "CLIPSearch":
        self.lang = lang
        if self.image_emb is None or list(ids) != self.ids:  # vector ảnh không phụ thuộc ngôn ngữ
            self.ids = list(ids)
            images = [_load_image(p) for p in image_paths]
            self.image_emb = np.asarray(
                self._models["image"].encode(images, batch_size=16, normalize_embeddings=True, show_progress_bar=False)
            )
        self._text_model()  # tải sẵn mô hình chữ tiếng Việt nếu cần
        return self

    def fit_dataset(self, ds, lang: str) -> "CLIPSearch":
        return self.fit(ds.image_ids, [im.path for im in ds.images], lang)

    def encode_text(self, query: str) -> np.ndarray:
        return np.asarray(self._text_model().encode([query], normalize_embeddings=True, show_progress_bar=False))[0]

    def scores(self, query: str) -> np.ndarray:
        if self.image_emb is None:
            raise RuntimeError("Chưa gọi fit()")
        return self.image_emb @ self.encode_text(query)

    def explain(self, query: str, i: int) -> str:
        s = self.scores(query)
        return f"cosine ảnh–câu = {s[i]:.3f} (trung bình cả tập {s.mean():.3f})"

    @staticmethod
    def format_score(score: float) -> str:
        return f"cos {score:.3f}"
