"""Đọc dataset/dataset.json và dataset/queries.json."""
from __future__ import annotations

import json
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from . import config as C


def _nfc(s: str) -> str:
    # Chuẩn hóa Unicode: tiếng Việt gõ từ nhiều nguồn có thể khác dạng (NFC/NFD)
    return unicodedata.normalize("NFC", (s or "").strip())


@dataclass
class ImageItem:
    id: str
    path: Path
    caption: str       # tiếng Việt
    caption_en: str
    location: str = ""  # tên thư mục địa điểm gốc (vd ho_xuan_huong), chỉ để hiển thị

    def caption_in(self, lang: str) -> str:
        return self.caption_en if lang == "en" else self.caption


@dataclass
class Query:
    id: str
    text: str          # tiếng Việt
    text_en: str
    source_img_id: str
    relevant_ids: set[str]

    def text_in(self, lang: str) -> str:
        return self.text_en if lang == "en" else self.text


def _load_json(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy {path}")
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"{path.name} phải là một danh sách JSON [ {{...}}, ... ]")
    return data


@dataclass
class TextImageDataset:
    images: list[ImageItem]
    queries: list[Query]

    @classmethod
    def load(cls) -> "TextImageDataset":
        images = [
            ImageItem(
                id=str(d["id"]).strip(),
                path=C.DATASET_DIR / d["file"],
                caption=_nfc(d.get("caption", "")),
                caption_en=_nfc(d.get("caption_en", "")),
                location=str(d.get("location", "")),
            )
            for d in _load_json(C.DATASET_JSON)
        ]
        queries = [
            Query(
                id=str(q["query_id"]).strip(),
                text=_nfc(q.get("text", "")),
                text_en=_nfc(q.get("text_en", "")),
                source_img_id=str(q.get("source_img_id", "")).strip(),
                relevant_ids={str(i).strip() for i in q.get("relevant_ids", [])},
            )
            for q in _load_json(C.QUERIES_JSON)
        ]
        return cls(images, queries)

    @property
    def image_ids(self) -> list[str]:
        return [im.id for im in self.images]

    def image(self, image_id: str) -> ImageItem:
        return self._by_id[image_id]

    def captions(self, lang: str) -> list[str]:
        return [im.caption_in(lang) for im in self.images]

    def ground_truth(self) -> dict[str, set[str]]:
        return {q.id: q.relevant_ids for q in self.queries}

    def __post_init__(self):
        self._by_id = {im.id: im for im in self.images}
