"""Hai cách tìm kiếm được so sánh: BM25 trên caption và CLIP trực tiếp trên ảnh."""
from .bm25 import BM25Search


def build_method(name: str, **kwargs):
    name = name.lower()
    if name == "bm25":
        return BM25Search(**kwargs)
    if name == "clip":
        from .clip_search import CLIPSearch  # import muộn: torch nặng

        return CLIPSearch(**kwargs)
    raise ValueError(f"Phương pháp không hỗ trợ: {name}")


__all__ = ["BM25Search", "build_method"]
