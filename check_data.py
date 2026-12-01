"""Bước 1: kiểm tra dataset trước khi chạy.

Kiểm tra dataset/dataset.json và dataset/queries.json:
- ID ảnh / ID truy vấn không trùng, file ảnh tồn tại, caption không rỗng
- relevant_ids của mỗi truy vấn phải là ID ảnh có thật, source_img_id nằm trong relevant_ids
- Số ảnh (50) và số truy vấn (10) đúng yêu cầu đề

Chạy:  python check_data.py
"""
from __future__ import annotations

import sys
from collections import Counter

from retrieval import config as C
from retrieval.data import TextImageDataset


def main() -> None:
    ds = TextImageDataset.load()
    errors, warns = [], []

    ids = ds.image_ids
    dup = [i for i, c in Counter(ids).items() if c > 1]
    if dup:
        errors.append(f"ID ảnh bị trùng: {dup}")
    missing = [im.id for im in ds.images if not im.path.exists()]
    if missing:
        errors.append(f"Không thấy file ảnh của: {missing}")
    for lang, field in (("vi", "caption"), ("en", "caption_en")):
        empty = [im.id for im in ds.images if not im.caption_in(lang)]
        if empty:
            warns.append(f"Ảnh thiếu `{field}`: {empty}")

    qids = [q.id for q in ds.queries]
    dup_q = [i for i, c in Counter(qids).items() if c > 1]
    if dup_q:
        errors.append(f"ID truy vấn bị trùng: {dup_q}")
    id_set = set(ids)
    for q in ds.queries:
        if not q.relevant_ids:
            errors.append(f"{q.id}: relevant_ids rỗng")
        bad = sorted(q.relevant_ids - id_set)
        if bad:
            errors.append(f"{q.id}: relevant_ids có ID không tồn tại {bad}")
        if q.source_img_id and q.source_img_id not in q.relevant_ids:
            warns.append(f"{q.id}: source_img_id {q.source_img_id} không nằm trong relevant_ids")
        for lang, field in (("vi", "text"), ("en", "text_en")):
            if not q.text_in(lang):
                warns.append(f"{q.id}: thiếu `{field}`")

    if len(ids) != C.EXPECTED_IMAGES:
        warns.append(f"Có {len(ids)} ảnh (đề yêu cầu {C.EXPECTED_IMAGES})")
    if len(qids) != C.EXPECTED_QUERIES:
        warns.append(f"Có {len(qids)} truy vấn (đề yêu cầu {C.EXPECTED_QUERIES})")

    print(f"{len(ids)} ảnh, {len(qids)} truy vấn")
    print("Số ảnh phù hợp mỗi truy vấn: " + ", ".join(f"{q.id}={len(q.relevant_ids)}" for q in ds.queries))
    for w in warns:
        print(f"[cảnh báo] {w}")
    for e in errors:
        print(f"[lỗi] {e}")
    if errors:
        sys.exit(1)
    print("Dataset hợp lệ. Bước tiếp theo: python run_eval.py")


if __name__ == "__main__":
    main()
