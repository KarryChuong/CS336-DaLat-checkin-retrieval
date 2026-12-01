"""Bước 0a: chuyển thư mục ảnh thô (mỗi địa điểm một thư mục con) sang định dạng dataset của repo.

Đầu vào (mặc định dataset_raw/images/):
    dataset_raw/images/
    ├── ga_da_lat/       01.jpg … 04.jpg
    ├── ho_tuyen_lam/
    ├── …
    └── _nhieu/          ảnh gây nhiễu (thư mục bắt đầu bằng "_" được xếp cuối)

Đầu ra:
    dataset/images/img_01.jpg …   xoay đúng chiều, cạnh dài <= 1024px, đã xóa EXIF/GPS
    dataset/dataset.json          id, file, location, source_file, caption, caption_en
                                  (caption để trống -> chạy caption_images.py để điền)
    dataset/queries.json          tạo khung 10 truy vấn nếu chưa có

Chạy lại an toàn: caption đã có (kể cả đã sửa tay) được giữ nguyên theo `source_file`.

Chạy:  python build_dataset.py
       python build_dataset.py --raw D:/Da_Lat_raw/images
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

from PIL import Image, ImageOps

from retrieval import config as C

try:  # đọc được ảnh .HEIC của iPhone nếu đã cài pillow-heif
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:
    pass

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".heic", ".heif"}


def natural_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def collect(raw: Path) -> list[tuple[str, Path]]:
    """[(location, đường dẫn ảnh)], địa điểm theo thứ tự tên, thư mục '_...' (ảnh nhiễu) xếp cuối."""
    folders = sorted((d for d in raw.iterdir() if d.is_dir()), key=lambda d: (d.name.startswith("_"), natural_key(d.name)))
    items = []
    for d in folders:
        files = sorted((f for f in d.iterdir() if f.suffix.lower() in IMAGE_EXTS), key=lambda f: natural_key(f.name))
        if not files:
            print(f"[cảnh báo] Thư mục {d.name}/ không có ảnh")
        items += [(d.name, f) for f in files]
    loose = [f for f in raw.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTS]
    if loose:
        print(f"[cảnh báo] Bỏ qua {len(loose)} ảnh nằm ngoài thư mục địa điểm (vd {loose[0].name})")
    return items


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=C.ROOT_DIR / "dataset_raw" / "images")
    ap.add_argument("--max-side", type=int, default=1024)
    a = ap.parse_args()

    if not a.raw.is_dir():
        raise SystemExit(f"Không thấy thư mục ảnh thô: {a.raw}")
    items = collect(a.raw)
    if not items:
        raise SystemExit("Không tìm thấy ảnh nào.")

    # Giữ caption cũ (nếu đã chạy caption hoặc đã sửa tay) theo đường dẫn ảnh gốc
    old = {}
    if C.DATASET_JSON.exists():
        old = {d.get("source_file"): d for d in json.loads(C.DATASET_JSON.read_text(encoding="utf-8"))}

    width = max(2, len(str(len(items))))
    if C.IMAGES_DIR.exists():
        shutil.rmtree(C.IMAGES_DIR)  # tạo lại toàn bộ để ID luôn khớp thứ tự hiện tại
    C.IMAGES_DIR.mkdir(parents=True)

    records, kept = [], 0
    for n, (loc, src) in enumerate(items, start=1):
        iid = f"img_{n:0{width}d}"
        img = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
        img.thumbnail((a.max_side, a.max_side), Image.LANCZOS)
        img.save(C.IMAGES_DIR / f"{iid}.jpg", "JPEG", quality=90)  # không ghi EXIF => xóa GPS
        source_file = f"{loc}/{src.name}"
        prev = old.get(source_file, {})
        kept += bool(prev.get("caption") or prev.get("caption_en"))
        rec = {
            "id": iid,
            "file": f"images/{iid}.jpg",
            "location": loc,
            "source_file": source_file,
            "caption": prev.get("caption", ""),
            "caption_en": prev.get("caption_en", ""),
        }
        if prev.get("caption_model"):
            rec["caption_model"] = prev["caption_model"]
        records.append(rec)
        print(f"  {source_file:40s} -> {iid}.jpg  {img.size[0]}x{img.size[1]}")

    C.DATASET_JSON.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")

    # Nếu thêm/bớt ảnh làm ID bị dời, relevant_ids trong queries.json sẽ trỏ sai ảnh
    old_id_src = {d.get("id"): d.get("source_file") for d in old.values()}
    moved = [r["id"] for r in records if r["id"] in old_id_src and old_id_src[r["id"]] != r["source_file"]]
    if moved:
        print(f"[CẢNH BÁO] {len(moved)} ID giờ trỏ sang ảnh khác (vd {moved[0]}). "
              "Nếu đã viết queries.json thì phải kiểm tra lại relevant_ids!")

    by_loc: dict[str, int] = {}
    for r in records:
        by_loc[r["location"]] = by_loc.get(r["location"], 0) + 1
    print(f"\nĐã ghi {len(records)} ảnh vào dataset/ ({len(by_loc)} thư mục, giữ lại caption cũ của {kept} ảnh)")
    print("  " + ", ".join(f"{k}={v}" for k, v in by_loc.items()))
    if len(records) != C.EXPECTED_IMAGES:
        print(f"[cảnh báo] Đề yêu cầu {C.EXPECTED_IMAGES} ảnh, hiện có {len(records)}.")

    if not C.QUERIES_JSON.exists():
        template = [
            {"query_id": f"Q{i:02d}", "text": "", "text_en": "", "source_img_id": "", "relevant_ids": []}
            for i in range(1, C.EXPECTED_QUERIES + 1)
        ]
        C.QUERIES_JSON.write_text(json.dumps(template, ensure_ascii=False, indent=2), encoding="utf-8")
        print("Đã tạo khung dataset/queries.json (10 truy vấn trống).")
    print("Bước tiếp theo: python caption_images.py  (nên chạy trên Colab/Kaggle có GPU)")


if __name__ == "__main__":
    main()
