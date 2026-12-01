"""Cấu hình chung."""
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT_DIR / "dataset"
IMAGES_DIR = DATASET_DIR / "images"
DATASET_JSON = DATASET_DIR / "dataset.json"   # [{id, file, caption_en, caption}]
QUERIES_JSON = DATASET_DIR / "queries.json"   # [{query_id, text, text_en, source_img_id, relevant_ids}]
RESULTS_DIR = ROOT_DIR / "results"

TOP_K = 5
EXPECTED_IMAGES = 50
EXPECTED_QUERIES = 10

# Ngôn ngữ mặc định khi chạy: "vi" (caption + text) hoặc "en" (caption_en + text_en)
DEFAULT_LANG = "vi"
LANGS = ("vi", "en")

# Phương pháp A: BM25
BM25_K1 = 1.5    # mức "bão hòa" khi một từ lặp lại nhiều lần trong caption
BM25_B = 0.75    # mức phạt caption dài

# Phương pháp B: CLIP (so câu mô tả trực tiếp với ảnh)
CLIP_IMAGE_MODEL = "sentence-transformers/clip-ViT-B-32"                    # mã hóa ảnh + chữ tiếng Anh
CLIP_TEXT_MODEL_VI = "sentence-transformers/clip-ViT-B-32-multilingual-v1"  # mã hóa chữ tiếng Việt
