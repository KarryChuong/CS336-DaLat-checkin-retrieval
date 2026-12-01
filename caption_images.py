"""Bước 0b: tự viết caption tiếng Việt + tiếng Anh cho từng ảnh bằng mô hình thị giác–ngôn ngữ.

Mô hình mặc định: Qwen2.5-VL-3B-Instruct (đọc ảnh và viết được tiếng Việt, chạy vừa GPU T4 16GB
của Colab/Kaggle). Mỗi ảnh được hỏi 2 lần (1 lần tiếng Việt, 1 lần tiếng Anh). Mô hình chỉ được
mô tả những gì NHÌN THẤY, không đoán tên địa điểm.

- Lưu dataset.json sau MỖI ảnh -> bị ngắt giữa chừng thì chạy lại sẽ làm tiếp, không mất gì.
- Mặc định chỉ viết cho ảnh chưa có caption; caption đã sửa tay không bị ghi đè.

Chạy:  python caption_images.py                       # ảnh chưa có caption
       python caption_images.py --only img_03 img_17  # viết lại vài ảnh
       python caption_images.py --overwrite           # viết lại tất cả
Nếu trên GPU T4 ra caption rỗng hoặc toàn ký tự lạ ("!!!!"), chạy lại với:
       python caption_images.py --overwrite --model Qwen/Qwen2-VL-2B-Instruct --dtype float32

SAU KHI CHẠY: mở dataset/catalog.html (python make_catalog.py) đọc lại và sửa caption sai.
"""
from __future__ import annotations

import argparse
import json
import re
import time
import unicodedata

from PIL import Image, ImageOps

from retrieval import config as C

DEFAULT_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"

PROMPTS = {
    "vi": (
        "Hãy mô tả bức ảnh này cho hệ thống tìm kiếm địa điểm du lịch ở Đà Lạt. "
        "Viết 1–2 câu tiếng Việt (khoảng 25–45 từ), chỉ mô tả những gì nhìn thấy trong ảnh: "
        "loại cảnh (hồ, đồi thông, vườn hoa, nhà ga, nhà thờ, quán cà phê, chợ, thác nước...), "
        "các vật nổi bật, màu sắc, thời tiết và ánh sáng, có người hay không, góc nhìn. "
        "Không đoán tên địa điểm. Chỉ trả về câu mô tả, không thêm gì khác."
    ),
    "en": (
        "Describe this photo for a search engine of tourist spots in Da Lat, Vietnam. "
        "Write 1-2 sentences in English (about 25-45 words) describing only what is visible: "
        "type of scene (lake, pine hill, flower garden, railway station, church, cafe, market, waterfall...), "
        "notable objects, colors, weather and lighting, whether people are present, and the viewpoint. "
        "Do not guess the name of the place. Output only the description."
    ),
}
FIELD = {"vi": "caption", "en": "caption_en"}


def clean(text: str) -> str:
    text = unicodedata.normalize("NFC", text).strip().strip('"“”').strip()
    return re.sub(r"\s+", " ", text)


def looks_broken(text: str) -> bool:
    """Caption rỗng hoặc gần như không có chữ cái (vd "!!!!") -> nghi lỗi số học fp16."""
    chars = [ch for ch in text if not ch.isspace()]
    letters = sum(ch.isalpha() for ch in chars)
    return len(chars) < 15 or letters < 0.6 * len(chars)


class QwenCaptioner:
    def __init__(self, model_name: str, dtype: str = "auto", max_new_tokens: int = 120):
        import torch
        from transformers import AutoProcessor

        try:
            from transformers import AutoModelForImageTextToText as AutoVLM
        except ImportError:  # transformers cũ
            from transformers import AutoModelForVision2Seq as AutoVLM

        if dtype == "auto":
            if torch.cuda.is_available():
                torch_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            else:
                torch_dtype = torch.float32
        else:
            torch_dtype = getattr(torch, dtype)
        print(f"Đang tải {model_name} ({torch_dtype}, {'GPU' if torch.cuda.is_available() else 'CPU — sẽ rất chậm'})...")
        self.model = AutoVLM.from_pretrained(model_name, torch_dtype=torch_dtype, device_map="auto").eval()
        # Giới hạn số pixel đưa vào mô hình để vừa bộ nhớ T4 (~1 triệu pixel)
        self.processor = AutoProcessor.from_pretrained(model_name, min_pixels=256 * 28 * 28, max_pixels=1280 * 28 * 28)
        self.max_new_tokens = max_new_tokens
        self.name = model_name

    def describe(self, image: Image.Image, lang: str) -> str:
        import torch

        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPTS[lang]}]}]
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[prompt], images=[image], return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        new_tokens = out[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(new_tokens, skip_special_tokens=True)[0]


def caption_dataset(captioner, overwrite: bool = False, only: list[str] | None = None) -> None:
    records = json.loads(C.DATASET_JSON.read_text(encoding="utf-8"))
    todo = [
        r for r in records
        if (only and r["id"] in only) or (not only and (overwrite or not (r.get("caption") and r.get("caption_en"))))
    ]
    print(f"Cần viết caption cho {len(todo)}/{len(records)} ảnh.")
    broken = []
    for n, r in enumerate(todo, start=1):
        t0 = time.time()
        image = ImageOps.exif_transpose(Image.open(C.DATASET_DIR / r["file"])).convert("RGB")
        for lang in ("vi", "en"):
            text = clean(captioner.describe(image, lang))
            r[FIELD[lang]] = text
            if looks_broken(text):
                broken.append(f"{r['id']}/{lang}")
        r["caption_model"] = captioner.name
        C.DATASET_JSON.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[{n}/{len(todo)}] {r['id']} ({r.get('location', '')}) {time.time() - t0:.1f}s")
        print(f"    vi: {r['caption']}")
        print(f"    en: {r['caption_en']}")
    if broken:
        print(f"\n[cảnh báo] Caption nghi bị lỗi: {broken}. Xem hướng dẫn --dtype float32 ở đầu file.")
    print("\nXong. Bước tiếp theo: python make_catalog.py rồi mở dataset/catalog.html để đọc và sửa caption.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    ap.add_argument("--max-new-tokens", type=int, default=120)
    ap.add_argument("--overwrite", action="store_true", help="Viết lại cả ảnh đã có caption")
    ap.add_argument("--only", nargs="+", help="Chỉ viết lại các ID này")
    a = ap.parse_args()
    caption_dataset(QwenCaptioner(a.model, a.dtype, a.max_new_tokens), a.overwrite, a.only)


if __name__ == "__main__":
    main()
