"""Ghép câu truy vấn + top-k ảnh của từng phương pháp thành một hình (dùng cho báo cáo/slide)."""
from __future__ import annotations

import textwrap
from pathlib import Path
from typing import Sequence

from PIL import Image, ImageDraw, ImageFont, ImageOps

GREEN = (46, 160, 67)
RED = (215, 58, 73)
GRAY = (150, 150, 150)


def _font_candidates() -> list[str]:
    paths = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ]
    try:  # matplotlib luôn kèm DejaVuSans (có đủ dấu tiếng Việt), Colab có sẵn
        import matplotlib

        paths.append(str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf"))
    except ImportError:
        pass
    return paths


def _font(size: int) -> ImageFont.ImageFont:
    for p in _font_candidates():
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _load(path: str | Path) -> Image.Image:
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


def _fit(img: Image.Image, w: int, h: int) -> Image.Image:
    img = img.copy()
    img.thumbnail((w, h), Image.LANCZOS)
    canvas = Image.new("RGB", (w, h), "white")
    canvas.paste(img, ((w - img.width) // 2, (h - img.height) // 2))
    return canvas


def text_query_sheet(
    query_label: str,
    query_text: str,
    rows: Sequence[tuple[str, Sequence[tuple[str | Path, str, bool | None]]]],
    out_path: str | Path,
    thumb_w: int = 240,
    thumb_h: int = 180,
) -> Path:
    """rows = [(tên phương pháp, [(đường dẫn ảnh, chú thích, đúng/sai), ...]), ...]"""
    pad, label_w, cap_h, border = 10, 120, 26, 5
    k = max((len(items) for _, items in rows), default=1)
    cell_w, cell_h = thumb_w + pad, thumb_h + cap_h + pad
    width = label_w + k * cell_w + pad
    f_big, f_small, f_text = _font(18), _font(15), _font(20)
    wrapped = textwrap.wrap(query_text, width=max(30, (width - label_w) // 11)) or [""]
    head_h = pad * 2 + 26 * len(wrapped)
    height = head_h + len(rows) * cell_h + pad
    sheet = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(sheet)

    draw.text((pad, pad), query_label, fill="black", font=f_big)
    for j, line in enumerate(wrapped):
        draw.text((label_w, pad + 26 * j), line, fill="black", font=f_text)

    for r, (name, items) in enumerate(rows):
        y = head_h + r * cell_h
        draw.text((pad, y + thumb_h // 2 - 10), name, fill="black", font=f_big)
        for c, (path, caption, ok) in enumerate(items):
            x = label_w + c * cell_w
            color = GRAY if ok is None else (GREEN if ok else RED)
            draw.rectangle([x - 1, y - 1, x + thumb_w, y + thumb_h], outline=color, width=border)
            sheet.paste(_fit(_load(path), thumb_w - 2 * border, thumb_h - 2 * border), (x + border - 1, y + border - 1))
            draw.text((x, y + thumb_h + 4), caption, fill=color, font=f_small)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=90)
    return out_path
