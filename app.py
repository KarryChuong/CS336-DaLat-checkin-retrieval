"""Bước 3: giao diện demo (Gradio) — gõ câu mô tả, xem top-5 của BM25 và CLIP cạnh nhau.

Chạy:  python app.py            # mở http://127.0.0.1:7860
       python app.py --share    # trên Colab/Kaggle: tạo link public

Khi demo: chọn một truy vấn có sẵn (tự điền vào ô), bấm Tìm; sau đó sửa câu tại chỗ và
tìm lại. Bảng bên dưới mỗi phương pháp cho biết vì sao ảnh được xếp hạng như vậy
(BM25: từ nào khớp với caption, đóng góp bao nhiêu điểm; CLIP: cosine giữa câu và ảnh).
"""
from __future__ import annotations

import argparse

import gradio as gr

from retrieval import config as C
from retrieval.data import TextImageDataset
from retrieval.evaluate import top_k
from retrieval.methods.bm25 import BM25Search
from retrieval.methods.clip_search import CLIPSearch
from retrieval.text_utils import normalize

SEP = " — "


def build_demo(ds: TextImageDataset, fitted: dict[str, list]) -> gr.Blocks:
    """fitted = {lang: [phương pháp A đã fit, phương pháp B đã fit]}"""
    qmap = {q.id: q for q in ds.queries}
    choices = [f"{q.id}{SEP}{q.text}" for q in ds.queries]

    def fill(choice: str | None, lang: str) -> str:
        if not choice:
            return gr.update()
        return qmap[choice.split(SEP)[0]].text_in(lang)

    def search(text: str, lang: str):
        text = (text or "").strip()
        if not text:
            raise gr.Error("Nhập câu mô tả hoặc chọn một truy vấn có sẵn.")
        # Câu trùng truy vấn đã chuẩn bị -> có ground truth để đánh dấu đúng/sai
        match = next((q for q in ds.queries if normalize(q.text_in(lang)) == normalize(text)), None)
        relevant = match.relevant_ids if match else None

        outs, head = [], []
        if match:
            head.append(f"**Truy vấn {match.id}** — ảnh phù hợp: `{' '.join(sorted(relevant))}`")
        else:
            head.append("**Câu truy vấn mới / đã sửa** — không có ground truth, chỉ xem thứ hạng.")
        for m in fitted[lang]:
            scores = m.scores(text)
            ids, vals = top_k(ds.image_ids, scores, k=C.TOP_K)
            pos = {iid: i for i, iid in enumerate(ds.image_ids)}
            items, rows, n_ok = [], [], 0
            for rank, (iid, sc) in enumerate(zip(ids, vals), start=1):
                mark = ""
                if relevant is not None:
                    ok = iid in relevant
                    n_ok += ok
                    mark = " ✓" if ok else " ✗"
                loc = ds.image(iid).location
                items.append((str(ds.image(iid).path), f"{rank}. {iid} · {loc} · {m.format_score(sc)}{mark}"))
                cap = ds.image(iid).caption_in(lang).replace("|", "\\|")
                rows.append(f"| {rank} | `{iid}`{mark} {loc} | {m.format_score(sc)} | {cap} | {m.explain(text, pos[iid])} |")
            table = "| # | Ảnh | Điểm | Caption | Vì sao |\n|---|---|---|---|---|\n" + "\n".join(rows)
            if relevant is not None:
                head.append(f"- **{m.name}**: {n_ok}/{C.TOP_K} ảnh đúng → Hit@{C.TOP_K} = {'✓' if n_ok else '✗'}")
            outs += [items, table]
        return ("\n".join(head), *outs)

    with gr.Blocks(title="CS336 — Tìm ảnh bằng câu mô tả") as demo:
        gr.Markdown(
            "# Tìm ảnh bằng câu mô tả\n"
            "So sánh **BM25** (khớp từ khóa với caption của ảnh) và **CLIP** "
            "(so câu mô tả trực tiếp với nội dung ảnh, không dùng caption)."
        )
        with gr.Row():
            choice = gr.Dropdown(choices=choices, label="Truy vấn có sẵn", scale=3)
            lang = gr.Radio(choices=list(C.LANGS), value=C.DEFAULT_LANG, label="Ngôn ngữ", scale=1)
        text = gr.Textbox(label="Câu mô tả (có thể sửa tại chỗ)", lines=2)
        btn = gr.Button("Tìm ảnh", variant="primary")
        info = gr.Markdown()
        outputs = [info]
        for m in fitted[C.DEFAULT_LANG]:
            gr.Markdown(f"### {m.name} — top {C.TOP_K}")
            g = gr.Gallery(columns=C.TOP_K, height=240, object_fit="contain", show_label=False)
            t = gr.Markdown()
            outputs += [g, t]
        choice.change(fill, [choice, lang], text)
        lang.change(fill, [choice, lang], text)
        btn.click(search, [text, lang], outputs)
        text.submit(search, [text, lang], outputs)
    return demo


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true", help="Tạo link public (dùng trên Colab/Kaggle)")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()

    ds = TextImageDataset.load()
    print("Đang tải CLIP và mã hóa 50 ảnh...")
    base = CLIPSearch().fit_dataset(ds, C.DEFAULT_LANG)
    fitted = {
        lang: [BM25Search().fit_dataset(ds, lang), CLIPSearch(shared=base).fit_dataset(ds, lang)]
        for lang in C.LANGS
    }
    build_demo(ds, fitted).launch(share=a.share, server_port=a.port)


if __name__ == "__main__":
    main()
