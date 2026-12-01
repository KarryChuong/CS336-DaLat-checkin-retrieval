"""Bước 2: chạy hai phương pháp trên cùng 10 truy vấn, lưu top-5 và tính Hit@5.

Hai phương pháp: BM25 (so câu truy vấn với caption) và CLIP (so câu truy vấn trực tiếp với ảnh).

Chạy:  python run_eval.py                  # tiếng Việt (BM25 dùng caption, CLIP dùng text)
       python run_eval.py --lang en        # tiếng Anh (caption_en + text_en)
       python run_eval.py --lang vi en     # chạy cả hai để so sánh thêm

Kết quả trong results/<lang>/:
  bm25_top5.csv, clip_top5.csv       top-5 + điểm của từng truy vấn
  summary.md                         bảng tổng hợp dùng cho báo cáo + Hit@5
  figures/QXX.jpg                    câu truy vấn + top-5 ảnh của hai phương pháp (viền xanh = đúng)
"""
from __future__ import annotations

import argparse

from retrieval import config as C
from retrieval.data import TextImageDataset
from retrieval.evaluate import evaluate_method, hit_at_k, save_method_results, write_summary
from retrieval.methods import build_method
from retrieval.visualize import text_query_sheet


def run(langs: list[str], methods: list[str], no_figures: bool) -> None:
    ds = TextImageDataset.load()
    gt, k = ds.ground_truth(), C.TOP_K
    print(f"{len(ds.images)} ảnh | {len(ds.queries)} truy vấn")

    built = {name: build_method(name) for name in methods}  # tạo mô hình 1 lần, dùng cho mọi ngôn ngữ

    for lang in langs:
        out = C.RESULTS_DIR / lang
        queries = [(q.id, q.text_in(lang)) for q in ds.queries]
        print(f"\n######## Ngôn ngữ: {lang} ########")
        all_res = {}
        for name, method in built.items():
            method.fit_dataset(ds, lang)  # BM25: caption; CLIP: ảnh (chỉ mã hóa 1 lần)
            res = evaluate_method(method.name, method.scores, queries, ds.image_ids, gt, k=k)
            save_method_results(res, out / f"{name}_top{k}.csv", k=k)
            all_res[method.name] = (res, method)
            n_hit, n = hit_at_k(res)
            print(f"   Hit@{k} {method.name} = {n_hit}/{n}")

        info = {qid: text.replace("|", "\\|") for qid, text in queries}
        text = write_summary({m: r for m, (r, _) in all_res.items()}, out / "summary.md", k=k,
                             query_info=info, title=f"CS336 — Kết quả 10 truy vấn ({lang})")

        if not no_figures:
            for qid, qtext in queries:
                rows = []
                for mname, (res, method) in all_res.items():
                    r = next(x for x in res if x.query_id == qid)
                    rows.append((mname, [
                        (ds.image(i).path, f"{i} | {method.format_score(s)}", h)
                        for i, s, h in zip(r.ranked_ids, r.scores, r.hits)
                    ]))
                text_query_sheet(qid, qtext, rows, out / "figures" / f"{qid}.jpg")
        print("\n" + text)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lang", nargs="+", default=[C.DEFAULT_LANG], choices=C.LANGS)
    ap.add_argument("--methods", nargs="+", default=["bm25", "clip"], choices=["bm25", "clip"])
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args()
    run(a.lang, a.methods, a.no_figures)


if __name__ == "__main__":
    main()
