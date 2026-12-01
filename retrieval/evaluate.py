"""Xếp hạng top-k, tính Hit@k và xuất bảng kết quả.

Mỗi phương pháp chỉ cần cung cấp một hàm `score_fn(câu truy vấn) -> np.ndarray`
trả về điểm của TẤT CẢ ảnh trong tập (điểm càng cao càng phù hợp), theo đúng thứ tự
`image_ids`. Phần còn lại (sắp xếp, chấm đúng/sai, Hit@k) do module này làm,
nên hai phương pháp được chấm giống hệt nhau.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np


@dataclass
class QueryResult:
    query_id: str
    method: str
    ranked_ids: list[str]
    scores: list[float]
    relevant: set[str]

    @property
    def hits(self) -> list[bool]:
        return [rid in self.relevant for rid in self.ranked_ids]

    @property
    def num_correct(self) -> int:
        return sum(self.hits)

    @property
    def hit(self) -> bool:
        return self.num_correct > 0


def top_k(image_ids: Sequence[str], scores: np.ndarray, k: int = 5) -> tuple[list[str], list[float]]:
    """Lấy k ảnh điểm cao nhất (hòa điểm thì giữ thứ tự trong dataset.json)."""
    scores = np.asarray(scores, dtype=np.float64)
    if len(scores) != len(image_ids):
        raise ValueError("Số điểm không khớp số ảnh trong tập tìm kiếm")
    order = np.argsort(-scores, kind="stable")[:k]
    return [image_ids[i] for i in order], [float(scores[i]) for i in order]


def evaluate_method(
    method_name: str,
    score_fn: Callable[[str], np.ndarray],
    queries: Sequence[tuple[str, str]],
    image_ids: Sequence[str],
    ground_truth: dict[str, set[str]],
    k: int = 5,
    verbose: bool = True,
) -> list[QueryResult]:
    """Chạy một phương pháp trên toàn bộ truy vấn. queries: danh sách (query_id, câu truy vấn)."""
    results = []
    for qid, text in queries:
        if qid not in ground_truth:
            raise KeyError(f"Truy vấn {qid} chưa có trong ground truth")
        ids, vals = top_k(image_ids, score_fn(text), k=k)
        res = QueryResult(qid, method_name, ids, vals, set(ground_truth[qid]))
        results.append(res)
        if verbose:
            marks = " ".join(f"{i}{'✓' if h else '✗'}" for i, h in zip(ids, res.hits))
            print(f"  [{method_name}] {qid}: {marks}")
    return results


def hit_at_k(results: Sequence[QueryResult]) -> tuple[int, int]:
    """(số truy vấn có ít nhất 1 ảnh đúng trong top-k, tổng số truy vấn)."""
    return sum(r.hit for r in results), len(results)


def save_method_results(results: Sequence[QueryResult], path: str | Path, k: int = 5) -> None:
    """Lưu top-k của một phương pháp ra CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = ["query_id"]
    header += [f"rank_{i}" for i in range(1, k + 1)]
    header += [f"score_{i}" for i in range(1, k + 1)]
    header += ["num_correct", "hit"]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in results:
            ids = r.ranked_ids + [""] * (k - len(r.ranked_ids))
            sc = [f"{s:.4f}" for s in r.scores] + [""] * (k - len(r.scores))
            w.writerow([r.query_id, *ids, *sc, r.num_correct, int(r.hit)])


def write_summary(
    results_by_method: dict[str, Sequence[QueryResult]],
    path: str | Path,
    k: int = 5,
    query_info: dict[str, str] | None = None,
    title: str = "Kết quả",
) -> str:
    """Bảng Markdown: truy vấn, ảnh đúng, top-k + Hit của từng phương pháp."""
    query_info = query_info or {}
    methods = list(results_by_method)
    first = results_by_method[methods[0]]
    by_q = {m: {r.query_id: r for r in results_by_method[m]} for m in methods}

    head = ["Truy vấn", "Câu truy vấn", "ID ảnh phù hợp"]
    for m in methods:
        head += [f"{m} top-{k}", f"{m} đúng/{k}", f"{m} Hit"]
    lines = [f"# {title}", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]

    for r0 in first:
        qid = r0.query_id
        row = [qid, query_info.get(qid, ""), " ".join(sorted(r0.relevant))]
        for m in methods:
            r = by_q[m][qid]
            row.append(" ".join(f"{i}{'✓' if h else '✗'}" for i, h in zip(r.ranked_ids, r.hits)))
            row.append(str(r.num_correct))
            row.append("✓" if r.hit else "✗")
        lines.append("| " + " | ".join(row) + " |")

    lines.append("")
    for m in methods:
        n_hit, n = hit_at_k(results_by_method[m])
        lines.append(f"- **Hit@{k} {m}: {n_hit}/{n}** ({n_hit / max(n, 1):.0%})")
    lines.append("")
    lines.append("✓ = ảnh phù hợp (có trong relevant_ids), ✗ = ảnh không phù hợp.")
    text = "\n".join(lines) + "\n"

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return text
