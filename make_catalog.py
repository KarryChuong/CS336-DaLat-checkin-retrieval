"""Bước 0c: tạo dataset/catalog.html — xem 50 ảnh + caption, và soạn queries.json bằng cách bấm chọn ảnh.

Mở dataset/catalog.html bằng trình duyệt (bấm đúp file):
  1. Đọc lại caption của từng ảnh; caption sai thì sửa trực tiếp trong dataset/dataset.json.
  2. Chọn truy vấn (Q01…Q10), gõ câu tiếng Việt + tiếng Anh, bấm vào các ảnh PHÙ HỢP với câu đó
     (viền xanh = đã chọn). Ô "ảnh nguồn" là ảnh đã gợi ý ra câu truy vấn (không bắt buộc).
  3. Bấm "Tải queries.json" rồi chép file tải về đè lên dataset/queries.json.

Chạy:  python make_catalog.py
"""
from __future__ import annotations

import html
import json

from retrieval import config as C

PAGE = """<!DOCTYPE html>
<html lang="vi"><head><meta charset="utf-8"><title>Catalog dataset</title>
<style>
 body{font-family:system-ui,Segoe UI,Arial,sans-serif;margin:0;background:#f6f6f4;color:#222}
 header{position:sticky;top:0;z-index:5;background:#fff;border-bottom:1px solid #ddd;padding:10px 16px}
 header .row{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:4px 0}
 header input[type=text]{flex:1;min-width:260px;padding:6px 8px;font-size:14px}
 select,button{padding:6px 10px;font-size:14px}
 button.primary{background:#2e7d32;color:#fff;border:0;border-radius:4px;cursor:pointer}
 .hint{font-size:12px;color:#666}
 h2{margin:22px 16px 8px;font-size:18px}
 .grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:12px;padding:0 16px}
 .card{background:#fff;border:4px solid transparent;border-radius:6px;padding:6px;cursor:pointer}
 .card.sel{border-color:#2e9e43}
 .card img{width:100%;height:180px;object-fit:cover;border-radius:3px;display:block}
 .id{font-weight:600;margin:6px 0 2px}.id small{font-weight:400;color:#777}
 .cap{font-size:13px;margin:3px 0}.cap.en{color:#555}.empty{color:#c62828}
 #summary{font-size:13px;color:#333}
</style></head><body>
<header>
 <div class="row"><b>Truy vấn</b><select id="q"></select>
  <span id="summary"></span>
  <button class="primary" onclick="download()">Tải queries.json</button></div>
 <div class="row"><input id="text" type="text" placeholder="Câu truy vấn tiếng Việt"></div>
 <div class="row"><input id="text_en" type="text" placeholder="Câu truy vấn tiếng Anh">
  <input id="src" type="text" placeholder="ảnh nguồn (vd img_05)" style="flex:0 0 190px;min-width:0"></div>
 <div class="hint">Bấm vào ảnh để chọn / bỏ chọn ảnh phù hợp với truy vấn đang chọn. Dữ liệu chỉ nằm trong trang này —
 nhớ bấm "Tải queries.json" trước khi đóng.</div>
</header>
__BODY__
<script>
const Q = __QUERIES__;
let cur = 0;
const $ = id => document.getElementById(id);
// Đổ dữ liệu của truy vấn đang chọn vào các ô nhập (chỉ khi đổi truy vấn, KHÔNG gọi lúc đang gõ)
function fillInputs(){
  const q = Q[cur];
  $("text").value = q.text || ""; $("text_en").value = q.text_en || ""; $("src").value = q.source_img_id || "";
}
// Cập nhật viền ảnh đã chọn, dòng tóm tắt và nhãn trong danh sách truy vấn
function refresh(){
  const q = Q[cur];
  document.querySelectorAll(".card").forEach(c => c.classList.toggle("sel", q.relevant_ids.includes(c.dataset.id)));
  $("summary").textContent = q.relevant_ids.length + " ảnh phù hợp: " + q.relevant_ids.join(" ");
  [...$("q").options].forEach((o,i) => o.textContent = Q[i].query_id + (Q[i].text.trim() ? " — " + Q[i].text.trim().slice(0,50) : " (trống)"));
}
// Lưu nguyên văn những gì đang gõ (không cắt khoảng trắng ở đây, nếu không sẽ không gõ được dấu cách)
function save(){ const q = Q[cur]; q.text = $("text").value; q.text_en = $("text_en").value; q.source_img_id = $("src").value; }
Q.forEach((q,i) => { q.text = q.text || ""; q.text_en = q.text_en || ""; q.source_img_id = q.source_img_id || "";
  const o = document.createElement("option"); o.value = i; $("q").appendChild(o); });
$("q").onchange = e => { save(); cur = +e.target.value; fillInputs(); refresh(); };
["text","text_en","src"].forEach(id => $(id).addEventListener("input", () => { save(); refresh(); }));
document.querySelectorAll(".card").forEach(c => c.onclick = () => {
  const r = Q[cur].relevant_ids, id = c.dataset.id, k = r.indexOf(id);
  k >= 0 ? r.splice(k,1) : r.push(id); r.sort(); refresh();
});
function download(){
  save();
  // Chỉ chuẩn hóa lúc xuất file: bỏ khoảng trắng thừa, chuẩn Unicode NFC cho tiếng Việt
  const clean = s => (s || "").replace(/\\s+/g, " ").trim().normalize("NFC");
  const out = Q.map(q => ({...q, text: clean(q.text), text_en: clean(q.text_en), source_img_id: clean(q.source_img_id)}));
  const blob = new Blob([JSON.stringify(out, null, 2)], {type: "application/json"});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "queries.json"; a.click();
}
fillInputs(); refresh();
</script></body></html>"""


def main() -> None:
    records = json.loads(C.DATASET_JSON.read_text(encoding="utf-8"))
    queries = json.loads(C.QUERIES_JSON.read_text(encoding="utf-8")) if C.QUERIES_JSON.exists() else []
    if not queries:
        queries = [{"query_id": f"Q{i:02d}", "text": "", "text_en": "", "source_img_id": "", "relevant_ids": []}
                   for i in range(1, C.EXPECTED_QUERIES + 1)]
    for q in queries:
        q["relevant_ids"] = sorted(q.get("relevant_ids", []))

    groups: dict[str, list[dict]] = {}
    for r in records:
        groups.setdefault(r.get("location", ""), []).append(r)

    def cap(text: str, cls: str) -> str:
        if not text:
            return f'<p class="cap {cls} empty">(chưa có caption)</p>'
        return f'<p class="cap {cls}">{html.escape(text)}</p>'

    parts = []
    for loc, items in groups.items():
        parts.append(f"<h2>{html.escape(loc or '(không rõ)')} <small>({len(items)} ảnh)</small></h2><div class='grid'>")
        for r in items:
            parts.append(
                f'<div class="card" data-id="{r["id"]}"><img loading="lazy" src="{html.escape(r["file"])}">'
                f'<div class="id">{r["id"]} <small>{html.escape(r.get("source_file", ""))}</small></div>'
                f'{cap(r.get("caption", ""), "vi")}{cap(r.get("caption_en", ""), "en")}</div>'
            )
        parts.append("</div>")

    page = PAGE.replace("__BODY__", "\n".join(parts)).replace(
        "__QUERIES__", json.dumps(queries, ensure_ascii=False).replace("</", "<\\/")
    )
    out = C.DATASET_DIR / "catalog.html"
    out.write_text(page, encoding="utf-8")
    n_empty = sum(not (r.get("caption") and r.get("caption_en")) for r in records)
    print(f"Đã tạo {out.relative_to(C.ROOT_DIR)} ({len(records)} ảnh, {n_empty} ảnh còn thiếu caption). Mở bằng trình duyệt.")


if __name__ == "__main__":
    main()
