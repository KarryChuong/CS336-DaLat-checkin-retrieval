# Tìm kiếm địa điểm check-in ở Đà Lạt bằng câu mô tả: So sánh khớp từ khóa trên caption (BM25) và so khớp trực tiếp với ảnh (CLIP)

**Môn:** CS336 — Truy vấn thông tin đa phương tiện
<br>**Lớp:** CS336.R12
<br>**Thành viên:** Bùi Huy Chương — MSSV: 24520230 · Phạm Quang Hữu Phước — MSSV: 24521411

## Bài toán

**Nhu cầu:** du khách lên kế hoạch đi Đà Lạt, chưa biết tên địa điểm, chỉ biết mình muốn kiểu khung cảnh nào
(vd "hồ nước có sương mù buổi sáng", "nhà ga cổ kiến trúc Pháp"). Người dùng gõ **một câu mô tả** và hệ thống
trả về 5 ảnh phù hợp nhất trong tập 55 ảnh các điểm check-in ở Đà Lạt (kèm một số ảnh gây nhiễu).
Mỗi ảnh có một caption (tiếng Việt và tiếng Anh). Hai phương pháp khác nhau ở chỗ **so câu truy vấn với cái gì**:
BM25 so với caption (chữ ↔ chữ), CLIP so thẳng với ảnh (chữ ↔ ảnh, không dùng caption).
Câu hỏi so sánh: có đáng bỏ công viết caption không, hay để mô hình nhìn thẳng vào ảnh là đủ?

- **Tập tìm kiếm:** 55 ảnh (`dataset/images/`), caption trong `dataset/dataset.json`.
- **Truy vấn:** 10 câu trong `dataset/queries.json`. ID ảnh phù hợp (`relevant_ids`) được ghi trước khi chạy so sánh.
- **Đánh giá:** Hit@5 = số truy vấn có ít nhất 1 ảnh đúng trong top-5 / 10.

## Hai phương pháp

| | A. BM25 trên caption | B. CLIP trực tiếp trên ảnh |
|---|---|---|
| So câu truy vấn với | Caption của ảnh | Nội dung ảnh |
| Biểu diễn | Túi từ (tách theo âm tiết, bỏ stopword) | Vector 512 chiều chung cho ảnh và chữ (`clip-ViT-B-32`; chữ tiếng Việt dùng `clip-ViT-B-32-multilingual-v1`) |
| Điểm | Tổng điểm BM25 của các từ trùng giữa câu truy vấn và caption | Cosine giữa vector câu và vector ảnh |
| Mạnh | Từ khóa hiếm, cụ thể; thông tin không nhìn thấy được nhưng có trong caption (tên địa danh); giải thích được từng điểm số | Không cần caption; thấy cả chi tiết caption bỏ sót; hiểu đồng nghĩa |
| Yếu | Không hiểu đồng nghĩa; từ ghép tiếng Việt bị tách rời; phụ thuộc chất lượng caption | Không biết thông tin không nhìn thấy; tiếng Việt kém hơn tiếng Anh; khó giải thích vì sao điểm cao |

Công thức và giải thích chi tiết nằm trong docstring của `retrieval/methods/bm25.py` và
`retrieval/methods/clip_search.py`.

## Định dạng dữ liệu

```
dataset/
├── images/            # ảnh
├── dataset.json       # thông tin ảnh
├── queries.json       # truy vấn + ảnh phù hợp
└── SOURCES.md         # nguồn ảnh
```

`dataset.json` (tạo bởi `build_dataset.py`, caption điền bởi `caption_images.py` rồi người kiểm tra lại)
```json
[
  {"id": "img_01", 
  "file": "images/img_01.jpg",
  "location": "caffee_hoang_hon_chieu",
  "source_file": "caffee_hoang_hon_chieu/cong-vao-tiem-ca-phe-hoang-hon-chieu-1695081640.jpg",
  "caption": "Bức ảnh cho thấy một cảnh quan đẹp với một cấu trúc bằng gỗ hình tam giác, có bảng chữ ...",
  "caption_en": "The photo shows a beautiful landscape with a triangular wooden structure and a sign reading ...",
  "caption_model": "Qwen/Qwen2.5-VL-7B-Instruct"}
]
```
`location` và `source_file` chỉ để hiển thị / truy nguồn — **không** phương pháp nào dùng để tìm kiếm.

`queries.json` (soạn bằng `dataset/catalog.html`)
```json
[
  {"query_id": "Q01",
   "text": "hồ nước có rừng thông bao quanh",
   "text_en": "a lake surrounded by pine forest",
   "source_img_id": "",
   "relevant_ids": ["img_23", "img_24", "img_29", "img_30", "img_31", "img_32", "img_33", "img_36"]}
]
```
`relevant_ids` = **mọi** ảnh khớp với câu mô tả (có thể thuộc nhiều địa điểm), chọn bằng mắt trước khi chạy so sánh.

## Cách chạy

> Repo đã có sẵn `dataset/` (ảnh, caption đã sửa tay, truy vấn) và kết quả — có thể bỏ qua Bước 0 và chạy thẳng từ Bước 1.

### Bước 0 — Chuẩn bị dataset (làm 1 lần)

```bash
pip install -r requirements.txt

# 0a. Chép thư mục ảnh thô vào repo: dataset_raw/images/<tên_địa_điểm>/*.jpg
#     (thư mục bắt đầu bằng "_" như _nhieu/ là ảnh gây nhiễu, được xếp cuối)
python build_dataset.py            # -> dataset/images/img_XX.jpg + dataset.json + khung queries.json

# 0b. Viết caption tự động (cần GPU -> chạy trên Colab/Kaggle, xem bên dưới)
python caption_images.py

# 0c. Xem ảnh + caption, sửa caption sai trong dataset.json, soạn 10 truy vấn
python make_catalog.py             # -> mở dataset/catalog.html bằng trình duyệt
```

> Đã viết `queries.json` thì **không** thêm/bớt ảnh rồi chạy lại `build_dataset.py`: ID ảnh sẽ bị dời.

### Bước 1–4 — Chạy so sánh và demo

```bash
python check_data.py              # 1. kiểm tra dataset
python run_eval.py --lang vi en   # 2. chạy so sánh, lưu top-5 + Hit@5 (tiếng Việt và tiếng Anh)
python app.py                     # 3. demo: http://127.0.0.1:7860
python app.py --share             #    trên Colab/Kaggle: in ra link public
python make_submission.py         # 4. đóng gói ZIP nộp bài
```

### Viết caption trên Google Colab (GPU A100/L4)

Chạy `build_dataset.py` trên máy, commit + push `dataset/` lên GitHub, rồi trên Colab:

```python
!git clone https://github.com/KarryChuong/CS336-DaLat-checkin-retrieval.git
%cd CS336-DaLat-checkin-retrieval
!pip install -q -r requirements.txt
!python caption_images.py --model Qwen/Qwen2.5-VL-7B-Instruct
from google.colab import files; files.download("dataset/dataset.json")
```
Chép `dataset.json` tải về đè lên `dataset/dataset.json` trên máy. Mất khoảng 5–10 phút cho 55 ảnh.

### Chạy so sánh trên Google Colab

```python
!git clone https://github.com/KarryChuong/CS336-DaLat-checkin-retrieval.git
%cd CS336-DaLat-checkin-retrieval
!pip install -q -r requirements.txt
!python run_eval.py --lang vi en
!python app.py --share
```

## Kết quả

Sau khi chạy `run_eval.py`, thư mục `results/<lang>/` có:

- `summary.md`: bảng 10 truy vấn, gồm ID ảnh phù hợp, top-5 của từng phương pháp (✓/✗) và Hit@5
- `bm25_top5.csv`, `clip_top5.csv`: top-5 kèm điểm số
- `figures/QXX.jpg`: câu truy vấn kèm top-5 ảnh của hai phương pháp (viền xanh = đúng, đỏ = sai)

Chi tiết từng truy vấn: `results/vi/summary.md`, `results/en/summary.md`; hình top-5 của hai phương
pháp: `results/<lang>/figures/QXX.jpg`.

| Phương pháp | Hit@5 (vi) | Ảnh đúng trong top-5 (vi) | Hit@5 (en) | Ảnh đúng trong top-5 (en) |
|---|---|---|---|---|
| BM25 trên caption | 10/10 | 33/43 (77%) | 10/10 | 35/43 (81%) |
| CLIP trên ảnh | 9/10 | 32/43 (74%) | 9/10 | 34/43 (79%) |

*Tối đa 43 chứ không phải 50: Q09 có 3 ảnh phù hợp, Q04–Q08 mỗi câu 4 ảnh nên top-5 không thể đúng cả 5.*

**Kết quả:** hai phương pháp gần như ngang nhau — Hit@5 chỉ chênh 1 truy vấn (Q08), số ảnh đúng
chỉ chênh 1 ảnh ở mỗi ngôn ngữ; với 10 truy vấn, mức chênh này không đủ để nói phương pháp nào tốt hơn.
Điểm đáng chú ý là **CLIP không dùng caption mà vẫn ngang BM25**, trong khi BM25 dựa vào caption đã được
nhóm sửa tay kỹ. Caption chỉ tạo khác biệt rõ khi nó chứa thông tin mà ảnh không tự nói ra (Q08).

| Truy vấn | BM25 (vi / en) | CLIP (vi / en) | Nhận xét |
|---|---|---|---|
| Q01 hồ có rừng thông | 5 / 4 | 5 / 5 | Dễ cho cả hai (8 ảnh phù hợp) |
| Q02 thác nước giữa rừng | 5 / 5 | 5 / 5 | Cả hai tìm ra cả thác Pongour (ảnh nhiễu img_54) |
| Q03 nhà thờ tông đỏ hồng | 5 / 5 | 4 / 5 | Cả hai tìm ra nhà thờ Con Gà (ảnh nhiễu img_53) |
| Q04 cánh đồng hoa vàng | 4 / 4 | 4 / 4 | Đúng hết 4 ảnh phù hợp |
| Q05 đỉnh đồi cỏ có dòng chữ lớn | 2 / 2 | 3 / 3 | BM25 nhầm thác nước do âm tiết "dòng", "lớn"; CLIP thấy được chữ trong ảnh |
| Q06 nhà ga kiến trúc thời Pháp | 1 / 3 | 3 / 3 | BM25 tiếng Việt nhầm nhà thờ do âm tiết "kiến", "trúc" |
| Q07 chợ đêm đông người | 4 / 4 | 4 / 4 | Đúng hết 4 ảnh phù hợp |
| Q08 nụ hoa atiso | 2 / 3 | **0 / 0** | Chỉ BM25 tìm được, nhờ chữ "atiso" trong caption |
| Q09 chùa cổ trên đồi | 2 / 2 | 2 / 3 | BM25 nhầm nhà thờ do "kiến trúc cổ" |
| Q10 cà phê săn mây, hoàng hôn | 3 / 3 | 2 / 2 | Câu nhiều điều kiện: mỗi phương pháp chỉ bắt được một nửa |

**Tiếng Việt và tiếng Anh:** cả hai phương pháp đều nhỉnh hơn ở bản tiếng Anh (+2 ảnh mỗi bên). BM25
tăng chủ yếu ở Q06 (1 → 3) vì "railway station" là từ nguyên vẹn, không bị tách âm tiết như "nhà ga
xe lửa"; CLIP tăng ở Q03, Q09 vì bộ mã hóa chữ tiếng Việt là bản đa ngôn ngữ học lại từ bản tiếng Anh.
Mức chênh 2/43 là nhỏ, chỉ nên xem là xu hướng.

## Nhận xét một trường hợp hệ thống xử lý chưa tốt

**Truy vấn Q08 — "ngôi nhà với hình dạng nụ hoa atiso": CLIP 0/5 (trượt Hit@5) ở cả hai ngôn ngữ,
BM25 2/5 (vi), 3/5 (en).**

- **CLIP** trả về nhà gỗ (img_49, img_07), nhà thờ Domaine de Marie (img_39, img_38) và chùa (img_13)
  ở bản tiếng Việt; bản tiếng Anh trả về 4 ảnh nhà thờ Domaine de Marie và nhà ga (img_27). CLIP hiểu
  câu truy vấn theo nghĩa đen là "một ngôi nhà", còn cách người dân ví công trình kính xanh ở Quảng trường
  Lâm Viên như "nụ hoa atiso" là **tri thức địa phương** mà mô hình chỉ nhìn ảnh không biết. Cosine của
  5 ảnh dồn trong khoảng 0.261–0.272 (tiếng Việt) và 0.228–0.249 (tiếng Anh) — CLIP không thấy ảnh nào
  thật sự khớp, thứ hạng gần như ngẫu nhiên.
- **BM25** (tiếng Việt) xếp đúng img_43 (9.68 điểm) và img_42 (8.30) lên đầu nhờ chữ "atiso" mà nhóm đã
  thêm vào caption khi sửa tay; từ hạng 3 điểm tụt hẳn xuống ~5.5 và toàn ảnh sai (khớp các từ phổ biến
  như "ngôi nhà", "hoa"). img_41 và img_44 bị bỏ sót vì caption không có chữ "atiso". Ở bản tiếng Anh,
  BM25 tìm thêm được img_41 nhờ từ "shaped" (caption có "dome-shaped roofs") — khớp chữ, không phải hiểu nghĩa.

→ Đây là trường hợp **caption tạo ra giá trị rõ nhất**: con người đưa tri thức địa phương vào caption.
Nhưng nó cũng cho thấy BM25 **chỉ tìm được những gì caption có ghi**.

**Quan sát thêm — chiều ngược lại:**

- **Caption bỏ sót thì BM25 bó tay, CLIP vẫn thấy:** ở Q05, ảnh img_20 có dòng chữ lớn nhưng mô hình viết
  caption không nhận ra nên caption không ghi; BM25 không bao giờ tìm được img_20, còn CLIP (tiếng Anh)
  xếp nó hạng 3 vì nhìn thẳng vào ảnh.
- **Tách từ tiếng Việt theo âm tiết:** ở Q05, BM25 (tiếng Việt) xếp 3 ảnh thác nước vào hạng 3–5 vì caption của chúng
  có "**dòng** thác", "tảng đá **lớn**" — khớp âm tiết với "**dòng** chữ **lớn**" dù nghĩa hoàn toàn khác.
  Ở Q06, "**kiến trúc** thời Pháp" làm BM25 xếp hai nhà thờ lên hạng 1–2 (âm tiết "kiến", "trúc" hiếm nên
  được điểm cao), trong khi "xe lửa" và "Pháp" không có trong caption nào.
- **Lỗi của CLIP thường "có lý" về hình ảnh:** ở Q06, ảnh sai hạng 4–5 của CLIP tiếng Việt là tháp truyền hình trông giống tháp
  Eiffel (img_55) và nhà thờ Domaine de Marie (kiến trúc Pháp) — CLIP hiểu "thời Pháp" bằng hình ảnh.

**Hướng cải thiện:** tách từ tiếng Việt theo từ ghép (vd thư viện `pyvi`, `underthesea`) cho BM25; kết hợp
hai phương pháp (cộng điểm đã chuẩn hóa của BM25 và CLIP) để vừa dùng được tri thức trong caption, vừa
không phụ thuộc hoàn toàn vào việc caption có ghi đủ hay không.

## Kết luận

- Trên 10 truy vấn, BM25 trên caption và CLIP trên ảnh đạt kết quả gần như ngang nhau (33 so với 32 ảnh
  đúng ở tiếng Việt, 35 so với 34 ở tiếng Anh).
- BM25 mạnh khi caption có đúng từ khóa đặc trưng, nhất là tri thức địa phương do người viết thêm (Q08);
  yếu khi người dùng diễn đạt khác caption, và với tiếng Việt thì dễ khớp nhầm do tách âm tiết (Q05, Q06).
- CLIP không cần caption, hiểu được ý nghĩa hình ảnh và đọc được phần nào chữ trong ảnh (Q05), nhưng không
  biết các cách gọi dân gian (Q08), và điểm số giữa các ảnh rất sát nhau nên khó phân biệt khớp thật với
  khớp yếu.
- Câu truy vấn nhiều điều kiện (Q10) là điểm yếu chung: mỗi phương pháp chỉ thỏa được một phần.

## Cấu trúc

```
CS336-DaLat-checkin-retrieval/
├── build_dataset.py     # bước 0a: ảnh thô theo thư mục địa điểm -> dataset/
├── caption_images.py    # bước 0b: viết caption vi + en bằng Qwen2.5-VL
├── make_catalog.py      # bước 0c: trang xem ảnh + soạn queries.json
├── check_data.py        # bước 1: kiểm tra dataset
├── run_eval.py          # bước 2: chạy 2 phương pháp, Hit@5, hình minh họa
├── app.py               # bước 3: demo Gradio (có giải thích thứ hạng)
├── make_submission.py   # đóng gói ZIP nộp bài
├── retrieval/
│   ├── config.py        # đường dẫn, ngôn ngữ, tham số
│   ├── data.py          # đọc dataset.json, queries.json
│   ├── text_utils.py    # chuẩn hóa, tách từ, stopword
│   ├── evaluate.py      # top-k, Hit@5, bảng kết quả
│   ├── visualize.py     # hình câu truy vấn + top-5
│   └── methods/
│       ├── bm25.py
│       └── clip_search.py
├── dataset/
└── results/
```
