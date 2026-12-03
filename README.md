# Tìm kiếm địa điểm check-in ở Đà Lạt bằng câu mô tả: So sánh khớp từ khóa trên caption (BM25) và so khớp trực tiếp với ảnh (CLIP)

**Môn:** CS336 — Truy vấn thông tin đa phương tiện
<br>**Lớp:** CS336.R12
<br>**Thành viên:** Bùi Huy Chương — MSSV: 24520230 · Phạm Quang Hữu Phước — MSSV: 24521411

## Bài toán

**Nhu cầu:** du khách lên kế hoạch đi Đà Lạt, chưa biết tên địa điểm, chỉ biết mình muốn kiểu khung cảnh nào
(vd "hồ nước có sương mù buổi sáng", "nhà ga cổ kiến trúc Pháp"). Người dùng gõ **một câu mô tả** và hệ thống
trả về 5 ảnh phù hợp nhất trong tập 50 ảnh các điểm check-in ở Đà Lạt (kèm một số ảnh gây nhiễu).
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
  "caption": "Bức ảnh cho thấy một cảnh quan đẹp với một cấu trúc bằng gỗ hình tam giác, có bảng......",
  "caption_en": "The photo depicts a serene outdoor setting with a wooden arbor leading to a .....",
  "caption_model": "Qwen/Qwen2.5-VL-7B-Instruct"}
]
```
`location` và `source_file` chỉ để hiển thị / truy nguồn — **không** phương pháp nào dùng để tìm kiếm.

`queries.json` (soạn bằng `dataset/catalog.html`)
```json
[
  {"query_id": "Q01",
   "text": "hồ nước có sương mù buổi sáng",
   "text_en": "a misty lake in the morning",
   "source_img_id": "img_03",
   "relevant_ids": ["img_03", "img_04", "img_12"]}
]
```
`relevant_ids` = **mọi** ảnh khớp với câu mô tả (có thể thuộc nhiều địa điểm), chọn bằng mắt trước khi chạy so sánh.

## Cách chạy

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

### Viết caption trên Google Colab (GPU T4)

Chạy `build_dataset.py` trên máy, commit + push `dataset/` lên GitHub, rồi trên Colab:

```python
!git clone https://github.com/KarryChuong/CS336-DaLat-checkin-retrieval.git
%cd CS336-DaLat-checkin-retrieval
!pip install -q -r requirements.txt
!python caption_images.py --model Qwen/Qwen2.5-VL-7B-Instruct
from google.colab import files; files.download("dataset/dataset.json")
```
Chép `dataset.json` tải về đè lên `dataset/dataset.json` trên máy. Mất khoảng 5–10 phút cho 50 ảnh.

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

| Phương pháp | Hit@5 (vi) | Hit@5 (en) |
|---|---|---|
| BM25 | …/10 | …/10 |
| CLIP | …/10 | …/10 |

## Nhận xét một trường hợp hệ thống xử lý chưa tốt

*(Điền sau khi có kết quả.)*

## Cấu trúc

```
text-to-image-retrieval/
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
