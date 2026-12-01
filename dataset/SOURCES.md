# Nguồn ảnh

50 ảnh các điểm check-in ở Đà Lạt (kèm một số ảnh gây nhiễu trong thư mục `_nhieu`).

| Địa điểm (thư mục) | Ảnh | Nguồn (link) | Giấy phép |
|---|---|---|---|
| ga_da_lat | 01–04 | … | … |
| … | … | … | … |

- Xử lý: xoay đúng chiều, thu nhỏ cạnh dài còn 1024 px, lưu JPEG, đã xóa EXIF (`build_dataset.py`).
  Ánh xạ ID ↔ ảnh gốc: trường `source_file` trong `dataset.json`.
- Caption: viết tự động bằng Qwen2.5-VL-3B-Instruct (`caption_images.py`), sau đó nhóm đọc lại và sửa tay.
- Câu truy vấn và ảnh phù hợp (`queries.json`): nhóm tự soạn, ghi trước khi chạy so sánh.
