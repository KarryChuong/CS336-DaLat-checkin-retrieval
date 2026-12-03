# Nguồn ảnh

55 ảnh: 12 điểm check-in ở Đà Lạt × 4 ảnh = 48 ảnh, cộng 7 ảnh gây nhiễu (thư mục `_nhieu`,
vẫn là cảnh Đà Lạt nhưng không thuộc 12 điểm trên). 
Ảnh được tổng hợp từ nhiều trang du lịch / blog trên Internet, chỉ dùng cho mục đích học tập.
Trường `source_file` trong `dataset.json` giữ nguyên tên file gốc trên trang nguồn để có thể tra lại.

| Địa điểm (thư mục) | ID ảnh |
|---|---|
| caffee_hoang_hon_chieu | img_01–04 |
| canh_dong_hoa_huong_duong | img_05–08 |
| cho_dem | img_09–12 |
| chua_linh_quy_phap_an | img_13–16 |
| dinh_langbiang | img_17–20 |
| doi_thong_hai_mo | img_21–24 |
| ga_da_lat | img_25–28 |
| ho_tuyen_lam | img_29–32 |
| ho_xuan_huong | img_33–36 |
| nha_tho_domaine_de_marie | img_37–40 |
| quang_truong_lam_vien | img_41–44 |
| thac_datanla | img_45–48 |
| _nhieu | img_49–55 |

Ánh xạ từng ID ↔ file gốc: trường `source_file` trong `dataset.json`.

## Xử lý
- Ảnh: xoay đúng chiều, thu nhỏ cạnh dài còn 1024 px, lưu JPEG, xóa EXIF (`build_dataset.py`).
- `caption` (tiếng Việt): viết tự động bằng Qwen2.5-VL-7B-Instruct (`caption_images.py`),
  sau đó nhóm đối chiếu với ảnh và sửa tay.
- `caption_en`: dịch bằng AI (Claude) từ `caption` tiếng Việt sau khi nhóm sửa tay, để hai bản có cùng nội dung.
- `queries.json`: nhóm tự soạn câu truy vấn và chọn ảnh phù hợp, ghi trước khi chạy so sánh.