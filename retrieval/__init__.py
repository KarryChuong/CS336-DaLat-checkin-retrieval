"""Tìm ảnh bằng câu mô tả: so sánh BM25 (khớp từ khóa với caption) và CLIP (so trực tiếp với ảnh).

- config:     đường dẫn, ngôn ngữ, tham số
- data:       đọc dataset/dataset.json và dataset/queries.json
- text_utils: chuẩn hóa và tách từ tiếng Việt / tiếng Anh
- evaluate:   xếp hạng top-k, tính Hit@k, xuất bảng kết quả
- visualize:  ghép câu truy vấn + top-k ảnh của từng phương pháp thành một hình
- methods/:   hai phương pháp được so sánh
"""
