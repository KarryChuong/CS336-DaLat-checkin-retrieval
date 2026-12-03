# CS336 — Kết quả 10 truy vấn (vi)

| Truy vấn | Câu truy vấn | ID ảnh phù hợp | BM25 top-5 | BM25 đúng/5 | BM25 Hit | CLIP top-5 | CLIP đúng/5 | CLIP Hit |
|---|---|---|---|---|---|---|---|---|
| Q01 | hồ nước có rừng thông bao quanh | img_23 img_24 img_29 img_30 img_31 img_32 img_33 img_36 | img_32✓ img_24✓ img_30✓ img_29✓ img_33✓ | 5 | ✓ | img_24✓ img_30✓ img_32✓ img_29✓ img_23✓ | 5 | ✓ |
| Q02 | thác nước chảy giữa rừng cây | img_45 img_46 img_47 img_48 img_54 | img_46✓ img_48✓ img_54✓ img_45✓ img_47✓ | 5 | ✓ | img_48✓ img_47✓ img_46✓ img_45✓ img_54✓ | 5 | ✓ |
| Q03 | nhà thờ với tông màu đỏ hồng | img_37 img_38 img_39 img_40 img_53 | img_37✓ img_38✓ img_40✓ img_39✓ img_53✓ | 5 | ✓ | img_37✓ img_40✓ img_38✓ img_53✓ img_27✗ | 4 | ✓ |
| Q04 | cánh đồng hoa màu vàng rực rỡ | img_05 img_06 img_07 img_08 | img_08✓ img_05✓ img_06✓ img_07✓ img_39✗ | 4 | ✓ | img_08✓ img_06✓ img_05✓ img_07✓ img_21✗ | 4 | ✓ |
| Q05 | đỉnh đồi với rất nhiều cỏ và có dòng chữ lớn trên đó | img_17 img_18 img_19 img_20 | img_18✓ img_19✓ img_47✗ img_46✗ img_48✗ | 2 | ✓ | img_07✗ img_18✓ img_19✓ img_22✗ img_17✓ | 3 | ✓ |
| Q06 | nhà ga xe lửa với kiến trúc thời Pháp | img_25 img_26 img_27 img_28 | img_53✗ img_40✗ img_27✓ img_44✗ img_43✗ | 1 | ✓ | img_25✓ img_27✓ img_28✓ img_55✗ img_37✗ | 3 | ✓ |
| Q07 | khu chợ đêm đông người qua lại | img_09 img_10 img_11 img_12 | img_11✓ img_12✓ img_09✓ img_27✗ img_10✓ | 4 | ✓ | img_11✓ img_12✓ img_10✓ img_09✓ img_51✗ | 4 | ✓ |
| Q08 | ngôi nhà với hình dạng nụ hoa atiso | img_41 img_42 img_43 img_44 | img_43✓ img_42✓ img_49✗ img_23✗ img_39✗ | 2 | ✓ | img_49✗ img_07✗ img_39✗ img_13✗ img_38✗ | 0 | ✗ |
| Q09 | ngôi chùa với kiến trúc cổ trên đồi | img_13 img_14 img_16 | img_14✓ img_53✗ img_40✗ img_13✓ img_43✗ | 2 | ✓ | img_13✓ img_14✓ img_38✗ img_33✗ img_27✗ | 2 | ✓ |
| Q10 | quán cà phê với view săn mây và ngắm hoàng hôn | img_01 img_02 img_03 img_04 img_49 | img_01✓ img_04✓ img_02✓ img_31✗ img_36✗ | 3 | ✓ | img_03✓ img_04✓ img_50✗ img_16✗ img_52✗ | 2 | ✓ |

- **Hit@5 BM25: 10/10** (100%)
- **Hit@5 CLIP: 9/10** (90%)

✓ = ảnh phù hợp (có trong relevant_ids), ✗ = ảnh không phù hợp.
