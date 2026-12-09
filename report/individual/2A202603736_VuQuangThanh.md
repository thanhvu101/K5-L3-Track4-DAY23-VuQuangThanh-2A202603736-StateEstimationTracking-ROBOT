# Day 23 · Báo cáo · nhánh ROBOT

- Họ tên: Vũ Quang Thanh
- MSSV: 2A202603736
- Nhánh chính: ROBOT
- Dùng AI thế nào (nếu có): Dùng Copilot/AI hỗ trợ gỡ lỗi các TODO 1–8, rà soát lại bằng test và tổ chức diễn giải kết quả. Dự đoán A–D được lưu qua runner trước lần chạy đầu tiên; số liệu báo cáo lấy từ các tệp runner sinh.

## 1. TODO

Kết quả `python -m pytest -q src/robot/tests`: **26 passed, 1 skipped** (bonus Re-ID chưa làm).

TODO 4 khó nhất vì Hungarian phải nhận ma trận đã gate để tối đa số cặp hợp lệ; lọc sau khi giải có thể làm mất một cặp. Lỗi đầu tiên khi kiểm thử là chạy `pytest -q tests` từ thư mục gốc nên pytest không tìm thấy thư mục đó; chạy lại với đường dẫn `src/robot/tests` thì test qua.

## 2. Bộ lọc · thí nghiệm A

**Dự đoán ban đầu**:
> Tôi dự đoán q=0.6, r=0.03 sẽ cho HOTA tuning cao nhất: giảm R giúp phép đo box rõ nét kéo trạng thái về đúng vị trí, còn q=0.6 đủ thích ứng chuyển động; NIS_mean eval có thể vượt 4 do R nhỏ hơn.

| | cấu hình | HOTA tuning | HOTA eval | NIS_mean eval |
|---|---|---:|---:|---:|
| mặc định | q=0.6, r=0.06 | 0.306 | 0.299 | 2.526 |
| chọn | q=2.4, r=0.03 | 0.333 | 0.325 | 3.320 |

- NIS_mean của cấu hình chọn là 3.320, thấp hơn 4 chiều phép đo 0.680; theo phép so sánh thô, bộ lọc hơi thiếu tự tin (độ bất định dự báo lớn). Tuy nhiên NIS ở đây chỉ tính các update đã ghép, nên gate và lựa chọn cặp có thể loại bớt residual lớn và kéo trung bình xuống.
- Hai cấu hình cùng q/r=20 là (0.3, 0.015) và (0.6, 0.03): HOTA tuning gần như không đổi (0.323 so với 0.322), nhưng NIS đổi mạnh (23.842 so với 6.139). Tỉ lệ q/r không mô tả đầy đủ covariance: q đi vào Q rồi lan qua bước dự đoán, còn r đi trực tiếp vào R; ghép cặp và gate cũng ảnh hưởng các residual được lấy trung bình.
- Dự đoán sai cấu hình thắng: q=2.4, r=0.03 mới có HOTA cao nhất. NIS eval của cấu hình chọn là 3.320, không vượt 4 như dự đoán; tăng q giúp mô hình thích ứng chuyển động tốt hơn, còn NIS bị ảnh hưởng bởi cả Q và tập update đã qua gate.

## 3. Liên kết · thí nghiệm B

**Dự đoán ban đầu**:
> Tôi dự đoán ByteTrack hai tầng sẽ tăng HOTA eval normal và dense nhiều nhất so với Hungarian một tầng, vì detection điểm thấp giữ được liên kết khi che khuất; Hungarian có thể chỉ nhỉnh greedy ít do gate IoU đã loại phần lớn cặp xấu.

| bậc | HOTA eval normal | IDF1 | IDSW | HOTA eval dense |
|---|---:|---:|---:|---:|
| IoU · greedy · 1 tầng | 0.320 | 0.384 | 128.25 | 0.292 |
| IoU · Hungarian · 1 tầng | 0.319 | 0.382 | 128.75 | 0.291 |
| + ByteTrack 2 tầng | 0.325 | 0.382 | 131.25 | 0.301 |
| + ngoại hình (ReID) | 0.329 | 0.391 | 122.75 | 0.307 |
| + bù chuyển động camera | 0.390 | 0.434 | 88.00 | 0.349 |
| + ReID + CMC | 0.399 | 0.448 | 79.75 | 0.361 |

- Cặp chỉ đổi CMC là `+ ByteTrack 2 tầng` → `+ bù chuyển động camera`: HOTA tăng 0.065 trên normal (0.325 → 0.390) và 0.048 trên dense (0.301 → 0.349), lớn nhất trong các cặp một thành phần. Bù homography theo yaw đưa tâm box dự đoán về gần detection trước khi tính IoU, giảm miss và đổi ID khi robot quay. Thêm ReID trên cấu hình đã có CMC tăng thêm 0.009 normal và 0.012 dense.
- Hungarian so với greedy: HOTA normal giảm khoảng 0.001 (0.320 → 0.319), IDF1 giảm 0.0013 (0.3837 → 0.3824), IDSW tăng 0.50 (128.25 → 128.75). Đếm trên bốn seed eval, sau gate khoảng 51.1% hàng không còn ứng viên, 47.9% chỉ còn một, và chỉ 1.0% còn từ hai ứng viên trở lên; phần lớn quyết định gần như bị gate định sẵn nên thuật toán gán khác nhau ít.
- `dense` không đổi kết luận: CMC vẫn là thay đổi đơn lẻ đem lại mức tăng lớn nhất; ReID + CMC vẫn là bậc có HOTA cao nhất trong B.

## 4. Vòng đời · thí nghiệm C

**Dự đoán ban đầu**:
> Tôi dự đoán n_init=3, max_age=30 sẽ giữ HOTA cân bằng nhất: xác nhận nhiều khung lọc bớt detection giả, còn tuổi 3 giây giúp nối qua che khuất vừa phải mà không giữ track cũ quá lâu; cấu hình cực trị sẽ đánh đổi FP và IDSW.

- Cấu hình chọn là n_init=1, max_age=30. Trên eval, FP tăng từ 5.75 (mặc định n_init=3, max_age=30) lên 8.00, IDSW tăng từ 79.75 lên 86.50; HOTA tăng từ 0.399 lên 0.419.
- Dự đoán chọn mặc định sai. n_init nhỏ xác nhận track sớm hơn, tăng recall/HOTA nhưng dễ đưa detection giả vào output (FP tăng). Ở tuning, n_init=1,max_age=5 có HOTA 0.397 và IDSW 99.25; tăng max_age lên 30 cho HOTA 0.416 và IDSW 86.25, phù hợp việc giữ track qua gap. Tăng lên 60 không giúp thêm (HOTA 0.414, IDSW 88.00); giữ track quá lâu không đảm bảo giảm lỗi.

## 5. Lỗi còn lại · diagnose và trình xem

Bảng `diagnose` (tổng 4 seed tuning, các cột swap_0gap / gap_2_29 / reentry_30plus / while_turning / lookalike): **41 / 184 / 160 / 252 / 42**. Tổng cộng có 385 lần đổi ID; hai cờ ngữ cảnh có thể cùng đúng cho một sự kiện.

- Nhiều nhất là `gap_2_29` (184), kế đến `reentry_30plus` (160); chỉ 41 là đổi ngay không gap. `while_turning` xuất hiện 252 lần và `lookalike` 42 lần, cho thấy chuyển động camera và ngoại hình tương tự đi kèm một phần lỗi.
- Ví dụ trong seed tuning 326112, t=21.3 s (khung 213; `view_tuning0_normal.html`), person 0 đổi ID 30 → 45 sau gap 59 khung; event ghi nhận cả `turning=True` và `lookalike=True`.
- Gap 59 khung vượt `max_age=30`, nên track cũ đã bị xoá. Để khôi phục danh tính cần gallery đặc trưng dài hạn cùng thông tin quỹ đạo/vị trí theo thời gian; với người mặc giống nhau, embedding đơn lẻ có thể không đủ và cần thêm ngữ cảnh chuyển động/không gian.

## 6. Thí nghiệm D (mở)

- Giả thuyết ban đầu:
  > Giả thuyết: output_coast=2 sẽ tăng HOTA và IDF1 trên normal/dense so với C-chosen vì giữ hộp dự đoán của track đã xác nhận qua hai khung mất detection, giảm FN và đứt ID; đổi lại có thể tăng FP nếu người đã khuất khỏi vùng nhìn.
- Các lượt tuning chỉ đổi `output_coast`: `coast-1` cho HOTA 0.432 normal / 0.394 dense; `coast-2` cho 0.437 / 0.401. Chọn `coast-2` vì HOTA normal trên tuning cao nhất, đồng thời dense cũng cao hơn; `D --final` đã chạy một lần cho nhãn này.
- Thay đổi: `src/robot/configs/D-output-coast-2.json` đặt `"output_coast": 2` (một trường thay đổi so với C-chosen).

| | HOTA tuning normal | HOTA tuning dense | HOTA eval normal | HOTA eval dense | IDSW eval normal |
|---|---:|---:|---:|---:|---:|
| C-chosen | 0.416 | 0.376 | 0.419 | 0.378 | 86.50 |
| coast-2 (`--final`) | 0.437 | 0.401 | 0.442 | 0.404 | 84.00 |

- coast-2 tăng HOTA eval 0.023 normal và 0.026 dense, IDSW normal giảm 2.50; giả thuyết tăng HOTA đúng. Đổi lại FP normal tăng từ 8.00 lên 133.50 và dense từ 15.25 lên 208.00. Xuất box dự đoán trong hai khung mất detection giảm FN/đứt đoạn nhưng cũng tạo nhiều box giả khi người đã rời vùng nhìn; cần cân nhắc precision, không chỉ HOTA.

## 7. Metric

Trong B eval normal, Hungarian một tầng có MOTA 0.5030 cao hơn greedy 0.5014, nhưng IDF1 lại thấp hơn (0.3824 so với 0.3837). MOTA chủ yếu cộng FP/FN/IDSW theo từng lỗi, còn IDF1 ghép một ID track toàn cục cho mỗi người suốt chuỗi; thay đổi gán có thể cải thiện đếm phát hiện nhưng làm liên kết danh tính dài hạn kém đi một chút.
