# Báo cáo Day 17

`n_train = 55000` cho mọi lượt phân loại, 2 epoch. Máy chạy: Windows 11, CPU Intel Core i5-1035G1 (không GPU), PyTorch 2.15.0+cpu.

## 1. MLP và CNN

| Model | Tham số | val_acc qua 3 seed | test_acc qua 3 seed |
|---|---:|---:|---:|
| raw_mlp | 50,890 | 0.9523 ± 0.0041 | 0.9583 ± 0.0034 |
| cnn w8-flatten | 9,098 | 0.9809 ± 0.0016 | 0.9848 ± 0.0010 |

CNN có ít tham số hơn MLP khoảng 5.6 lần nhưng `val_acc` cao hơn 2.86 điểm phần trăm và dao động giữa các seed nhỏ hơn. Lý do là CNN dùng chung kernel. Một bộ lọc 3×3 có 9 trọng số được trượt qua mọi vị trí, nên một nét (cạnh, góc, đoạn cong) chỉ cần học một lần và nhận ra được ở bất kỳ đâu. MLP phải học một trọng số riêng cho mỗi cặp (pixel, neuron), nên tốn nhiều tham số mà vẫn không có giả định nào về tính cục bộ. Đổi lại, ít tham số không có nghĩa là ít phép tính. CNN áp kernel tại cả 784 vị trí, nên `p95_ms` chậm hơn khoảng 10 lần (1.101 so với 0.113 ms ở seed 0) và train lâu hơn khoảng 9 lần (trung bình 38.4 so với 4.3 s).

## 2. Xáo pixel ở seed 0

| Model | val_acc ảnh gốc | val_acc ảnh xáo | Chênh lệch (điểm phần trăm) |
|---|---:|---:|---:|
| raw_mlp | 0.9482 | 0.9528 | +0.46 |
| cnn | 0.9820 | 0.9452 | −3.68 |

MLP gần như không bị ảnh hưởng. Mức +0.46 nằm trong dao động giữa các seed (độ lệch chuẩn 0.41 điểm). MLP duỗi ảnh thành vector 784 số ngay từ đầu, nên một hoán vị cố định chỉ tương đương việc đổi thứ tự các hàng của `W1`. Thông tin MLP dùng không đổi. CNN mất 3.68 điểm `val_acc` và 3.55 điểm `test_acc` (0.9847 → 0.9492). Loss train ở epoch 2 vẫn còn 0.145, so với 0.023 khi dùng ảnh gốc. Sau khi xáo, mỗi ô 3×3 không còn chứa các pixel thật sự nằm cạnh nhau, nên giả định "pixel gần nhau thì liên quan đến nhau" của conv không còn đúng. Ưu thế của CNN đến từ vị trí tương đối giữa các pixel, chứ không phải từ việc có nhiều tham số hơn.

## 3. Thử nghiệm ở seed 0

Ngưỡng: `val_acc` của CNN gốc ở seed 0 là 0.9820, nên các cấu hình thử phải đạt `val_acc ≥ 0.9770`.

| Model | Config | val_acc | val_shift4 | params | p95_ms | train_s | Đạt ngưỡng |
|---|---|---:|---:|---:|---:|---:|:---:|
| cnn | w8-flatten (gốc) | 0.9820 | 0.6126 | 9,098 | 1.101 | 34.7 | mốc |
| cnn | w8-flatten-aug2 | 0.9800 | **0.9088** | 9,098 | 0.964 | 58.2 | ✅ |
| cnn | w8-flatten-bn | 0.9816 | 0.6386 | 9,146 | 0.864 | 42.3 | ✅ |
| cnn | w8-gap | 0.6622 | 0.6484 | 1,418 | 0.897 | 43.1 | ❌ |
| lstm | default | 0.9682 | 0.4762 | 24,714 | 0.951 | 13.0 | ❌ |

- **augment 2:** `val_shift4` tăng 29.6 điểm mà `val_acc` chỉ giảm 0.2 điểm, với cùng số tham số và độ trễ tương đương. Mô hình chỉ được train trên ảnh lệch tối đa 2 pixel nhưng vẫn khái quát được sang ảnh lệch 4 pixel. Bước dịch ảnh ở mọi batch làm thời gian train tăng ở seed 0 (58.2 so với 34.7 s). Nhưng ở seed 1 và 2, thời gian train (36.7 và 39.4 s) ngang với CNN gốc, nên phần lớn chênh lệch là do thời gian đo trên CPU dao động.
- **BatchNorm:** train ổn định, `val_acc` gần như giữ nguyên, nhưng `val_shift4` chỉ tăng 2.6 điểm. Chuẩn hoá không dạy mô hình bỏ qua vị trí.
- **GAP head:** lấy trung bình toàn ảnh nên `val_shift4` gần bằng `val_acc` (0.648 so với 0.662), tức mô hình gần như không còn phụ thuộc vị trí. Nhưng lớp phân loại chỉ còn 16 đặc trưng (1,418 tham số), nên sau 2 epoch mô hình thiếu khớp nặng.
- **LSTM (kiến trúc khác CNN):** đọc 28 hàng, mỗi bước một hàng. Mô hình có nhiều tham số hơn CNN khoảng 2.7 lần và train nhanh hơn (13.0 so với 34.7 s), nhưng `val_acc` thấp hơn 1.38 điểm và `val_shift4` chỉ còn 0.4762. Dịch ngang 4 pixel làm thay đổi nội dung của mọi hàng. LSTM không dùng chung trọng số theo chiều ngang như conv, nên nó nhạy với dịch ngang hơn cả CNN gốc.

## 4. Cấu hình đề xuất

**Đề xuất: `cnn` với config `w8-flatten-aug2`** (`python train.py --model cnn --augment 2`).

Lý do chọn: chỉ dựa trên tập val ở seed 0. Có hai cấu hình đạt ngưỡng 0.9770 là aug2 (0.9800) và bn (0.9816). Trong hai cấu hình này, aug2 có `val_shift4` cao nhất (0.9088 so với 0.6386). Tôi không dùng số đo trên test khi chọn. Sau khi chọn, tôi chạy thêm seed 1 và 2.

| Cấu hình (3 seed) | val_acc | val_shift4 | test_acc | shift4_acc (test) |
|---|---:|---:|---:|---:|
| cnn w8-flatten (gốc) | 0.9809 ± 0.0016 | 0.6055 ± 0.0112 | 0.9848 ± 0.0010 | 0.6306 ± 0.0125 |
| cnn w8-flatten-aug2 | 0.9791 ± 0.0009 | 0.9002 ± 0.0076 | 0.9851 ± 0.0007 | 0.9099 ± 0.0064 |

Trên test, độ chính xác với ảnh gốc gần như không đổi (+0.03 điểm, nhỏ hơn độ lệch chuẩn). Độ chính xác khi chữ số lệch 4 pixel tăng từ 63.1% lên 91.0%, và kết quả ổn định qua cả ba seed. Mô hình vẫn có 9,098 tham số. Độ trễ không đổi, vì augmentation chỉ chạy lúc train: p95 khoảng 0.98 ms mỗi ảnh trên CPU (0.85–1.14 ms qua ba seed), so với 1.01 ms của CNN gốc.

**Rủi ro khi dùng thực tế:** augmentation chỉ dạy mô hình chịu được phép dịch ngang và dọc tối đa 2 pixel. Ảnh thật (chụp phiếu, form viết tay) có thể bị xoay, đổi kích cỡ, nét mảnh hoặc đậm khác MNIST, có nhiễu nền, hoặc chữ số lệch xa hơn 4 pixel. Đây là những thay đổi mà lần đánh giá này chưa đo, nên độ chính xác 98.5% có thể giảm mạnh. Trước khi triển khai, cần kiểm tra trên dữ liệu thật của bài toán và cân nhắc thêm augmentation xoay hoặc đổi tỉ lệ.
