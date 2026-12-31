# Báo cáo tuning FashionMNIST

Mục đích báo cáo: Trình bày quá trình thử nghiệm các kiến trúc và siêu tham số của mô hình phân loại ảnh FashionMNIST. Các cấu hình được huấn luyện trên tập train và so sánh dựa trên Validation Accuracy, Validation Loss và thời gian huấn luyện để chọn cấu hình phù hợp. Sau đó dùng cấu hình đè xuất để đánh giá trên tập test.

## 1. Thay đổi của `train.py` so với `main`

| Hạng mục | Nhánh `main` | Nhánh `feat/hyperparam-tuning` |
|---|---|---|
| Dữ liệu | Dùng 60.000 ảnh để train. | Chia 54.000 ảnh train và 6.000 ảnh validation bằng `random_split`. Tập test vẫn có 10.000 ảnh. |
| Seed | Script chưa đặt seed. | Cố định seed chia dữ liệu và seed huấn luyện ở `42` để kiểm soát tập validation, khởi tạo trọng số và thứ tự ảnh train. |
| Thời gian | Script chưa đo thời gian train. | Dùng `time.perf_counter()` để đo vòng lặp train. |
| Chỉ số | In Train Loss sau mỗi epoch. | In Train Loss sau mỗi epoch. Cuối lượt, chạy validation một lần, in Validation Accuracy, Validation Loss và thời gian train. |

[train.py](train.py) · [evaluate.py](evaluate.py)

## 2. Quy ước so sánh

1. Ưu tiên **Validation Accuracy ở epoch cuối** cao hơn.
2. Nếu accuracy bằng nhau, xét **Validation Loss ở epoch cuối** thấp hơn.
3. Nếu cả hai chỉ số bằng nhau, xét **tổng thời gian train** ngắn hơn.

Mỗi cấu hình được huấn luyện trên tập train và so sánh bằng kết quả trên tập validation. Khi chốt cấu hình, nhóm cân nhắc mức tăng Validation Accuracy so với thời gian huấn luyện. Train Loss dùng để theo dõi quá trình học. Thời gian train chỉ tính vòng lặp huấn luyện.

## 3. Chọn kiến trúc trước

Sáu kiến trúc dùng cùng Adam, `lr=0.001`, batch `64`, 10 epoch và ReLU sau mỗi lớp ẩn. Mỗi lượt chỉ đổi kiến trúc.

| Lượt | Kiến trúc | Số tham số | Train Loss đầu → cuối | Val Acc cuối | Val Loss cuối | Train (giây) |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `784 → 256 → 128 → 10` | 235,146 | 0.5023 → 0.2208 | 88.47% | 0.3282 | 28.63 |
| 2 | `784 → 256 → 128 → 64 → 10` | 242,762 | 0.5316 → 0.2302 | 88.47% | 0.3231 | 29.02 |
| 3 | `784 → 128 → 64 → 10` | 109,386 | 0.5169 → 0.2356 | 88.83% | 0.3203 | 26.62 |
| 4 | `784 → 128 → 64 → 32 → 10` | 111,146 | 0.5567 → 0.2477 | 88.10% | 0.3348 | 26.94 |
| 5 | `784 → 512 → 256 → 10` | 535,818 | 0.4896 → 0.2118 | 89.23% | 0.3190 | 34.28 |
| 6 | `784 → 512 → 256 → 128 → 10` | 567,434 | 0.5101 → 0.2213 | 88.45% | 0.3418 | 34.91 |

Chọn kiến trúc **`784 → 512 → 256 → 10`** để tuning vì đạt Validation Accuracy cao nhất (**89.23%**) và Validation Loss thấp nhất (**0.3190**). Lượt này mất **34.28 giây** để train.

Nhận xét: So với mạng gốc, Validation Accuracy chênh **+0.76 điểm phần trăm** và thời gian train chênh **+5.65 giây**.

## 4. Tinh chỉnh siêu tham số trên kiến trúc đã chọn

Cố định `784 → 512 → 256 → 10` và dùng lại lượt thử kiến trúc lần 5 làm baseline. Mỗi lượt thử riêng learning rate, batch size hoặc số epoch. Sau đó kiểm tra bộ giá trị cho kết quả tốt.

| Lượt | Thử nghiệm | LR | Batch | Epoch | Train Loss đầu → cuối | Validation Accuracy cuối | Validation Loss cuối | Train (giây) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 5 | Baseline của kiến trúc đã chọn | `0.001` | 64 | 10 | 0.4896 → 0.2118 | 89.23% | 0.3190 | 34.28 |
| 7 | LR 0.01 | `0.01` | 64 | 10 | 0.5871 → 0.3829 | 85.85% | 0.4190 | 34.36 |
| 8 | LR 0.0001 | `0.0001` | 64 | 10 | 0.6312 → 0.2657 | 88.65% | 0.3167 | 33.41 |
| 9 | Batch 32 | `0.001` | 32 | 10 | 0.4910 → 0.2172 | 88.25% | 0.3598 | 46.36 |
| 10 | Batch 128 | `0.001` | 128 | 10 | 0.5082 → 0.2102 | 88.57% | 0.3306 | 28.18 |
| 11 | Epoch 5 | `0.001` | 64 | 5 | 0.4896 → 0.2819 | 87.87% | 0.3452 | 16.76 |
| 12 | Epoch 15 | `0.001` | 64 | 15 | 0.4896 → 0.1597 | 89.45% | 0.3725 | 50.99 |

### Nhận xét từng siêu tham số

- **Learning rate `0.001`:** Đạt Validation Accuracy cao nhất (**89.23%**) trong ba mức đã thử. `0.0001` có Validation Loss thấp hơn một chút (`0.3167` so với `0.3190`) và accuracy thấp hơn (**88.65%**). Với `0.01`, accuracy chỉ đạt **85.85%** và Train Loss tăng nhẹ hai lần, rõ nhất từ `0.3934` ở epoch 6 lên `0.4034` ở epoch 7.
- **Batch `64`:** Ở cùng `lr=0.001` và 10 epoch, batch `64` đạt Validation Accuracy cao nhất (**89.23%**) và Validation Loss thấp nhất (`0.3190`). Batch `128` train nhanh hơn (**28.18** so với **34.28 giây**) và đạt Validation Accuracy **88.57%**.
- **Số epoch:** Validation Accuracy lần lượt là **87.87%**, **89.23%** và **89.45%** ở các mốc 5, 10 và 15 epoch. Khi tăng từ 10 lên 15 epoch, accuracy tăng **0.22 điểm phần trăm**, còn Validation Loss tăng từ `0.3190` lên `0.3725`.

Trên kiến trúc `784 → 512 → 256 → 10`, bộ **Adam, `lr=0.001`, batch `64`, 15 epoch** đạt Validation Accuracy cao nhất (**89.45%**) trong các lượt đã thử (lượt 12). [Output từng lượt chạy](Hyperparameter_Tuning_Log.md)

## 5. Cấu hình đề xuất

So sánh 10 và 15 epoch trên cùng kiến trúc `784 → 512 → 256 → 10`, Adam, `lr=0.001`, batch `64` và seed `42`.

| Số epoch | Validation Accuracy | Validation Loss | Thời gian train |
|---:|---:|---:|---:|
| 10 (lượt 5) | 89.23% | 0.3190 | 34.28 giây |
| 15 (lượt 12) | 89.45% | 0.3725 | 50.99 giây |

**Cấu hình đề xuất:** `784 → 512 → 256 → 10`, Adam, `lr=0.001`, batch `64`, 10 epoch

Nhóm chọn **10 epoch** vì tăng lên 15 epoch tốn thêm **16.71 giây** và chỉ cải thiện Validation Accuracy **0.22 điểm phần trăm**.

## 6. Đánh giá cấu hình đề xuất trên tập test

Sau khi chốt cấu hình đề xuất, nhóm đánh giá mô hình được huấn luyện với cấu hình này trên tập test gồm 10.000 ảnh FashionMNIST. Mô hình dự đoán đúng **8.845 ảnh** và sai **1.155 ảnh**, tương ứng với độ chính xác **88.45%** và tỷ lệ lỗi **11.55%**.

Độ chính xác trên tập test thấp hơn **0.78 điểm phần trăm** so với mức **89.23%** trên tập validation của cùng cấu hình.

Ma trận nhầm lẫn cho thấy mô hình dự đoán nhầm **155 ảnh Shirt thành T-shirt/top** và **117 ảnh Pullover thành Coat**. Các trường hợp này minh họa khó khăn khi phân biệt những loại trang phục có hình dáng gần nhau. [Báo cáo trực quan hóa](Report_Visualization.md)

