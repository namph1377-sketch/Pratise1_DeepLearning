# Practice 1 — PyTorch FashionMNIST Classification

Bài tập thực hành phân loại 10 lớp ảnh trang phục trên bộ dữ liệu **FashionMNIST** bằng **PyTorch**.

## 1. Báo cáo & Kết quả nổi bật

- **Báo cáo điều chỉnh siêu tham số:** [Report_Tuning.md](Report_Tuning.md)
- **Nhật ký chi tiết 12 lượt thử nghiệm:** [Hyperparameter_Tuning_Log.md](Hyperparameter_Tuning_Log.md)
- **Báo cáo trực quan hóa & phân tích lỗi:** [Report_Visualization.md](Report_Visualization.md)

**Cấu hình mô hình chốt cuối:**
- **Kiến trúc:** `784 → 512 → 256 → 10` (`ReLU` sau các lớp ẩn)
- **Huấn luyện:** `Adam` (`lr=0.001`), `batch_size=64`, `num_epochs=10`, `seed=42` (chia 54.000 ảnh train / 6.000 ảnh validation)
- **Kết quả:** Validation Accuracy **89.23%** | Test Accuracy **88.45%** (10.000 ảnh tập Test)
- **Hình ảnh kết quả (`checkpoints/`):**
  - Biểu đồ Training Loss: [`checkpoints/training_loss.png`](checkpoints/training_loss.png)
  - Biểu đồ so sánh Accuracy 12 lượt thử: [`checkpoints/accuracy_comparison.png`](checkpoints/accuracy_comparison.png)
  - Lưới ảnh đối chiếu Predicted vs Actual: [`checkpoints/prediction_visualization.png`](checkpoints/prediction_visualization.png)
  - Ma trận nhầm lẫn trên tập Test: [`checkpoints/confusion_matrix.png`](checkpoints/confusion_matrix.png)

## 2. Cấu trúc thư mục

```text
Pratise1_DeepLearning/
├── checkpoints/                      # Lưu trọng số mô hình (.pth) và các biểu đồ (.png)
│   ├── fashion_mnist.pth
│   ├── training_loss.png
│   ├── accuracy_comparison.png
│   ├── prediction_visualization.png
│   └── confusion_matrix.png
├── model.py                          # Định nghĩa kiến trúc mạng FashionMNISTModel (MLP)
├── train.py                          # Chia train/val, huấn luyện, lưu model & vẽ Training Loss
├── evaluate.py                       # Tải model đã lưu và tính Test Accuracy
├── visualize_results.py              # Vẽ biểu đồ so sánh Test Accuracy qua 12 lượt thử nghiệm
├── visualize_predictions.py          # Hiển thị lưới 3x5 ảnh Predicted vs Actual kèm độ tự tin
├── confusion_matrix.py               # Tính và vẽ Confusion Matrix trên 10.000 ảnh tập Test
├── Report_Tuning.md                  # Báo cáo lựa chọn kiến trúc và tinh chỉnh siêu tham số
├── Hyperparameter_Tuning_Log.md      # Nhật ký output chi tiết của 12 lượt thử nghiệm
├── Report_Visualization.md           # Báo cáo trực quan hóa và phân tích lỗi phân loại
├── requirements.txt                  # Danh sách thư viện cần cài đặt
└── .gitignore                        # Loại trừ .venv/, data/, __pycache__/ khi đẩy lên GitHub
```

## 3. Cài đặt môi trường

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Cài đặt thư viện:
pip install -r requirements.txt
```

> **Lưu ý:** Thư mục `data/` không đẩy lên GitHub. Khi chạy các script lần đầu trên máy mới, PyTorch sẽ tự động tải bộ dữ liệu `FashionMNIST` vào `data/` (`download=True`).

## 4. Thứ tự chạy code

```bash
# 1. Huấn luyện mô hình, đánh giá Validation & vẽ Training Loss
python train.py

# 2. Đánh giá độ chính xác trên tập Test
python evaluate.py

# 3. Trực quan hóa kết quả
python visualize_results.py
python visualize_predictions.py
python confusion_matrix.py
```

## 5. Phân công nhóm (3 thành viên)

| Thành viên | Vai trò | Phạm vi phụ trách |
| :--- | :--- | :--- |
| **Thành viên 1** | Khung sườn & Repo | Quản lý repo GitHub, `.gitignore`, `requirements.txt`, `README.md`, khung `model.py`, `train.py`, `evaluate.py` |
| **Thành viên 2** | Điều chỉnh tham số & Báo cáo | Thực nghiệm 12 lượt kiến trúc/siêu tham số, cập nhật `model.py` & `train.py`, lưu `checkpoints/fashion_mnist.pth` & `checkpoints/training_loss.png`, viết `Report_Tuning.md` & `Hyperparameter_Tuning_Log.md` |
| **Thành viên 3** | Trực quan hóa & Đánh giá | Xây dựng `visualize_results.py`, `visualize_predictions.py`, `confusion_matrix.py`, xuất 3 ảnh phân tích trong `checkpoints/`, viết `Report_Visualization.md` |

## 6. Quy trình làm việc với GitHub

1. Clone repo về máy và tạo nhánh riêng cho phần việc của mình (`feat/hyperparam-tuning`, `feat/visualization`).
2. Không sửa trực tiếp trên `main` cùng lúc; đồng bộ `git pull origin main` trước khi thực hiện và mở Pull Request để merge vào `main`.
