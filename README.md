# Practice 1 — PyTorch FashionMNIST Classification

Bài tập thực hành phân loại ảnh quần áo trên bộ dữ liệu **FashionMNIST** bằng **PyTorch**.

## 1. Cấu trúc thư mục

```text
Practise1/
├── checkpoints/                          # Lưu trọng số mô hình (.pth) và các biểu đồ (.png)
├── model.py                              # Định nghĩa kiến trúc mạng FashionMNISTModel (MLP)
├── train.py                              # Chuẩn bị dữ liệu, huấn luyện, lưu model & vẽ Training Loss
├── evaluate.py                           # Tải model đã lưu và tính Test Accuracy
├── visualize_results.py                  # Vẽ biểu đồ so sánh kết quả thử nghiệm siêu tham số
├── visualize_predictions.py              # Hiển thị ảnh thực tế vs nhãn dự đoán và độ tự tin
├── confusion_matrix.py                   # Tạo và vẽ Confusion Matrix trên tập Test
├── FashionMNIST_Hyperparameter_Test_Log.md # Kế hoạch & nhật ký kiểm thử siêu tham số
├── report.md                             # Báo cáo ngắn tổng hợp kết quả nộp bài
├── requirements.txt                      # Danh sách thư viện cần cài đặt
└── .gitignore                            # Loại trừ .venv/, data/, __pycache__/ khi đẩy lên GitHub
```

## 2. Cài đặt môi trường

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Cài đặt thư viện:
pip install -r requirements.txt
```

> **Lưu ý:** Thư mục `data/` không đẩy lên GitHub. Khi chạy `train.py` hoặc `evaluate.py` lần đầu trên máy mới, PyTorch sẽ tự động tải bộ dữ liệu `FashionMNIST` vào `data/` (`download=True`).

## 3. Thứ tự chạy code

```bash
# 1. Huấn luyện mô hình & vẽ biểu đồ Training Loss
python train.py

# 2. Đánh giá độ chính xác trên tập Test
python evaluate.py

# 3. Trực quan hóa kết quả
python visualize_results.py
python visualize_predictions.py
python confusion_matrix.py
```

## 4. Phân công nhóm (3 thành viên)

| Thành viên | Vai trò | Phạm vi phụ trách |
| :--- | :--- | :--- |
| **Thành viên 1** | Khung sườn & Repo | Quản lý repo GitHub, `.gitignore`, `requirements.txt`, `README.md`, `model.py`, `train.py`, `evaluate.py` |
| **Thành viên 2** | Điều chỉnh tham số & Báo cáo | Thực nghiệm siêu tham số, điền số liệu thật vào `FashionMNIST_Hyperparameter_Test_Log.md`, chốt `checkpoints/fashion_mnist.pth`, viết `report.md` |
| **Thành viên 3** | Trực quan hóa & Đánh giá | Cập nhật `visualize_results.py` theo số liệu thật, hoàn thiện `visualize_predictions.py` & `confusion_matrix.py`, xuất ảnh kết quả vào `checkpoints/` |

## 5. Quy trình làm việc với GitHub

1. Clone repo về máy và tạo nhánh riêng cho phần việc của mình (ví dụ: `feat/hyperparam-tuning`, `feat/visualization`).
2. Không sửa trực tiếp trên `main` cùng lúc; chỉ chỉnh sửa các file thuộc phạm vi phụ trách.
3. Trước khi đẩy lên, chạy `git pull origin main` để đồng bộ thay đổi mới nhất, sau đó mở Pull Request vào `main`.
