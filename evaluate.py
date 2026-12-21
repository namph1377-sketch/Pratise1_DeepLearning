import torch
from model import FashionMNISTModel

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# Load Model
model = FashionMNISTModel()

state_dict = torch.load(
    "checkpoints/fashion_mnist.pth",
    map_location="cpu",
    weights_only=True
)

# Khởi tạo test_loader
model.load_state_dict(state_dict)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

test_dataset = datasets.FashionMNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=64,
    shuffle=False
)


# Evaluation
correct = 0 # Tổng số ảnh dự đoán đúng
total = 0 # Tổng số ảnh đã kiểm tra

model.eval() # Chuyển mô hình sang chế độ Evaluation

with torch.no_grad(): # Tắt tính toán Gradient không cần thiết
    for images, labels in test_loader:
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
            # torch.max(outputs, 1) tìm giá trị lớn nhất theo chiều lớp.
            # _ chứa giá trị lớn nhất.
            # predicted chứa chỉ số lớp có giá trị lớn nhất.

        total += labels.size(0)
        correct += (predicted == labels).sum().item()
            # So sánh rồi trả về các giá trị True/False
            # .sum(): Đếm số giá trị True
            # .item(): chuyển kết quả thành số nguyên Python

accuracy = 100 * correct / total

print(f"Test Accuracy: {accuracy:.2f}%")