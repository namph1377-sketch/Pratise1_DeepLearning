"""Tạo lưới 3x5 ảnh dự đoán FashionMNIST từ checkpoint cuối."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import FashionMNISTModel


CHECKPOINT = Path("checkpoints/fashion_mnist.pth")
OUTPUT = Path("checkpoints/prediction_visualization.png")

# Tên 10 lớp của bộ dữ liệu FashionMNIST theo đúng thứ tự nhãn từ 0 đến 9.
CLASS_NAMES = (
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
)


def main() -> None:
    # Chuyển ảnh PIL thành Tensor và chuẩn hóa pixel về khoảng phù hợp với lúc huấn luyện.
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    dataset = datasets.FashionMNIST(
        root="./data", train=False, download=True, transform=transform
    )

    # Lấy một batch gồm 15 ảnh để hiển thị thành lưới 3 hàng x 5 cột.
    # shuffle=False giúp thứ tự ảnh được giữ ổn định giữa các lần chạy.
    loader = DataLoader(dataset, batch_size=15, shuffle=False)

    # Khởi tạo đúng kiến trúc mô hình, nạp trọng số từ checkpoint và chuyển sang chế độ đánh giá.
    model = FashionMNISTModel()
    model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=True))
    model.eval()

    # Lấy batch ảnh đầu tiên cùng nhãn thực tế tương ứng.
    images, actual = next(iter(loader))
    # Không cần tính Gradient khi chỉ thực hiện dự đoán.
    with torch.inference_mode():
        # Chuyển đầu ra mô hình thành xác suất bằng softmax.
        probabilities = model(images).softmax(dim=1)
        # Lấy xác suất cao nhất (độ tự tin) và chỉ số lớp được dự đoán.
        confidence, predicted = probabilities.max(dim=1)

    fig, axes = plt.subplots(3, 5, figsize=(13, 8), layout="constrained")
    for index, ax in enumerate(axes.flat):
        # Khôi phục ảnh từ miền chuẩn hóa về khoảng [0, 1] để hiển thị.
        image = images[index, 0].mul(0.5).add(0.5).clamp(0, 1)

        # Lấy nhãn dự đoán và nhãn thực tế của ảnh hiện tại.
        pred_id = predicted[index].item()
        actual_id = actual[index].item()

        # Kiểm tra dự đoán có trùng với nhãn thực tế hay không.
        correct = pred_id == actual_id

        # Hiển thị ảnh xám.
        ax.imshow(image, cmap="gray", vmin=0, vmax=1)

        # Hiển thị nhãn dự đoán, nhãn thực tế và độ tự tin.
        # Màu xanh biểu thị dự đoán đúng; màu đỏ biểu thị dự đoán sai.
        ax.set_title(
            f"Predicted: {CLASS_NAMES[pred_id]}\n"
            f"Actual: {CLASS_NAMES[actual_id]}\n"
            f"Confidence: {confidence[index].item() * 100:.1f}%",
            color="#188038" if correct else "#d93025",
            fontsize=9,
        )
        ax.axis("off")

    fig.suptitle("FashionMNIST: Predicted vs Actual", fontsize=15)

    # Tạo thư mục chứa ảnh nếu chưa tồn tại, sau đó lưu ảnh kết quả.
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=180)
    plt.close(fig)
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
