"""Đánh giá checkpoint cuối và lưu ma trận nhầm lẫn FashionMNIST."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import FashionMNISTModel


CHECKPOINT = Path("checkpoints/fashion_mnist.pth")
OUTPUT = Path("checkpoints/confusion_matrix.png")
CLASS_NAMES = (
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
)


def main() -> None:
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])

    # Tải toàn bộ tập Test FashionMNIST.
    dataset = datasets.FashionMNIST(
        root="./data", train=False, download=True, transform=transform
    )
    # Chia dữ liệu thành các batch 256 ảnh để đánh giá lần lượt.
    loader = DataLoader(dataset, batch_size=256, shuffle=False)

    model = FashionMNISTModel()
    model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=True))
    model.eval()

    actual_batches = []
    predicted_batches = []

    # Tắt tính Gradient vì bước này chỉ dùng mô hình để suy luận.
    with torch.inference_mode():
        for images, labels in loader:
            # Lấy lớp có điểm đầu ra cao nhất làm nhãn dự đoán.
            predicted_batches.append(model(images).argmax(dim=1))
            # Lưu nhãn thực tế để đối chiếu với dự đoán.
            actual_batches.append(labels)

     # Ghép các batch thành một Tensor rồi chuyển sang NumPy để dùng scikit-learn.
    actual = torch.cat(actual_batches).numpy()
    predicted = torch.cat(predicted_batches).numpy()
    
     # Tính ma trận nhầm lẫn cho đủ 10 lớp, kể cả lớp không xuất hiện trong dự đoán.
    matrix = confusion_matrix(actual, predicted, labels=range(len(CLASS_NAMES)))

    # Tạo khung hình và vẽ heatmap bằng Seaborn.
    fig, ax = plt.subplots(figsize=(11, 9), layout="constrained")
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        cbar_kws={"label": "Number of test images"},
        ax=ax,
    )
    ax.set_title("FashionMNIST Confusion Matrix (Test Set)")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Actual label")
    ax.tick_params(axis="x", labelrotation=35)
    ax.tick_params(axis="y", labelrotation=0)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=180)
    plt.close(fig)
    print(f"Evaluated {len(actual)} test images; saved {OUTPUT}")


if __name__ == "__main__":
    main()
