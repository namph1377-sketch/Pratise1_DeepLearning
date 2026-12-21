import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from model import FashionMNISTModel
import matplotlib.pyplot as plt

# 1. Chuẩn bị dữ liệu
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

train_dataset = datasets.FashionMNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True
)

# 2.Khởi tạo Model
model = FashionMNISTModel()

# 3. Khởi tạo Loss và Optimizer
criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

# 4. Training
num_epochs = 10
train_losses = []

for epoch in range(num_epochs):
    running_loss = 0.0

    for images, labels in train_loader:
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    
    epoch_loss = running_loss / len(train_loader)
    train_losses.append(epoch_loss)

    print(
        f"Epoch [{epoch+1}/{num_epochs}], "
        f"Loss: {epoch_loss:.4f}"
    )

# 5. Lưu mô hình
os.makedirs("checkpoints", exist_ok=True)
torch.save(model.state_dict(), "checkpoints/fashion_mnist.pth")

print("Model saved successfully")

# 6. Visualize Training Loss
plt.plot(range(1, num_epochs + 1), train_losses, marker="o")

plt.title("Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.xticks(range(1, num_epochs + 1))
plt.grid(True)

plt.savefig("checkpoints/training_loss.png")
plt.show()

