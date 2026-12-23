import os
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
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

train_size = int(0.9 * len(train_dataset))
val_size = len(train_dataset) - train_size
train_subset, val_subset = random_split(
    train_dataset,
    [train_size, val_size],
    generator=torch.Generator().manual_seed(42),
)

training_seed = 42
train_loader = DataLoader(
    train_subset,
    batch_size=64,
    shuffle=True,
    generator=torch.Generator().manual_seed(training_seed),
)
val_loader = DataLoader(val_subset, batch_size=64, shuffle=False)

# 2.Khởi tạo Model
torch.manual_seed(training_seed)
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

train_start = time.perf_counter()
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
    print(f"Epoch [{epoch + 1}/{num_epochs}] | Train Loss: {epoch_loss:.4f}")

train_seconds = time.perf_counter() - train_start

# Validation sau epoch cuối
model.eval()
val_loss_sum = 0.0
correct = 0

with torch.no_grad():
    for images, labels in val_loader:
        outputs = model(images)
        val_loss_sum += criterion(outputs, labels).item() * labels.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()

val_accuracy = 100 * correct / len(val_subset)
val_loss = val_loss_sum / len(val_subset)
print(f"Validation Accuracy (epoch {num_epochs}): {val_accuracy:.2f}%")
print(f"Validation Loss (epoch {num_epochs}): {val_loss:.4f}")
print(f"Total training time: {train_seconds:.2f} s")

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
