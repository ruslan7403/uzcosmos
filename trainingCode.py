import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision.datasets import GTSRB
from torchvision import transforms
from torch.utils.data import DataLoader
import torchvision.models as models
import os

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_CLASSES = 43
EPOCHS = 15
BATCH_SIZE = 64
LR = 1e-3

# -----------------------
# Strong Augmentation
# -----------------------
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(64, scale=(0.7, 1.0)),
    transforms.RandomRotation(25),
    transforms.ColorJitter(0.3,0.3,0.3),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
])

test_transform = transforms.Compose([
    transforms.Resize((64,64)),
    transforms.ToTensor(),
])

# -----------------------
# Dataset
# -----------------------
train_data = GTSRB(root="data", split="train", download=False, transform=train_transform)
test_data = GTSRB(root="data", split="test", download=False, transform=test_transform)

train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# -----------------------
# Model
# -----------------------
class SignNet(nn.Module):
    def __init__(self):
        super().__init__()
        base = models.mobilenet_v2(weights="DEFAULT")
        self.features = base.features
        self.pool = nn.AdaptiveAvgPool2d((1,1))
        self.embed = nn.Linear(1280,128)
        self.classifier = nn.Linear(128, NUM_CLASSES)

    def forward(self,x):
        x = self.features(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        emb = F.normalize(self.embed(x), p=2, dim=1)
        logits = self.classifier(emb)
        return logits, emb

model = SignNet().to(DEVICE)

# -----------------------
# Loss & Optimizer
# -----------------------
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)

best_acc = 0.0

print("Training started...\n")

for epoch in range(EPOCHS):
    model.train()
    train_correct = 0
    train_total = 0
    train_loss = 0

    for imgs, labels in train_loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)

        logits, _ = model(imgs)
        loss = criterion(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        preds = logits.argmax(1)
        train_correct += (preds == labels).sum().item()
        train_total += labels.size(0)

    train_acc = train_correct / train_total

    # -----------------------
    # Evaluation
    # -----------------------
    model.eval()
    test_correct = 0
    test_total = 0

    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            logits, _ = model(imgs)
            preds = logits.argmax(1)
            test_correct += (preds == labels).sum().item()
            test_total += labels.size(0)

    test_acc = test_correct / test_total

    print(f"Epoch {epoch+1}/{EPOCHS}")
    print(f"Train Loss: {train_loss:.3f}")
    print(f"Train Acc : {train_acc:.4f}")
    print(f"Test  Acc : {test_acc:.4f}")
    print("-"*40)

    # Save best model
    if test_acc > best_acc:
        best_acc = test_acc
        torch.save(model.state_dict(), "sign_model_best.pth")
        print("Best model saved.\n")

print("Training finished.")
print(f"Best Test Accuracy: {best_acc:.4f}")
