import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.datasets import GTSRB
from torchvision import transforms
import torchvision.models as models
from torch.utils.data import DataLoader
from PIL import Image
from collections import defaultdict

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_CLASSES = 43
THRESHOLD = 0.95

# -----------------------
# Class names
# -----------------------
class_names = {
0:"Speed limit 20", 1:"Speed limit 30", 2:"Speed limit 50", 3:"Speed limit 60",
4:"Speed limit 70", 5:"Speed limit 80", 6:"End speed limit 80",
7:"Speed limit 100", 8:"Speed limit 120", 9:"No passing",
10:"No passing trucks", 11:"Right-of-way at intersection",
12:"Priority road", 13:"Yield", 14:"Stop",
15:"No vehicles", 16:"No trucks", 17:"No entry",
18:"General caution", 19:"Dangerous curve left",
20:"Dangerous curve right", 21:"Double curve",
22:"Bumpy road", 23:"Slippery road", 24:"Road narrows",
25:"Road work", 26:"Traffic signals", 27:"Pedestrians",
28:"Children crossing", 29:"Bicycles crossing",
30:"Beware ice/snow", 31:"Wild animals",
32:"End speed limits", 33:"Turn right ahead",
34:"Turn left ahead", 35:"Ahead only",
36:"Go straight or right", 37:"Go straight or left",
38:"Keep right", 39:"Keep left", 40:"Roundabout",
41:"End no passing", 42:"End no passing trucks"
}

# -----------------------
# Transform
# -----------------------
transform = transforms.Compose([
    transforms.Resize((64,64)),
    transforms.ToTensor(),
])

# -----------------------
# Model
# -----------------------
class SignNet(nn.Module):
    def __init__(self):
        super().__init__()
        base = models.mobilenet_v2(weights="DEFAULT")
        self.features = base.features
        self.pool = nn.AdaptiveAvgPool2d((1,1))
        self.embed = nn.Linear(1280,128)  # bigger embedding
        self.classifier = nn.Linear(128, NUM_CLASSES)

    def forward(self,x):
        x = self.features(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        emb = F.normalize(self.embed(x), p=2, dim=1)
        logits = self.classifier(emb)
        return logits, emb

model = SignNet().to(DEVICE)
model.load_state_dict(torch.load("sign_model_best.pth", map_location=DEVICE))
model.eval()

print("Model loaded")

# -----------------------
# Build gallery from FULL train set
# -----------------------
train_data = GTSRB(root="data", split="train", download=False, transform=transform)

embeddings_by_class = defaultdict(list)

with torch.no_grad():
    for img, label in train_data:
        img = img.unsqueeze(0).to(DEVICE)
        emb = model(img)[1]
        embeddings_by_class[label].append(emb.squeeze().cpu())

gallery_embs = []
gallery_labels = []

for label in range(NUM_CLASSES):
    embs = torch.stack(embeddings_by_class[label])
    mean_emb = embs.mean(dim=0)
    mean_emb = F.normalize(mean_emb, p=2, dim=0)
    gallery_embs.append(mean_emb)
    gallery_labels.append(label)

gallery_embs = torch.stack(gallery_embs)

print("Gallery built using FULL dataset")

# -----------------------
# TEST ACCURACY (real evaluation)
# -----------------------
test_data = GTSRB(root="data", split="test", download=False, transform=transform)
test_loader = DataLoader(test_data, batch_size=64, shuffle=False, num_workers=0)

correct = 0
total = 0

with torch.no_grad():
    for imgs, labels in test_loader:
        imgs = imgs.to(DEVICE)
        logits, _ = model(imgs)
        preds = logits.argmax(1).cpu()
        correct += (preds == labels).sum().item()
        total += labels.size(0)

print(f"Test Accuracy: {correct/total:.4f}")

# -----------------------
# Single Image Test
# -----------------------
img = Image.open("childrenTraffic.jpg").convert("RGB")
img_t = transform(img).unsqueeze(0).to(DEVICE)

with torch.no_grad():
    logits, test_emb = model(img_t)
    classifier_pred = logits.argmax(1).item()

    sims = F.cosine_similarity(test_emb.cpu(), gallery_embs)
    best = sims.argmax().item()
    similarity = sims[best].item()

print("\nClassifier Prediction:", class_names[classifier_pred])
print("Embedding Prediction:", class_names[gallery_labels[best]])
print("Similarity:", similarity)

if similarity < THRESHOLD:
    print("Final Decision: UNKNOWN SIGN")
else:
    print("Final Decision:", class_names[gallery_labels[best]])
