import torch
from torchvision import models, transforms
from PIL import Image
import torch.nn as nn

classes = [
    "acne",
    "eksim",
    "herpes",
    "panu",
    "rosacea"
]

model = models.resnet18()

model.fc = nn.Linear(
    model.fc.in_features,
    5
)

model.load_state_dict(
    torch.load("old_model.pth")
)

model.eval()

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

img = Image.open("test.jpg").convert("RGB")

img = transform(img).unsqueeze(0)

with torch.no_grad():

    output = model(img)

    probs = torch.softmax(output, dim=1)

    confidence, pred = torch.max(probs, 1)

print(
    classes[pred.item()],
    confidence.item()*100
)