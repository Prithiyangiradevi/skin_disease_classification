import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import torch
import torch.nn as nn
from torchvision import models, transforms

# Disease classes
classes = [
    "acne",
    "eksim",
    "herpes",
    "panu",
    "rosacea"
]

# Load model
model = models.resnet18(weights=None)

model.fc = nn.Linear(
    model.fc.in_features,
    len(classes)
)

model.load_state_dict(
    torch.load(
        "old_model.pth",
        map_location=torch.device("cpu")
    )
)

model.eval()

# Image transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# Predict function
def predict_image(image_path):

    img = Image.open(image_path).convert("RGB")

    tensor = transform(img).unsqueeze(0)

    with torch.no_grad():

        output = model(tensor)

        probs = torch.softmax(output, dim=1)

        confidence, pred = torch.max(probs, 1)

    disease = classes[pred.item()]
    confidence = confidence.item() * 100

    return disease, confidence

# Upload image
def upload_image():

    file_path = filedialog.askopenfilename(
        filetypes=[
            ("Image Files", "*.jpg *.jpeg *.png")
        ]
    )

    if not file_path:
        return

    img = Image.open(file_path)

    img.thumbnail((300, 300))

    photo = ImageTk.PhotoImage(img)

    image_label.config(image=photo)
    image_label.image = photo

    disease, confidence = predict_image(file_path)

    result_label.config(
        text=f"Disease: {disease}\nConfidence: {confidence:.2f}%"
    )

# GUI
root = tk.Tk()
root.title("Skin Disease Detection")
root.geometry("700x600")

title = tk.Label(
    root,
    text="Skin Disease Detection System",
    font=("Arial", 18, "bold")
)
title.pack(pady=10)

image_label = tk.Label(root)
image_label.pack(pady=10)

btn = tk.Button(
    root,
    text="Upload Skin Image",
    font=("Arial", 14),
    command=upload_image
)
btn.pack(pady=10)

result_label = tk.Label(
    root,
    text="Upload an image",
    font=("Arial", 14)
)
result_label.pack(pady=20)

root.mainloop()