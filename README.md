# Skin Disease Classification System

A deep learning desktop application that classifies skin images into five categories using a fine-tuned **ResNet18** model (transfer learning) built with PyTorch, with a simple **Tkinter** interface.

> **Disclaimer:** This is a student learning project. It is not a medical tool and must not be used for diagnosis. Please consult a qualified doctor for any skin condition.

## Features
- Classifies skin images into 5 classes: **Acne, Eczema (eksim), Herpes, Panu, Rosacea**
- Transfer learning with a pretrained ResNet18 (ImageNet weights)
- Data augmentation (random horizontal flip, random rotation)
- 80/20 train–validation split
- Tkinter desktop app: upload an image and view the predicted condition with a confidence score
- `predict.py` for quick predictions from the terminal

## Technologies Used
- Python
- PyTorch and Torchvision
- ResNet18 (CNN, transfer learning)
- Tkinter
- Pillow

## Project Structure
```
├── train.py        # Trains the model and saves the weights   [use your training file name]
├── app.py          # Tkinter GUI application
├── predict.py      # Terminal-based prediction
├── old_model.pth   # Trained model weights (if included)
└── dataset/        # Training images (not included)
    ├── acne/
    ├── eksim/
    ├── herpes/
    ├── panu/
    └── rosacea/
```

## How It Works
1. Images are resized to 224×224, augmented and converted to tensors.
2. A pretrained ResNet18 is loaded and its final layer is replaced with a 5-class layer.
3. The model is trained with CrossEntropyLoss and the Adam optimizer (learning rate 0.001) for 10 epochs.
4. The trained weights are saved as a `.pth` file.
5. The app loads the weights, preprocesses the uploaded image, and shows the predicted class with a softmax confidence score.

## Requirements
- Python 3
- torch
- torchvision
- pillow

## How to Run
1. Install the packages:
   ```
   pip install torch torchvision pillow
   ```
2. Place your images in the `dataset/` folder, one sub-folder per class.
3. Train the model:
   ```
   python train.py
   ```
4. Make sure the saved weights file name matches the one loaded in `app.py` and `predict.py`.
5. Start the app:
   ```
   python app.py
   ```

## Results
[Add your validation accuracy here once you have measured it, for example: "Validation accuracy: XX% on N images". Remove this section if you don't have a number.]

## Limitations
- Trained on a small dataset, so predictions can be wrong.
- Covers only five conditions.
- Not clinically validated.

## Author
Prithiyangira Devi B
[LinkedIn link] | prithisai18@gmail.com
