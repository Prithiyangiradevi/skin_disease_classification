import os
import shutil
import random

SOURCE_DIR = "dataset"

TRAIN_DIR = "dataset_split/train"
TEST_DIR = "dataset_split/test"

TEST_RATIO = 0.2

random.seed(42)

classes = [
    "acne",
    "eksim",
    "herpes",
    "panu",
    "rosacea"
]

for cls in classes:

    source_class = os.path.join(SOURCE_DIR, cls)

    train_class = os.path.join(TRAIN_DIR, cls)
    test_class = os.path.join(TEST_DIR, cls)

    os.makedirs(train_class, exist_ok=True)
    os.makedirs(test_class, exist_ok=True)

    images = os.listdir(source_class)

    random.shuffle(images)

    split_index = int(len(images) * (1 - TEST_RATIO))

    train_images = images[:split_index]
    test_images = images[split_index:]

    for img in train_images:
        shutil.copy(
            os.path.join(source_class, img),
            os.path.join(train_class, img)
        )

    for img in test_images:
        shutil.copy(
            os.path.join(source_class, img),
            os.path.join(test_class, img)
        )

    print(
        f"{cls}: "
        f"{len(train_images)} train, "
        f"{len(test_images)} test"
    )

print("\nDataset Split Completed")