import os

dataset_path = "dataset"   # change if needed

total_images = 0

for folder in os.listdir(dataset_path):

    folder_path = os.path.join(dataset_path, folder)

    if os.path.isdir(folder_path):

        count = len([
            file for file in os.listdir(folder_path)
            if file.lower().endswith(
                ('.jpg', '.jpeg', '.png', '.bmp')
            )
        ])

        print(f"{folder}: {count} images")

        total_images += count

print("\nTotal Images:", total_images)