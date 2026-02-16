from PIL import Image
import os

dataset_path = "dataset"

for root, dirs, files in os.walk(dataset_path):
    for file in files:
        file_path = os.path.join(root, file)
        try:
            img = Image.open(file_path)
            img.verify()  # cek validitas
        except Exception as e:
            print("File bermasalah:", file_path)
            print("Error:", str(e))
            os.remove(file_path)
