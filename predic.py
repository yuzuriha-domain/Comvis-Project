import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
import json

IMG_SIZE = 224

with open("hewan.json", "r", encoding="utf-8") as f:
    print(f.read())

# Manggil model
model = tf.keras.models.load_model("model_mobilenetv2_3class.keras")


with open("hewan.json", "r", encoding="utf-8") as f:
    data = json.load(f)

# mengurutkan sesuai dari json aja
class_names = ['cat', 'cow', 'dog']

# mengambil gambar, inget untuk mengubah nama gambar ketika ingin test
img_path = "test/tupai.jpg"
img = image.load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)
img_array = img_array / 255.0

# Prediksi hasil test
prediction = model.predict(img_array)
class_index = np.argmax(prediction)
confidence = np.max(prediction)

label = class_names[class_index]

print("\n=== HASIL DETEKSI ===")
print("Hewan:", label)
print("Confidence:", round(confidence * 100, 2), "%")
print("Nama Latin:", data[label]["nama_latin"])
print("Deskripsi:", data[label]["deskripsi"])
print("Habitat:", data[label]["habitat"])
print("Makanan:", data[label]["makanan"])
