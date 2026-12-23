# Klasifikasi Gambar Buah dengan CNN (Fruits 360)

Proyek ini membangun model Convolutional Neural Network (CNN) dengan TensorFlow/Keras untuk mengklasifikasikan gambar buah dan sayur dari dataset Fruits 360. Model dilatih pada 20 kelas dan mencapai akurasi 100% pada test set. Model hasil training disimpan dalam format Keras, SavedModel, TensorFlow Lite, dan TensorFlow.js.

## Struktur Repository

```
.
├── Klasifikasi_Gambar.ipynb   # Notebook utama: data, training, evaluasi, konversi, inference
├── model.keras                # Model dalam format Keras
├── saved_model_fruits/        # Model dalam format TensorFlow SavedModel
├── fruits_model.tflite        # Model dalam format TensorFlow Lite
├── tfjs_model/                # Model dalam format TensorFlow.js (graph model)
└── requirements.txt           # Daftar package hasil pip freeze dari Google Colab
```

## Dataset

- Sumber: [Fruits 360](https://www.kaggle.com/datasets/moltean/fruits) (`moltean/fruits`), diunduh dengan `kagglehub`
- Varian yang dipakai: `fruits-360_100x100`, gambar 100 x 100 piksel dengan latar belakang putih
- Dari seluruh kelas yang tersedia, notebook memilih **20 kelas secara acak**

Kelas yang terpilih pada run yang tersimpan di notebook:

| | | | |
|---|---|---|---|
| Apple 11 | Apple 22 | Apple Golden 3 | Apple Red 2 |
| Banana Lady Finger 1 | Cabbage white 1 | Cherry Wax Red 2 | Cocos 1 |
| Cucumber 8 | Huckleberry 1 | Kaki 1 | Limes 1 |
| Mango Red 1 | Nectarine Flat 2 | Peach 2 | Peach 6 |
| Pear 8 | Pepper 2 | Pepper Red 1 | Salak 1 |

Jumlah data:

| Subset | Jumlah gambar |
|---|---|
| Training | 8.390 |
| Validation (20% dari folder Training) | 2.091 |
| Test | 3.493 |
| **Total** | **13.974** |

## Preprocessing dan Augmentasi

Data dimuat dengan `ImageDataGenerator`:

- Normalisasi piksel ke rentang 0 sampai 1 (`rescale=1./255`)
- Augmentasi pada data training: `rotation_range=10`, `zoom_range=0.1`, `horizontal_flip=True`
- `validation_split=0.2` untuk membentuk data validasi
- Data test hanya dinormalisasi, tanpa augmentasi

## Arsitektur Model

Model dibangun dengan `Sequential` API:

| Layer | Output Shape | Parameter |
|---|---|---|
| Conv2D (32, 3x3, ReLU) | (98, 98, 32) | 896 |
| BatchNormalization | (98, 98, 32) | 128 |
| MaxPooling2D (2x2) | (49, 49, 32) | 0 |
| Conv2D (64, 3x3, ReLU) | (47, 47, 64) | 18.496 |
| BatchNormalization | (47, 47, 64) | 256 |
| MaxPooling2D (2x2) | (23, 23, 64) | 0 |
| Conv2D (128, 3x3, ReLU) | (21, 21, 128) | 73.856 |
| MaxPooling2D (2x2) | (10, 10, 128) | 0 |
| Flatten | (12800) | 0 |
| Dense (256, ReLU) | (256) | 3.277.056 |
| Dropout (0.5) | (256) | 0 |
| Dense (20, Softmax) | (20) | 5.140 |

Total parameter: 3.375.828 (12,88 MB).

Konfigurasi training:

- Optimizer: Adam
- Loss: Categorical Crossentropy
- Metric: Accuracy
- Batch size: 32
- Epoch maksimum: 30

## Callback

| Callback | Konfigurasi |
|---|---|
| `EarlyStopping` | `monitor='val_accuracy'`, `patience=5`, `restore_best_weights=True` |
| `ModelCheckpoint` | Menyimpan model terbaik ke `best_model.keras` berdasarkan `val_accuracy` |
| `ReduceLROnPlateau` | `monitor='val_loss'`, `factor=0.3`, `patience=3` |

## Hasil

Training berhenti otomatis pada epoch 11 karena `EarlyStopping`. Bobot terbaik dari epoch 6 dikembalikan.

| Metrik | Nilai |
|---|---|
| Validation accuracy terbaik (epoch 6) | 99,90% |
| Training accuracy (epoch 6) | 97,85% |
| Test accuracy | 100% |
| Test loss | 0,00095 |

Classification report pada test set menunjukkan precision, recall, dan f1-score 1,00 untuk ke-20 kelas. Notebook juga menampilkan grafik accuracy dan loss per epoch untuk data training dan validasi.

## Format Model

| Format | Lokasi | Kegunaan |
|---|---|---|
| Keras | `model.keras` | Melanjutkan training atau inference dengan Keras |
| SavedModel | `saved_model_fruits/` | Serving dengan TensorFlow dan sumber konversi ke TF-Lite dan TFJS |
| TensorFlow Lite | `fruits_model.tflite` | Deployment di perangkat mobile atau embedded |
| TensorFlow.js | `tfjs_model/` | Inference di browser atau Node.js |

Input semua model berbentuk `(None, 100, 100, 3)` bertipe float32 dengan nilai piksel 0 sampai 1. Output berupa probabilitas untuk 20 kelas, dengan urutan kelas sesuai urutan alfabetis nama folder (sama dengan tabel kelas di atas).

## Inference

Contoh inference dengan model `model.keras`:

```python
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image

model = tf.keras.models.load_model("model.keras")

img = image.load_img("path/ke/gambar.jpg", target_size=(100, 100))
x = np.expand_dims(image.img_to_array(img) / 255.0, axis=0)

pred = model.predict(x)
print("Indeks kelas:", np.argmax(pred), "Confidence:", np.max(pred))
```

Hasil inference pada salah satu gambar test di notebook:

```
Prediksi: Apple 11
Confidence: 1.00
```

## Menjalankan Proyek

1. Buka `Klasifikasi_Gambar.ipynb` di Google Colab.
2. Aktifkan GPU melalui **Runtime > Change runtime type > T4 GPU**.
3. Jalankan seluruh cell secara berurutan. Notebook akan menginstal `kagglehub` dan `tensorflowjs`, mengunduh dataset, melatih model, lalu mengekspor model ke semua format.

Lingkungan yang dipakai saat pengembangan:

| Package | Versi |
|---|---|
| Python | 3.12 |
| TensorFlow | 2.19.0 |
| Keras | 3.10.0 |
| TensorFlow.js | 4.22.0 |
| kagglehub | 0.3.13 |
| NumPy | 2.0.2 |
| scikit-learn | 1.6.1 |
| Matplotlib | 3.10.0 |

`requirements.txt` berisi seluruh package environment Google Colab. Untuk menjalankan secara lokal, cukup instal package di tabel di atas.

## Catatan

- Kelas dipilih dengan `random.sample` tanpa seed, sehingga setiap run bisa menghasilkan 20 kelas yang berbeda. Model yang tersimpan di repository dilatih pada 20 kelas di tabel di atas. Tambahkan `random.seed(...)` sebelum pemilihan kelas bila hasil perlu direproduksi.
- Data validasi dibuat dari generator yang sama dengan data training, sehingga augmentasi juga diterapkan pada data validasi.
- Akurasi setinggi ini wajar untuk Fruits 360 karena gambarnya seragam: latar belakang putih, objek di tengah, dan resolusi konsisten. Performa pada foto dunia nyata dengan latar belakang beragam kemungkinan jauh lebih rendah.
