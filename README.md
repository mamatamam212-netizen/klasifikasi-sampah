# Sistem Identifikasi dan Klasifikasi Sampah

Aplikasi web *deep learning* untuk mengidentifikasi dan mengklasifikasikan 5 jenis sampah (**kaca**, **kertas**, **logam**, **organik**, dan **plastik**) menggunakan *Transfer Learning* **MobileNetV2**, backend **FastAPI**, database **Firebase Firestore**, serta antarmuka web responsif berbasis HTML/CSS/JavaScript + **Chart.js**.

## Sumber Dataset

- **Dataset**: [New Trash Classification Dataset](https://www.kaggle.com/datasets/glhdamar/new-trash-classfication-dataset) (`glhdamar/new-trash-classfication-dataset` di Kaggle)
- **Pemetaan Kelas (Maksimal 400 gambar/kelas, seed=42, RGB)**:
  - `kaca` ← `glass` (400 gambar)
  - `kertas` ← `paper` (400 gambar)
  - `logam` ← `metal` (400 gambar)
  - `organik` ← `organic` (400 gambar)
  - `plastik` ← `plastic` (400 gambar)
- Total dataset siap latih: **2.000 gambar** (80% training = 1.600 gambar, 20% validasi = 400 gambar).

## Arsitektur Sistem

1. **Model Klasifikasi (`train_model.py` -> `model_sampah.h5`)**:
   - *Base Model*: `MobileNetV2(weights="imagenet", include_top=False, trainable=False)` dengan input `224x224x3`.
   - *Classification Head*: `GlobalAveragePooling2D` → `Dense(128, relu)` → `Dropout(0.3)` → `Dense(5, softmax)`.
   - *Optimizer & Loss*: `Adam`, `categorical_crossentropy`, `EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)`.
   - Disimpan ringan tanpa optimizer (`include_optimizer=False`, ukuran ~9.76 MB) bersama daftar kelas pada `class_names.json`.
2. **Backend API (`main.py`)**:
   - Dibangun dengan **FastAPI** + **Uvicorn**.
   - Memuat `model_sampah.h5` (`compile=False`) dan `class_names.json`.
   - Kredensial Firebase dibaca dari environment variable `FIREBASE_CREDENTIALS_JSON` (untuk cloud/Docker) atau fallback ke file lokal `firebase_key.json`.
   - Menyimpan dan membaca riwayat prediksi pada koleksi Firestore `riwayat_klasifikasi`.
3. **Frontend Web (`static/index.html`)**:
   - Desain responsif untuk laptop maupun HP.
   - Mendukung unggah gambar (*drag & drop* / pilih file) dan tangkap foto langsung dari kamera HP (`capture="environment"`).
   - Menampilkan hasil jenis sampah, tingkat *confidence* (%), kategori (Organik/Anorganik), rekomendasi pengelolaan, grafik probabilitas 5 kelas, KPI ringkas, grafik distribusi **Chart.js**, dan tabel 20 riwayat terbaru.

## Cara Instalasi & Menjalankan Secara Lokal

1. **Buat dan aktifkan virtual environment**:
   ```bash
   python -m venv venv
   # Windows PowerShell:
   .\venv\Scripts\Activate.ps1
   # Linux/macOS:
   source venv/bin/activate
   ```
2. **Install dependensi**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Siapkan kredensial Firebase & dataset (opsional jika sudah ada `model_sampah.h5`)**:
   - Letakkan file service account Firestore sebagai `firebase_key.json` di root proyek.
   - Jika ingin melatih ulang model dari ZIP Kaggle di `raw_dataset/`:
     ```bash
     python prepare_dataset.py
     python train_model.py
     ```
4. **Jalankan server FastAPI**:
   ```bash
   uvicorn main:app --host 0.0.0.0 --port 8000 --reload
   ```
5. Buka `http://localhost:8000` di browser (atau `http://localhost:8000/docs` untuk Swagger UI).

## Daftar Endpoint API

| Method | Endpoint | Deskripsi |
| :--- | :--- | :--- |
| `GET` | `/` | Menyajikan halaman frontend web (`static/index.html`). |
| `POST` | `/predict` | Menerima file gambar (`multipart/form-data`, field `file`), melakukan preprocessing RGB `224x224` (`/255.0`), inferensi model, menyimpan hasil ke Firestore (`riwayat_klasifikasi`), dan mengembalikan JSON (`waktu`, `jenis_sampah`, `kategori`, `confidence`, `rekomendasi`, `probabilitas`). |
| `GET` | `/stats` | Mengembalikan total klasifikasi, distribusi per jenis sampah, dan maksimal 20 riwayat terbaru dari Firestore (terurut terbaru ke terlama). |
| `GET` | `/docs` | Dokumentasi interaktif OpenAPI / Swagger UI. |

## Cara Deploy ke Hugging Face Spaces (Docker)

Proyek ini sudah dilengkapi `Dockerfile` berbasis `python:3.11-slim` pada port `7860`.

1. Buat Space baru di Hugging Face dengan SDK **Docker** (blank).
2. Unggah atau hubungkan repositori GitHub ini ke Space tersebut.
3. Buka **Settings → Variables and secrets** pada Hugging Face Space Anda.
4. Tambahkan **New secret** dengan nama:
   - Name: `FIREBASE_CREDENTIALS_JSON`
   - Value: isi lengkap JSON dari file `firebase_key.json` Anda (satu blok JSON valid).
5. Space akan otomatis build image Docker dan menjalankan `uvicorn main:app --host 0.0.0.0 --port 7860`.

## Ringkasan Hasil Evaluasi Model

Berdasarkan `evaluasi_model.txt` pada **400 gambar validasi** (80 gambar per kelas, epoch terbaik 6 dari 9 melalui *EarlyStopping*):

- **Validation Accuracy**: **83.25%** (`0.8325`)
- **Macro Avg**: Precision `0.8371` | Recall `0.8325` | F1-Score `0.8340`
- **Weighted Avg**: Precision `0.8371` | Recall `0.8325` | F1-Score `0.8340`

| Kelas | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `kaca` | 0.7692 | 0.7500 | 0.7595 | 80 |
| `kertas` | 0.8987 | 0.8875 | 0.8931 | 80 |
| `logam` | 0.8333 | 0.8125 | 0.8228 | 80 |
| `organik` | 0.9733 | 0.9125 | 0.9419 | 80 |
| `plastik` | 0.7111 | 0.8000 | 0.7529 | 80 |

Visualisasi matriks kebingungan tersedia pada file [confusion_matrix.png](confusion_matrix.png).
