from datetime import datetime, timedelta, timezone
import io
import json
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import firebase_admin
from firebase_admin import credentials, firestore
import numpy as np
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
ONNX_MODEL_PATH = BASE_DIR / "model_sampah.onnx"
H5_MODEL_PATH = BASE_DIR / "model_sampah.h5"
CLASS_NAMES_PATH = BASE_DIR / "class_names.json"
FIREBASE_KEY_PATH = BASE_DIR / "firebase_key.json"
STATIC_INDEX_PATH = BASE_DIR / "static" / "index.html"
COLLECTION_NAME = "riwayat_klasifikasi"
WITA = timezone(timedelta(hours=8))

WASTE_INFO = {
    "kaca": {
        "kategori": "Anorganik (Dapat Didaur Ulang)",
        "rekomendasi": (
            "Bilas sisa cairan, pisahkan tutup botol/logam, lalu bungkus aman "
            "dan serahkan ke bank sampah atau pengepul kaca daur ulang."
        ),
    },
    "kertas": {
        "kategori": "Anorganik (Dapat Didaur Ulang)",
        "rekomendasi": (
            "Pastikan kertas tetap kering dan bersih dari minyak/makanan, "
            "lipat rapi, lalu salurkan ke bank sampah atau daur ulang pulp."
        ),
    },
    "logam": {
        "kategori": "Anorganik (Dapat Didaur Ulang)",
        "rekomendasi": (
            "Bersihkan sisa makanan/minuman pada kaleng atau logam, pipihkan "
            "jika memungkinkan, dan setorkan ke bank sampah atau peleburan logam."
        ),
    },
    "organik": {
        "kategori": "Organik (Dapat Terurai)",
        "rekomendasi": (
            "Olah menjadi kompos, pupuk cair, eco-enzyme, atau masukkan ke "
            "lubang biopori/maggot BSF agar tidak mencemari TPA."
        ),
    },
    "plastik": {
        "kategori": "Anorganik (Dapat Didaur Ulang)",
        "rekomendasi": (
            "Cuci dan keringkan plastik, lepas label jika bisa, remukkan botol "
            "untuk hemat ruang, lalu serahkan ke bank sampah atau dropbox daur ulang."
        ),
    },
}


def init_firestore() -> Any:
    env_creds = os.environ.get("FIREBASE_CREDENTIALS_JSON", "").strip()
    if env_creds:
        cred = credentials.Certificate(json.loads(env_creds, strict=False))
    elif FIREBASE_KEY_PATH.exists():
        cred = credentials.Certificate(str(FIREBASE_KEY_PATH))
    else:
        raise RuntimeError(
            "Kredensial Firebase tidak ditemukan (FIREBASE_CREDENTIALS_JSON maupun firebase_key.json)."
        )

    if not firebase_admin._apps:
        firebase_admin.initialize_app(cred)
    return firestore.client()


app = FastAPI(
    title="Sistem Identifikasi dan Klasifikasi Sampah",
    description="API klasifikasi 5 jenis sampah berbasis MobileNetV2 & Firebase Firestore.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def load_predictor():
    if ONNX_MODEL_PATH.exists():
        import onnxruntime as ort

        session = ort.InferenceSession(
            str(ONNX_MODEL_PATH), providers=["CPUExecutionProvider"]
        )
        input_name = session.get_inputs()[0].name
        output_name = session.get_outputs()[0].name
        return lambda x: session.run([output_name], {input_name: x})[0][0]

    import tensorflow as tf

    keras_model = tf.keras.models.load_model(str(H5_MODEL_PATH), compile=False)
    return lambda x: keras_model.predict(x, verbose=0)[0]


predict_probs = load_predictor()
class_names: list[str] = json.loads(CLASS_NAMES_PATH.read_text(encoding="utf-8"))
db = init_firestore()


def preprocess_image(image_bytes: bytes) -> np.ndarray:
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            img.load()
            if img.mode != "RGB":
                img = img.convert("RGB")
            img = img.resize((224, 224))
            arr = np.asarray(img, dtype=np.float32) / 255.0
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"File gambar tidak valid: {exc}") from exc
    return np.expand_dims(arr, axis=0)


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/")
def serve_home() -> FileResponse:
    if not STATIC_INDEX_PATH.exists():
        raise HTTPException(status_code=404, detail="Halaman frontend tidak ditemukan.")
    return FileResponse(str(STATIC_INDEX_PATH))


@app.post("/predict")
async def predict_waste(file: UploadFile = File(...)) -> dict[str, Any]:
    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="File yang diunggah kosong.")

    input_tensor = preprocess_image(contents)
    probs = predict_probs(input_tensor)

    best_idx = int(np.argmax(probs))
    jenis_sampah = class_names[best_idx]
    confidence = round(float(probs[best_idx]) * 100.0, 2)
    info = WASTE_INFO.get(
        jenis_sampah,
        {
            "kategori": "Tidak Diketahui",
            "rekomendasi": "Kelola sesuai jenis material sampah.",
        },
    )
    probabilitas = {
        cls: round(float(probs[i]) * 100.0, 2) for i, cls in enumerate(class_names)
    }

    now_wita = datetime.now(WITA)
    waktu_str = now_wita.strftime("%Y-%m-%d %H:%M:%S WITA")

    doc_data = {
        "waktu": waktu_str,
        "created_at": now_wita.timestamp(),
        "jenis_sampah": jenis_sampah,
        "kategori": info["kategori"],
        "confidence": confidence,
        "rekomendasi": info["rekomendasi"],
        "probabilitas": probabilitas,
    }
    db.collection(COLLECTION_NAME).add(doc_data)

    return {
        "waktu": waktu_str,
        "jenis_sampah": jenis_sampah,
        "kategori": info["kategori"],
        "confidence": confidence,
        "rekomendasi": info["rekomendasi"],
        "probabilitas": probabilitas,
    }


@app.get("/stats")
def get_stats() -> dict[str, Any]:
    distribusi = {cls: 0 for cls in class_names}
    riwayat_terbaru: list[dict[str, Any]] = []
    total = 0

    docs = (
        db.collection(COLLECTION_NAME)
        .order_by("created_at", direction=firestore.Query.DESCENDING)
        .stream()
    )

    for doc in docs:
        data = doc.to_dict() or {}
        total += 1
        jenis = data.get("jenis_sampah")
        if jenis in distribusi:
            distribusi[jenis] += 1
        if len(riwayat_terbaru) < 20:
            riwayat_terbaru.append(
                {
                    "id": doc.id,
                    "waktu": data.get("waktu", "-"),
                    "jenis_sampah": jenis or "-",
                    "kategori": data.get("kategori", "-"),
                    "confidence": data.get("confidence", 0.0),
                    "rekomendasi": data.get("rekomendasi", "-"),
                }
            )

    return {
        "total_klasifikasi": total,
        "distribusi": distribusi,
        "riwayat_terbaru": riwayat_terbaru,
    }
