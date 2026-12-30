import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import onnxruntime as ort
from PIL import Image
import tensorflow as tf
import tf2onnx

BASE_DIR = Path(__file__).resolve().parent
H5_PATH = BASE_DIR / "model_sampah.h5"
ONNX_PATH = BASE_DIR / "model_sampah.onnx"
CLASS_NAMES_PATH = BASE_DIR / "class_names.json"
DATASET_DIR = BASE_DIR / "dataset"


def preprocess_image(img_path: Path) -> np.ndarray:
    with Image.open(img_path) as img:
        img.load()
        if img.mode != "RGB":
            img = img.convert("RGB")
        img = img.resize((224, 224))
        arr = np.asarray(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


def convert_model(keras_model: tf.keras.Model) -> None:
    spec = (tf.TensorSpec((None, 224, 224, 3), tf.float32, name="input"),)
    try:
        tf2onnx.convert.from_keras(
            keras_model,
            input_signature=spec,
            opset=13,
            output_path=str(ONNX_PATH),
        )
        print("Konversi berhasil via tf2onnx.convert.from_keras.")
    except Exception as exc:
        print(f"from_keras fallback ke SavedModel sementara ({exc})...")
        with tempfile.TemporaryDirectory() as tmp_dir:
            keras_model.export(tmp_dir)
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "tf2onnx.convert",
                    "--saved-model",
                    tmp_dir,
                    "--output",
                    str(ONNX_PATH),
                    "--opset",
                    "13",
                ],
                check=True,
            )
        print("Konversi berhasil via SavedModel sementara (otomatis dibersihkan).")


def verify_parity(keras_model: tf.keras.Model) -> None:
    session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    in_meta = session.get_inputs()[0]
    out_meta = session.get_outputs()[0]
    print(f"ONNX input : name={in_meta.name}, shape={in_meta.shape}, type={in_meta.type}")
    print(f"ONNX output: name={out_meta.name}, shape={out_meta.shape}, type={out_meta.type}")

    class_names = json.loads(CLASS_NAMES_PATH.read_text(encoding="utf-8"))
    max_diff = 0.0
    matches = 0

    print("\n=== Uji Parity 5 Kelas (.h5 vs .onnx) ===")
    for cls in class_names:
        sample = sorted((DATASET_DIR / cls).glob("*"))[0]
        x = preprocess_image(sample)
        h5_probs = keras_model.predict(x, verbose=0)[0]
        onnx_probs = session.run([out_meta.name], {in_meta.name: x})[0][0]

        h5_label = class_names[int(np.argmax(h5_probs))]
        onnx_label = class_names[int(np.argmax(onnx_probs))]
        diff = float(np.max(np.abs(h5_probs - onnx_probs)))
        max_diff = max(max_diff, diff)
        if h5_label == onnx_label:
            matches += 1
        print(
            f"- {cls:8s} ({sample.name}): H5={h5_label} ({h5_probs.max()*100:.2f}%) | "
            f"ONNX={onnx_label} ({onnx_probs.max()*100:.2f}%) | max_diff={diff:.2e}"
        )

    size_mb = ONNX_PATH.stat().st_size / (1024 * 1024)
    print(f"\nUkuran {ONNX_PATH.name}: {size_mb:.2f} MB")
    print(f"Kecocokan label: {matches}/{len(class_names)}, selisih maks: {max_diff:.2e}")
    if matches != len(class_names) or max_diff >= 1e-3:
        raise RuntimeError(f"Parity gagal: matches={matches}, max_diff={max_diff}")


def main() -> None:
    keras_model = tf.keras.models.load_model(str(H5_PATH), compile=False)
    convert_model(keras_model)
    verify_parity(keras_model)


if __name__ == "__main__":
    main()
