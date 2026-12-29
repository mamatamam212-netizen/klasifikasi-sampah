import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

DATASET_DIR = Path("dataset")
MODEL_PATH = Path("model_sampah.h5")
CLASS_NAMES_PATH = Path("class_names.json")
EVAL_PATH = Path("evaluasi_model.txt")
CM_PATH = Path("confusion_matrix.png")

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 12
SEED = 42


def main() -> None:
    tf.keras.utils.set_random_seed(SEED)

    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=20,
        width_shift_range=0.15,
        height_shift_range=0.15,
        horizontal_flip=True,
        zoom_range=0.15,
        validation_split=0.2,
    )
    val_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        validation_split=0.2,
    )

    train_gen = train_datagen.flow_from_directory(
        DATASET_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="training",
        shuffle=True,
        seed=SEED,
    )
    val_gen = val_datagen.flow_from_directory(
        DATASET_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="validation",
        shuffle=False,
        seed=SEED,
    )

    class_names = [
        name for name, _ in sorted(train_gen.class_indices.items(), key=lambda x: x[1])
    ]
    CLASS_NAMES_PATH.write_text(json.dumps(class_names, indent=2), encoding="utf-8")
    print(f"Urutan kelas disimpan ke {CLASS_NAMES_PATH}: {class_names}")

    base_model = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
    )
    base_model.trainable = False

    x = GlobalAveragePooling2D()(base_model.output)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.3)(x)
    outputs = Dense(len(class_names), activation="softmax")(x)
    model = Model(inputs=base_model.input, outputs=outputs)

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
        verbose=1,
    )

    history = model.fit(
        train_gen,
        epochs=EPOCHS,
        validation_data=val_gen,
        callbacks=[early_stop],
        verbose=1,
    )

    model.save(MODEL_PATH, include_optimizer=False)
    print(f"Model disimpan ke {MODEL_PATH} ({MODEL_PATH.stat().st_size / (1024 * 1024):.2f} MB)")

    val_gen.reset()
    y_probs = model.predict(val_gen, verbose=1)
    y_pred = np.argmax(y_probs, axis=1)
    y_true = val_gen.classes

    acc = accuracy_score(y_true, y_pred)
    report = classification_report(
        y_true, y_pred, target_names=class_names, digits=4
    )

    best_epoch = int(np.argmin(history.history["val_loss"])) + 1
    eval_text = (
        f"Evaluasi Model Klasifikasi Sampah (MobileNetV2)\n"
        f"================================================\n"
        f"Jumlah data train     : {train_gen.samples}\n"
        f"Jumlah data validasi  : {val_gen.samples}\n"
        f"Epoch terbaik         : {best_epoch} / {len(history.history['loss'])}\n"
        f"Validation Accuracy   : {acc:.4f} ({acc * 100:.2f}%)\n\n"
        f"Classification Report:\n"
        f"{report}\n"
    )
    print(eval_text)
    EVAL_PATH.write_text(eval_text, encoding="utf-8")

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.title("Confusion Matrix - Klasifikasi Sampah (MobileNetV2)")
    plt.xlabel("Prediksi")
    plt.ylabel("Aktual")
    plt.tight_layout()
    plt.savefig(CM_PATH, dpi=150)
    plt.close()
    print(f"Confusion matrix disimpan ke {CM_PATH}")


if __name__ == "__main__":
    main()
