import os
import random
import shutil
import zipfile
from pathlib import Path
from PIL import Image

RAW_DIR = Path("raw_dataset")
EXTRACT_DIR = RAW_DIR / "_extracted"
TARGET_DIR = Path("dataset")
MAX_PER_CLASS = 400
SEED = 42

CLASS_MAPPING = {
    "kaca": "glass",
    "kertas": "paper",
    "logam": "metal",
    "organik": "organic",
    "plastik": "plastic",
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".gif"}


def find_zip_file() -> Path:
    zips = sorted(RAW_DIR.glob("*.zip"))
    if not zips:
        raise FileNotFoundError(f"Tidak ada file .zip di {RAW_DIR}")
    preferred = RAW_DIR / "New Trash Classfication Dataset.zip"
    return preferred if preferred.exists() else zips[0]


def extract_dataset(zip_path: Path) -> None:
    if EXTRACT_DIR.exists():
        shutil.rmtree(EXTRACT_DIR)
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Mengekstrak {zip_path} ke {EXTRACT_DIR}...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(EXTRACT_DIR)


def find_source_root() -> Path:
    expected_folders = set(CLASS_MAPPING.values())
    for root, dirs, _ in os.walk(EXTRACT_DIR):
        dir_set = {d.lower() for d in dirs}
        if expected_folders.issubset(dir_set):
            return Path(root)
    raise FileNotFoundError(
        f"Folder kelas {sorted(expected_folders)} tidak ditemukan di {EXTRACT_DIR}"
    )


def main() -> None:
    zip_path = find_zip_file()
    extract_dataset(zip_path)
    source_root = find_source_root()
    print(f"Root dataset sumber ditemukan: {source_root}")

    if TARGET_DIR.exists():
        shutil.rmtree(TARGET_DIR)
    TARGET_DIR.mkdir(parents=True, exist_ok=True)

    rng = random.Random(SEED)
    summary: dict[str, int] = {}
    skipped_corrupt = 0

    for target_cls, src_cls in CLASS_MAPPING.items():
        # Match source folder case-insensitively
        src_folder = next(
            p for p in source_root.iterdir()
            if p.is_dir() and p.name.lower() == src_cls
        )
        out_folder = TARGET_DIR / target_cls
        out_folder.mkdir(parents=True, exist_ok=True)

        candidates = sorted(
            p for p in src_folder.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        rng.shuffle(candidates)

        saved = 0
        for img_path in candidates:
            if saved >= MAX_PER_CLASS:
                break
            try:
                with Image.open(img_path) as img:
                    img.load()
                    if img.mode != "RGB":
                        img = img.convert("RGB")
                    out_file = out_folder / f"{target_cls}_{saved + 1:04d}.jpg"
                    img.save(out_file, format="JPEG", quality=95)
                saved += 1
            except Exception as exc:
                skipped_corrupt += 1
                print(f"[SKIP corrupt] {img_path}: {exc}")

        summary[target_cls] = saved

    print("\n=== Jumlah Gambar Final per Kelas ===")
    for cls_name, count in summary.items():
        print(f"- {cls_name:10s}: {count}")
    print(f"Total gambar valid : {sum(summary.values())}")
    print(f"File corrupt dilewati: {skipped_corrupt}")


if __name__ == "__main__":
    main()
