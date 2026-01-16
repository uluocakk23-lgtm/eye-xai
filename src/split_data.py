"""
split_data.py

Amaç:
- Ham veri setini (data/raw) train/val/test olarak bölmek
- Bölme oranı: %70 / %15 / %15
- Dosya isim çakışmalarını önlemek için kopyalarken hash prefix eklemek

Tez bağlantısı:
- 3.1 Kullanılan Veri Seti: split stratejisi
- 3.1 Veri çeşitliliği + genellenebilirlik için test seti ayrımı
"""

import shutil
import random
import hashlib
from pathlib import Path
from tqdm import tqdm

from settings import DATA_DIR, TRAIN_DIR, VAL_DIR, TEST_DIR, CANONICAL_NAMES, SEED

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def safe_name(src: Path) -> str:
    """
    Aynı isimli dosyalar overwrite etmesin diye hash prefix eklenir.
    Bu sayede farklı klasörlerden gelen aynı isimli görüntüler çakışmaz.
    """
    h = hashlib.sha1(str(src).encode("utf-8")).hexdigest()[:10]
    return f"{h}_{src.name}"


def reset_splits():
    """
    Eski split klasörlerini temizler.
    Not: Bu işlem train/val/test klasörlerini sıfırlar.
    """
    for d in [TRAIN_DIR, VAL_DIR, TEST_DIR]:
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True, exist_ok=True)


def gather_images(cls_path: Path):
    """
    Bir sınıf klasöründe (ör. Cataract/) tüm alt dizinleri tarayıp görselleri toplar.
    """
    return [
        p for p in cls_path.rglob("*")
        if p.is_file() and p.suffix.lower() in IMG_EXTS
    ]


def main():
    random.seed(SEED)

    if not DATA_DIR.exists():
        raise FileNotFoundError(f"DATA_DIR yok: {DATA_DIR}")

    raw_classes = [p for p in DATA_DIR.iterdir() if p.is_dir()]
    if not raw_classes:
        raise RuntimeError(f"DATA_DIR altında sınıf klasörü bulunamadı: {DATA_DIR}")

    reset_splits()

    print(f"[SPLIT] Kaynak: {DATA_DIR}")
    print(f"[SPLIT] Hedef : {TRAIN_DIR.parent}  (train/val/test)")

    for cls_path in raw_classes:
        raw_name = cls_path.name.strip()
        canon = CANONICAL_NAMES.get(raw_name, raw_name.lower().replace(" ", "_"))

        imgs = gather_images(cls_path)
        if not imgs:
            print(f"[WARN] Sınıfta görsel yok: {raw_name}")
            continue

        # sınıf içindeki örnekleri karıştır
        random.shuffle(imgs)

        n = len(imgs)
        n_train = int(0.70 * n)
        n_val   = int(0.15 * n)

        splits = {
            "train": imgs[:n_train],
            "val":   imgs[n_train:n_train + n_val],
            "test":  imgs[n_train + n_val:],
        }

        for split, paths in splits.items():
            out_dir = (TRAIN_DIR if split == "train" else VAL_DIR if split == "val" else TEST_DIR) / canon
            out_dir.mkdir(parents=True, exist_ok=True)

            for src in tqdm(paths, desc=f"{canon}:{split}", leave=False):
                dst = out_dir / safe_name(src)
                shutil.copy2(src, dst)

    print("[OK] Split tamamlandı.")
    print(f"[OK] Train: {TRAIN_DIR} | Val: {VAL_DIR} | Test: {TEST_DIR}")


if __name__ == "__main__":
    main()
