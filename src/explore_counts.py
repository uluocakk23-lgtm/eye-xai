"""
explore_counts.py

Amaç:
- Train/Val/Test splitlerinden sonra sınıf başına kaç örnek olduğunu kontrol etmek
- Tezde veri seti dağılımını raporlamak için çıktı üretmek

Tez bağlantısı:
- 3.1 Veri seti dağılımı (sınıf dengesizliği gözlemi)
"""

from settings import TRAIN_DIR, VAL_DIR, TEST_DIR


def count_split(split_dir):
    """
    Verilen split dizininde (train/val/test) sınıf bazında dosya sayılarını döndürür.
    """
    cnt = {}
    for cls_dir in split_dir.iterdir():
        if cls_dir.is_dir():
            cnt[cls_dir.name] = len([p for p in cls_dir.iterdir() if p.is_file()])
    return cnt


def main():
    print("train ->", count_split(TRAIN_DIR))
    print("val   ->", count_split(VAL_DIR))
    print("test  ->", count_split(TEST_DIR))


if __name__ == "__main__":
    main()
