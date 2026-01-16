"""
baseline_rf.py

Amaç:
- Derin öğrenmeye geçmeden önce "klasik ML baseline" kurmak
- Baseline; çalışmanın değerini gösterir: DL gerçekten fark yaratıyor mu?

Yaklaşım:
- Görüntülerden basit ama anlamlı el yapımı özellikler çıkarılır:
  1) Renk histogramı (RGB, her kanal 32 bin)
  2) Kenar yoğunluğu (Canny)
  3) Bulanıklık (Laplacian variance)
- Bu özellikler RandomForest ile sınıflandırılır.

Tez bağlantısı:
- 3.2 Ön işleme (RF için feature extraction)
- 3.6 Performans ölçütleri (classification report + confusion matrix)
"""

import time
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from settings import TRAIN_DIR, VAL_DIR, TEST_DIR, SEED, LOGS_DIR


def extract_features(img_path, resize=(224, 224)):
    """
    Tek bir görüntüden özellik vektörü üretir.

    Neden bu özellikler?
    - Renk histogramı: fundus görüntülerinde renk/aydınlatma farkları sınıf ayırımı sağlayabilir.
    - Kenar yoğunluğu: damar/kenar yapıları veya lezyon konturları bazı sınıflarda farklılaşır.
    - Laplacian variance: blur/odak kaybı ölçümü; veri kalitesi sınıflandırmayı etkiler.

    Çıktı:
    - (32*3 + 2) = 98 boyutlu bir vektör (3 kanal histogram + 2 skaler)
    """
    img = cv2.imread(str(img_path))
    if img is None:
        return None

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, resize)

    feats = []

    # 1) Renk histogramı (her kanal 32 bin)
    for ch in range(3):
        hist = cv2.calcHist([img], [ch], None, [32], [0, 256]).flatten()
        hist = hist / (np.sum(hist) + 1e-6)  # normalize
        feats.append(hist)

    # 2) Kenar yoğunluğu
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 100, 200)
    edge_density = edges.mean()

    # 3) Bulanıklık (Laplacian variance)
    lapvar = cv2.Laplacian(gray, cv2.CV_64F).var()

    feats = np.concatenate(feats + [np.array([edge_density, lapvar])])
    return feats


def load_split(split_dir, split_name: str):
    """
    Split klasörünü okuyup X (özellikler) ve y (etiketler) üretir.
    """
    class_dirs = [d for d in split_dir.iterdir() if d.is_dir()]
    X, y = [], []

    print(f"\n[LOAD] '{split_name}' seti yükleniyor → {split_dir}")
    for cls_dir in tqdm(class_dirs, desc=f"  Sınıflar ({split_name})", unit="class"):
        label = cls_dir.name
        img_files = list(cls_dir.glob("*.*"))

        for img_path in tqdm(img_files, desc=f"    {label}", unit="img", leave=False):
            f = extract_features(img_path)
            if f is not None:
                X.append(f)
                y.append(label)

    X = np.array(X)
    y = np.array(y)

    vc = pd.Series(y).value_counts().sort_index()
    print(f"[LOAD] '{split_name}' şekli: {X.shape}  •  Sınıf dağılımı:")
    for cls, cnt in vc.items():
        print(f"  - {cls:<22} {cnt:>5}")

    return X, y


def banner(msg, char="="):
    line = char * (len(msg) + 8)
    print(f"\n{line}\n=== {msg} ===\n{line}")


def main():
    banner("BASELINE RF • ÇALIŞTIRILIYOR")

    t0 = time.perf_counter()
    X_train, y_train = load_split(TRAIN_DIR, "train")
    X_val, y_val     = load_split(VAL_DIR, "val")
    X_test, y_test   = load_split(TEST_DIR, "test")
    t_load = time.perf_counter() - t0

    print("\n[INFO] Shapes:", X_train.shape, X_val.shape, X_test.shape)

    # Model kurulumu
    print("\n[MODEL] RandomForest ayarları:")
    print("  - n_estimators=400")
    print("  - max_depth=None")
    print(f"  - random_state={SEED}")
    print("  - n_jobs=-1")

    rf = make_pipeline(
        # RF ölçekten çok etkilenmez ama standart bir pipeline düzeni için bırakıldı.
        StandardScaler(with_mean=False),
        RandomForestClassifier(
            n_estimators=400,
            max_depth=None,
            random_state=SEED,
            n_jobs=-1
        )
    )

    banner("EĞİTİM BAŞLADI", char="-")
    t1 = time.perf_counter()
    rf.fit(np.vstack([X_train, X_val]), np.hstack([y_train, y_val]))
    t_train = time.perf_counter() - t1
    print("[OK] Eğitim tamamlandı.")

    banner("TEST EDİLİYOR", char="-")
    t2 = time.perf_counter()
    pred = rf.predict(X_test)
    t_test = time.perf_counter() - t2

    acc = accuracy_score(y_test, pred)
    report = classification_report(y_test, pred, digits=4)
    cm = confusion_matrix(y_test, pred)

    print(f"[METRİK] Test Accuracy: {acc:.4f}")
    print("\n=== RandomForest Test Raporu ===")
    print(report)
    print("Confusion Matrix:\n", cm)

    # Tez/GitHub için raporu dosyaya da yazmak mantıklı (kanıt/izlenebilirlik)
    out_txt = LOGS_DIR / "baseline_rf_report.txt"
    out_txt.write_text(
        f"Accuracy: {acc:.4f}\n\n{report}\n\nConfusion Matrix:\n{cm}\n",
        encoding="utf-8"
    )
    print("[SAVE] Baseline raporu kaydedildi:", out_txt)

    banner("ÖZET", char="*")
    print(f"[SÜRE] Yükleme: {t_load:.2f} sn | Eğitim: {t_train:.2f} sn | Test: {t_test:.2f} sn")
    print(f"[DURUM] Toplam örnek: {len(y_train)+len(y_val)+len(y_test)}")
    print(f"[DURUM] Sınıf sayısı: {len(np.unique(np.hstack([y_train, y_val, y_test])))}")


if __name__ == "__main__":
    main()
