# src/roc_pr_thresholds.py
"""
Amaç (Tezde 4.8 ile bağlantı):
- Çok sınıflı (multiclass) bir modelin performansını sadece accuracy / confusion matrix ile bırakma.
- Modelin her sınıf için "olasılık" çıktısını kullanarak:
  1) One-vs-Rest ROC eğrileri ve ROC-AUC değerlerini üretmek
  2) One-vs-Rest Precision–Recall (PR) eğrileri ve Average Precision (AP) değerlerini üretmek
  3) Her sınıf için "eşik (threshold)" seçimi yapmak (2 farklı kriterle):
     - ROC için Youden’s J (TPR - FPR) maksimumu
     - PR için F1 skorunu maksimum yapan eşik

Çıktılar:
- data/work/logs/roc_ovr.png          -> ROC grafiği (OvR)
- data/work/logs/pr_ovr.png           -> PR grafiği (OvR)
- data/work/logs/thresholds_ovr.csv   -> Sınıf bazlı AUC/AP + seçilen eşikler tablosu
"""
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_curve, auc,
    precision_recall_curve, average_precision_score
)
from sklearn.preprocessing import label_binarize

from settings import TEST_DIR, IMG_SIZE, BATCH_SIZE, MODELS_DIR, LOGS_DIR


def _collect_y_true(test_ds):
    # test_ds label_mode="categorical" => y one-hot gelir
    y_true = []
    for _, y in test_ds:
        y_true.extend(np.argmax(y.numpy(), axis=1))
    return np.array(y_true, dtype=np.int64)


def _best_threshold_youden(fpr, tpr, thresholds):
    # Youden's J = TPR - FPR (ROC üzerinde)
    j = tpr - fpr
    k = int(np.argmax(j))
    return float(thresholds[k]), float(j[k])


def _best_threshold_f1(precision, recall, thresholds):
    # precision_recall_curve thresholds uzunluğu = len(precision)-1
    # f1'i thresholds indekslerine hizalamak için precision[1:], recall[1:] kullanılır
    p = precision[1:]
    r = recall[1:]
    denom = (p + r)
    f1 = np.where(denom > 0, 2 * p * r / denom, 0.0)
    k = int(np.argmax(f1))
    return float(thresholds[k]), float(f1[k])


def main():
    model_path = MODELS_DIR / "mnv2_final.keras"
    if not model_path.exists():
        raise FileNotFoundError(f"Model yok: {model_path}")

    model = tf.keras.models.load_model(str(model_path), compile=False)
    print("[MODEL] yüklendi:", model_path)

    test_ds = tf.keras.preprocessing.image_dataset_from_directory(
        TEST_DIR,
        label_mode="categorical",
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )
    class_names = test_ds.class_names
    num_classes = len(class_names)
    print("[INFO] class_names:", class_names)

    # Olasılık tahminleri (softmax)
    y_prob = model.predict(test_ds, verbose=0)  # (N, C)
    y_true = _collect_y_true(test_ds)           # (N,)
    y_true_oh = label_binarize(y_true, classes=list(range(num_classes)))  # (N, C)

    # ROC/PR hesapları
    roc_data = {}
    pr_data = {}

    # micro-average
    fpr_micro, tpr_micro, thr_micro = roc_curve(y_true_oh.ravel(), y_prob.ravel())
    auc_micro = auc(fpr_micro, tpr_micro)

    prec_micro, rec_micro, thrp_micro = precision_recall_curve(y_true_oh.ravel(), y_prob.ravel())
    ap_micro = average_precision_score(y_true_oh, y_prob, average="micro")

    # sınıf bazlı
    rows = []
    for i, name in enumerate(class_names):
        fpr, tpr, thr = roc_curve(y_true_oh[:, i], y_prob[:, i])
        a = auc(fpr, tpr)

        prec, rec, thrp = precision_recall_curve(y_true_oh[:, i], y_prob[:, i])
        ap = average_precision_score(y_true_oh[:, i], y_prob[:, i])

        # eşik seçimi
        thr_youden, j_best = _best_threshold_youden(fpr, tpr, thr)
        thr_f1, f1_best = _best_threshold_f1(prec, rec, thrp)

        roc_data[name] = (fpr, tpr, a)
        pr_data[name] = (rec, prec, ap)

        rows.append({
            "class": name,
            "roc_auc": float(a),
            "ap": float(ap),
            "thr_youden": thr_youden,
            "youden_j": j_best,
            "thr_f1": thr_f1,
            "f1_best": f1_best,
        })

    # ---- ROC plot (OvR) ----
    plt.figure(figsize=(8, 6))
    for name in class_names:
        fpr, tpr, a = roc_data[name]
        plt.plot(fpr, tpr, label=f"{name} (AUC={a:.3f})")

    plt.plot([0, 1], [0, 1], linestyle="--", label=f"chance")
    plt.plot(fpr_micro, tpr_micro, linestyle=":", linewidth=2, label=f"micro-avg (AUC={auc_micro:.3f})")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("One-vs-Rest ROC Curves")
    plt.legend()
    roc_path = LOGS_DIR / "roc_ovr.png"
    plt.tight_layout()
    plt.savefig(roc_path, dpi=200)
    plt.close()

    # ---- PR plot (OvR) ----
    plt.figure(figsize=(8, 6))
    for name in class_names:
        rec, prec, ap = pr_data[name]
        plt.plot(rec, prec, label=f"{name} (AP={ap:.3f})")

    plt.plot(rec_micro, prec_micro, linestyle=":", linewidth=2, label=f"micro-avg (AP={ap_micro:.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("One-vs-Rest Precision-Recall Curves")
    plt.legend()
    pr_path = LOGS_DIR / "pr_ovr.png"
    plt.tight_layout()
    plt.savefig(pr_path, dpi=200)
    plt.close()

    # ---- thresholds table ----
    import csv
    csv_path = LOGS_DIR / "thresholds_ovr.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)

    print("[OK] ROC kaydedildi:", roc_path)
    print("[OK] PR  kaydedildi:", pr_path)
    print("[OK] Threshold tablosu:", csv_path)


if __name__ == "__main__":
    main()
