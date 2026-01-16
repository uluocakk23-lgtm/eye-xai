import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
from settings import TEST_DIR, IMG_SIZE, BATCH_SIZE, MODELS_DIR, LOGS_DIR

def save_cm_png(cm, class_names, out_path):
    plt.figure(figsize=(7, 6))
    plt.imshow(cm, interpolation="nearest")
    plt.title("Karışıklık Matrisi (Test)")
    plt.colorbar()
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45, ha="right")
    plt.yticks(tick_marks, class_names)

    # hücre değerleri
    thresh = cm.max() * 0.6 if cm.max() > 0 else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]),
                     ha="center", va="center",
                     color="white" if cm[i, j] > thresh else "black")

    plt.ylabel("Gerçek")
    plt.xlabel("Tahmin")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()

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

    pred_prob = model.predict(test_ds, verbose=0)
    y_pred = pred_prob.argmax(axis=1)

    y_true = []
    for _, y in test_ds:
        y_true.extend(np.argmax(y.numpy(), axis=1))
    y_true = np.array(y_true)

    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    print("\n=== Test Raporu ===")
    print(report)

    cm = confusion_matrix(y_true, y_pred)
    cm_path = LOGS_DIR / "confusion_matrix_test.png"
    save_cm_png(cm, class_names, cm_path)
    print("[CM] Kaydedildi:", cm_path)

    rep_path = LOGS_DIR / "classification_report_test.txt"
    rep_path.write_text(report, encoding="utf-8")
    print("[REPORT] Kaydedildi:", rep_path)

if __name__ == "__main__":
    main()
