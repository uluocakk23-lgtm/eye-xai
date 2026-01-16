"""
plot_history.py

Amaç:
- Eğitim sürecinde train/val accuracy ve loss eğrilerini üretmek
- Tezde "eğitim dinamiklerini" görsel olarak göstermek

Girdi:
- data/work/logs/train_history.json

Çıktı:
- data/work/logs/curve_accuracy.png
- data/work/logs/curve_loss.png
"""

import json
import matplotlib.pyplot as plt
from settings import LOGS_DIR


def _get(hist: dict, key: str):
    """
    Bazı eğitim loglarında anahtar isimleri farklı olabilir (acc vs accuracy).
    Bu fonksiyon küçük uyumluluk sağlar.
    """
    if key in hist:
        return hist[key]
    alt = {"accuracy": ["acc"], "val_accuracy": ["val_acc"]}.get(key, [])
    for k in alt:
        if k in hist:
            return hist[k]
    return None


def main():
    json_path = LOGS_DIR / "train_history.json"
    if not json_path.exists():
        raise FileNotFoundError(f"History yok: {json_path}")

    obj = json.loads(json_path.read_text(encoding="utf-8"))
    s1 = obj.get("stage1", {})
    s2 = obj.get("stage2", {})
    cut = int(obj.get("stage1_epochs", 0))

    acc  = (_get(s1, "accuracy") or []) + (_get(s2, "accuracy") or [])
    vacc = (_get(s1, "val_accuracy") or []) + (_get(s2, "val_accuracy") or [])
    loss = (s1.get("loss") or []) + (s2.get("loss") or [])
    vloss= (s1.get("val_loss") or []) + (s2.get("val_loss") or [])

    epochs = list(range(1, len(acc) + 1))

    plt.figure()
    plt.plot(epochs, acc, label="train_accuracy")
    plt.plot(epochs, vacc, label="val_accuracy")
    if cut > 0:
        plt.axvline(cut + 0.5, linestyle="--", label="stage1->stage2")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training vs Validation Accuracy")
    plt.legend()
    p1 = LOGS_DIR / "curve_accuracy.png"
    plt.tight_layout()
    plt.savefig(p1, dpi=200)
    plt.close()

    plt.figure()
    plt.plot(epochs, loss, label="train_loss")
    plt.plot(epochs, vloss, label="val_loss")
    if cut > 0:
        plt.axvline(cut + 0.5, linestyle="--", label="stage1->stage2")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training vs Validation Loss")
    plt.legend()
    p2 = LOGS_DIR / "curve_loss.png"
    plt.tight_layout()
    plt.savefig(p2, dpi=200)
    plt.close()

    print("[OK] Kaydedildi:", p1, p2)


if __name__ == "__main__":
    main()
