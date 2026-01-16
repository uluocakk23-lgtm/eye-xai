"""
train_mobilenetv2.py

Amaç:
- Fundus görüntülerinde 4 sınıflı hastalık sınıflandırması yapmak
- Transfer öğrenme (ImageNet pretrained MobileNetV2) kullanarak hızlı ve stabil eğitim sağlamak
- 2 aşamalı eğitim:
  Stage 1: backbone frozen (feature extractor)
  Stage 2: fine-tuning (son N katman açılır, düşük LR)

Performans için yapılanlar (koda birebir):
- Data augmentation: RandomFlip/Rotation/Zoom (+ opsiyonel Contrast)
- Normalization: MobileNetV2 preprocess eşdeğeri Rescaling (x/127.5 - 1) model içinde
- Class imbalance: class_weight
- Regularization: dropout + label smoothing
- Training control: EarlyStopping + ReduceLROnPlateau + ModelCheckpoint
- Logging: CSVLogger + tee_stdout ile txt log

Tez bağlantısı:
- 3.3 augmentation
- 3.4 mimari
- 3.5 transfer learning & fine-tuning
"""

import os
import json
import random
import numpy as np
import tensorflow as tf
from pathlib import Path

from settings import (
    TRAIN_DIR, VAL_DIR, TEST_DIR,
    IMG_SIZE, BATCH_SIZE, SEED,
    MODELS_DIR, LOGS_DIR
)
from utils_logging import tee_stdout


def set_seeds():
    """
    Deney tekrarlanabilirliği için tüm kaynaklarda seed sabitlenir.
    Not: GPU determinism her ortamda %100 garanti değildir.
    """
    os.environ["PYTHONHASHSEED"] = str(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    tf.random.set_seed(SEED)

    # Bazı sürümlerde deterministik opsiyon var.
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass


def class_counts_from_dir(split_dir: Path, class_names: list[str]) -> np.ndarray:
    """
    Belirli bir split klasöründe sınıf bazlı örnek sayısını döndürür.
    Bu bilgi class_weight hesaplamasında kullanılır.
    """
    counts = np.zeros(len(class_names), dtype=np.int64)
    for i, cname in enumerate(class_names):
        d = split_dir / cname
        if d.exists():
            counts[i] = len([p for p in d.iterdir() if p.is_file()])
    return counts


def compute_class_weight(train_dir: Path, class_names: list[str]) -> dict:
    """
    Sınıf dengesizliği varsa (bazı sınıflar daha az örneğe sahipse)
    model çoğunluk sınıfa kayabilir.
    Class weight bunu azaltır: az sınıfa daha fazla ağırlık.
    """
    counts = class_counts_from_dir(train_dir, class_names)
    total = counts.sum()

    # Klasik ağırlık: total / (num_classes * count_i)
    weights = total / (len(class_names) * np.maximum(counts, 1))
    return {i: float(w) for i, w in enumerate(weights)}


def make_datasets():
    """
    image_dataset_from_directory ile dataset oluşturulur.
    Önemli noktalar:
    - shuffle=False: çünkü tf.data tarafında kontrollü shuffle yapacağız.
    - train: cache -> shuffle -> prefetch (performans ve stabil eğitim)
    - val/test: cache -> prefetch (sıra korunur; eval metrikleri için önemli)
    """
    train_ds = tf.keras.preprocessing.image_dataset_from_directory(
        TRAIN_DIR,
        label_mode="categorical",
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )
    val_ds = tf.keras.preprocessing.image_dataset_from_directory(
        VAL_DIR,
        label_mode="categorical",
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )
    test_ds = tf.keras.preprocessing.image_dataset_from_directory(
        TEST_DIR,
        label_mode="categorical",
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    class_names = train_ds.class_names
    AUTOTUNE = tf.data.AUTOTUNE

    train_ds = train_ds.cache()
    train_ds = train_ds.shuffle(2048, seed=SEED, reshuffle_each_iteration=True)
    train_ds = train_ds.prefetch(AUTOTUNE)

    val_ds = val_ds.cache().prefetch(AUTOTUNE)
    test_ds = test_ds.cache().prefetch(AUTOTUNE)

    return train_ds, val_ds, test_ds, class_names


def build_model(num_classes: int):
    """
    MobileNetV2 backbone + custom classification head kurulur.

    Kritik detay:
    - preprocess_input fonksiyonu doğrudan çağrılmıyor.
      Keras 3 uyumu için Rescaling layer ile eşdeğer dönüşüm yapılıyor:
      MobileNetV2 preprocess: x = x/127.5 - 1

    Head:
    - GAP (uzamsal öznitelikleri vektöre indirger)
    - Dropout (overfitting azaltır)
    - Dense 256 ReLU
    - Dropout
    - Dense softmax (num_classes)
    """
    # Augmentation blok: eğitim sırasında genelleme için
    aug_layers = [
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.05),
        tf.keras.layers.RandomZoom(0.10),
    ]
    try:
        aug_layers.append(tf.keras.layers.RandomContrast(0.10))
    except Exception:
        pass

    augmentation = tf.keras.Sequential(aug_layers, name="augmentation")

    base = tf.keras.applications.MobileNetV2(
        include_top=False,
        input_shape=IMG_SIZE + (3,),
        weights="imagenet"
    )
    base.trainable = False

    inputs = tf.keras.Input(shape=IMG_SIZE + (3,), name="image")

    x = augmentation(inputs)
    x = tf.keras.layers.Rescaling(scale=1.0/127.5, offset=-1.0, name="mbv2_rescale")(x)

    x = base(x, training=False)

    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.35)(x)
    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="pred")(x)

    model = tf.keras.Model(inputs, outputs)
    return model, base


def get_optimizer(lr: float):
    """
    AdamW varsa weight decay ile daha iyi genelleme sağlayabilir.
    Yoksa Adam'a düş.
    """
    try:
        return tf.keras.optimizers.AdamW(learning_rate=lr, weight_decay=1e-4)
    except Exception:
        return tf.keras.optimizers.Adam(learning_rate=lr)


def compile_model(model, num_classes: int, lr: float):
    """
    Loss + metrics set edilir.
    Label smoothing:
    - modelin aşırı emin olmasını azaltır (genelleme için faydalı olabilir).
    """
    loss = tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.10)

    metrics = [
        "accuracy",
        tf.keras.metrics.TopKCategoricalAccuracy(k=2, name="top2"),
    ]

    # Multiclass AUC bazı sürümlerde sorun çıkarabildiği için try/except.
    try:
        metrics.append(tf.keras.metrics.AUC(name="auc", multi_label=True, num_labels=num_classes))
    except Exception:
        pass

    model.compile(
        optimizer=get_optimizer(lr),
        loss=loss,
        metrics=metrics
    )


def freeze_batchnorm(base):
    """
    Fine-tuning sırasında BatchNorm katmanlarını trainable bırakmak eğitimde dalgalanma yaratabilir.
    Bu yüzden BN katmanlarını donduruyoruz.
    """
    for layer in base.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False


def fine_tune(base, trainable_last_n: int):
    """
    Fine-tuning:
    - backbone'u tamamen açmak yerine son N katmanı açıyoruz.
    - daha düşük LR ile küçük adımlarla iyileştirme yapılır.
    """
    base.trainable = True

    # önce hepsini dondur
    for layer in base.layers:
        layer.trainable = False

    # son N katmanı aç
    for layer in base.layers[-trainable_last_n:]:
        layer.trainable = True

    freeze_batchnorm(base)


def main():
    set_seeds()

    with tee_stdout(LOGS_DIR, "mnv2"):
        train_ds, val_ds, test_ds, class_names = make_datasets()
        num_classes = len(class_names)

        print("[INFO] Sınıflar:", class_names)

        class_weight = compute_class_weight(TRAIN_DIR, class_names)
        print("[INFO] class_weight:", class_weight)

        model, base = build_model(num_classes)

        # -------- STAGE 1 (frozen backbone) --------
        stage1_ckpt = MODELS_DIR / "mnv2_stage1.keras"
        compile_model(model, num_classes, lr=1e-3)

        cb1 = [
            tf.keras.callbacks.ModelCheckpoint(str(stage1_ckpt), save_best_only=True, monitor="val_accuracy", mode="max"),
            tf.keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True, monitor="val_accuracy", mode="max"),
            tf.keras.callbacks.ReduceLROnPlateau(patience=2, factor=0.3, monitor="val_loss", mode="min"),
            tf.keras.callbacks.CSVLogger(str(LOGS_DIR / "train_stage1.csv")),
            tf.keras.callbacks.TerminateOnNaN(),
        ]

        print("\n[STAGE1] Frozen backbone eğitim başlıyor...")
        h1 = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=15,
            class_weight=class_weight,
            callbacks=cb1,
            verbose=1
        )

        # -------- STAGE 2 (fine-tuning) --------
        stage2_ckpt = MODELS_DIR / "mnv2_stage2.keras"
        fine_tune(base, trainable_last_n=40)
        compile_model(model, num_classes, lr=3e-5)

        cb2 = [
            tf.keras.callbacks.ModelCheckpoint(str(stage2_ckpt), save_best_only=True, monitor="val_accuracy", mode="max"),
            tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True, monitor="val_accuracy", mode="max"),
            tf.keras.callbacks.ReduceLROnPlateau(patience=2, factor=0.3, monitor="val_loss", mode="min"),
            tf.keras.callbacks.CSVLogger(str(LOGS_DIR / "train_stage2.csv")),
            tf.keras.callbacks.TerminateOnNaN(),
        ]

        print("\n[STAGE2] Fine-tune eğitim başlıyor...")
        h2 = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=25,
            class_weight=class_weight,
            callbacks=cb2,
            verbose=1
        )

        # Final model kaydı
        final_path = MODELS_DIR / "mnv2_final.keras"
        model.save(str(final_path))
        print(f"\n[MODEL] Final kaydedildi → {final_path}")

        # History JSON: plot_history.py bu dosyadan grafik üretir
        hist_path = LOGS_DIR / "train_history.json"

        def to_float_dict(h):
            return {k: [float(v) for v in vals] for k, vals in h.history.items()}

        out = {
            "stage1": to_float_dict(h1),
            "stage2": to_float_dict(h2),
            "stage1_epochs": len(h1.history.get("loss", [])),
        }

        hist_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[HISTORY] Kaydedildi → {hist_path}")


if __name__ == "__main__":
    main()
