# src/batch_infer_explain.py
import numpy as np
import tensorflow as tf
import cv2
from settings import TEST_DIR, IMG_SIZE, MODELS_DIR, XAI_DIR
from gradcam import build_gradcam_model, grad_cam


def main():
    model_path = MODELS_DIR / "mnv2_final.keras"
    if not model_path.exists():
        raise FileNotFoundError(f"Model yok: {model_path}")

    model = tf.keras.models.load_model(str(model_path), compile=False)
    print("[MODEL] yüklendi:", model_path)

    # Grad-CAM graph'ını 1 kez kur
    grad_model = build_gradcam_model(model)  # tap_layer_name istersen manuel verirsin
    print("[XAI] Grad-CAM model hazır.")

    ds = tf.keras.preprocessing.image_dataset_from_directory(
        TEST_DIR, image_size=IMG_SIZE, batch_size=32, shuffle=False
    )
    class_names = ds.class_names
    print("[INFO] class_names:", class_names)

    per_class_max = 25
    picked = {c: 0 for c in class_names}

    for cls in class_names:
        for p in sorted((TEST_DIR / cls).glob("*.*")):
            if picked[cls] >= per_class_max:
                break

            bgr = cv2.imread(str(p))
            if bgr is None:
                continue
            img_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

            # Model içinde augmentation (inference'da pasif) + rescale var.
            # Burada preprocess_input YOK.
            x = tf.convert_to_tensor(img_rgb, dtype=tf.float32)
            x = tf.image.resize(x, IMG_SIZE)
            preds = model(tf.expand_dims(x, 0), training=False).numpy()[0]
            pred_idx = int(np.argmax(preds))

            overlay, _ = grad_cam(grad_model, img_rgb, class_index=pred_idx)

            outp = XAI_DIR / f"{cls}__pred-{class_names[pred_idx]}__{p.name}"
            cv2.imwrite(str(outp), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
            picked[cls] += 1

    print("[OK] Grad-CAM çıktıları:", XAI_DIR)


if __name__ == "__main__":
    main()
