"""
gradcam.py

Amaç:
- Eğitilmiş CNN modelinin karar verirken görüntünün hangi bölgelerine odaklandığını görselleştirmek
- Grad-CAM: class-specific gradient bilgisi ile "ısı haritası" üretir

Tez bağlantısı:
- 3.7 Grad-CAM ile Açıklanabilirlik Analizi

Önemli teknik nokta:
- Projedeki modelin içinde MobileNetV2 backbone "nested tf.keras.Model" olarak bulunuyor.
  Bu yüzden dış model içindeki backbone layer’ı bulup uygun conv katmanını (out_relu vb.) tap etmemiz gerekiyor.
"""

import numpy as np
import tensorflow as tf
import cv2
from settings import IMG_SIZE


def _get_backbone_layer(outer_model: tf.keras.Model) -> tf.keras.Model:
    """
    Outer model içinde nested MobileNetV2 backbone modelini bulur.

    Neden gerekli?
    - Grad-CAM için conv feature map'lere erişmemiz gerekir.
    - MobileNetV2 model olarak iç içe (nested) bir layer şeklinde bulunabilir.
    """
    for layer in outer_model.layers:
        if isinstance(layer, tf.keras.Model) and "mobilenet" in layer.name.lower():
            return layer

    # fallback: ilk nested model
    for layer in outer_model.layers:
        if isinstance(layer, tf.keras.Model):
            return layer

    raise ValueError("Backbone (nested tf.keras.Model) bulunamadı.")


def _pick_tap_layer_name(backbone: tf.keras.Model) -> str:
    """
    Grad-CAM için backbone içinde "tap" edilecek katmanı seçer.
    MobileNetV2'de genelde 'out_relu' iyi çalışır çünkü son yüksek seviyeli feature map'i temsil eder.
    """
    try:
        backbone.get_layer("out_relu")
        return "out_relu"
    except Exception:
        pass

    for layer in reversed(backbone.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer.name

    for layer in reversed(backbone.layers):
        if isinstance(layer, tf.keras.layers.DepthwiseConv2D):
            return layer.name

    raise ValueError("Backbone içinde tap edilecek conv katmanı bulunamadı.")


def build_gradcam_model(outer_model: tf.keras.Model, tap_layer_name: str | None = None) -> tf.keras.Model:
    """
    Grad-CAM için iki şey gerekir:
    - conv feature maps (seçtiğimiz tap katmanının çıktısı)
    - final class predictions (model output)

    Bu fonksiyon outer_model'in graph'ını yeniden kurarak aynı forward pass içinde:
      outputs = [conv_maps, preds]
    üreten bir model döndürür.
    """
    backbone = _get_backbone_layer(outer_model)

    if tap_layer_name is None:
        tap_layer_name = _pick_tap_layer_name(backbone)

    tap_layer = backbone.get_layer(tap_layer_name)

    backbone_tap = tf.keras.Model(
        inputs=backbone.input,
        outputs=[tap_layer.output, backbone.output],
        name="backbone_tap",
    )

    x = outer_model.input
    conv_maps = None

    # outer_model'in katmanlarını sırayla dolaşarak backbone geldiğinde backbone_tap'i kullan
    for layer in outer_model.layers:
        if isinstance(layer, tf.keras.layers.InputLayer):
            continue

        if layer.name == backbone.name:
            conv_maps, x = backbone_tap(x)
        else:
            x = layer(x)

    preds = x

    if conv_maps is None:
        raise RuntimeError("conv_maps üretilemedi. Model yapısını kontrol et.")

    return tf.keras.Model(
        inputs=outer_model.input,
        outputs=[conv_maps, preds],
        name="gradcam_model"
    )


def grad_cam(grad_model: tf.keras.Model, img_rgb: np.ndarray, class_index: int | None = None):
    """
    Grad-CAM ısı haritası üretimi:
    1) görüntü modele verilir
    2) hedef sınıf skoruna göre conv feature map gradyanı alınır
    3) gradyanlar kanal bazında ortalanır (pooled_grads)
    4) feature map'ler pooled_grads ile ağırlıklandırılır -> heatmap
    5) normalize edilir ve orijinal görüntü üzerine bindirilir

    img_rgb: (H,W,3) RGB, 0..255
    """
    x = tf.convert_to_tensor(img_rgb, dtype=tf.float32)
    x = tf.image.resize(x, IMG_SIZE)
    x = tf.expand_dims(x, 0)

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(x, training=False)

        if class_index is None:
            class_index = int(tf.argmax(predictions[0]).numpy())

        score = predictions[:, class_index]

    grads = tape.gradient(score, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-7)
    heatmap = heatmap.numpy()

    heatmap = cv2.resize(heatmap, (img_rgb.shape[1], img_rgb.shape[0]))
    heat_u8 = np.uint8(255 * heatmap)

    heat_color = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
    overlay_bgr = cv2.addWeighted(
        cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR), 0.60,
        heat_color, 0.40, 0
    )
    overlay_rgb = cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB)

    return overlay_rgb, heat_u8
