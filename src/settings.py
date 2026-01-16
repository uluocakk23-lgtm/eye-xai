"""
settings.py

Bu dosya projenin "tek kaynak doğruluk noktasıdır" (single source of truth).
Amaç:
- Veri yollarını (raw/work/train/val/test) tek yerden yönetmek
- Çıktı klasörlerini (models/logs/gradcam_examples) otomatik oluşturmak
- Eğitim/test için ortak sabitleri (IMG_SIZE, BATCH_SIZE, SEED) standartlaştırmak

Tezde Kullanım:
- 3.1 Veri Seti: DATA_DIR, WORK_DIR, split klasörleri
- 3.2 Ön işleme: IMG_SIZE
- 3.5 Eğitim: BATCH_SIZE, SEED
"""

from pathlib import Path

# src/settings.py -> proje kökü = src'nin bir üst dizini
SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent

# Ham veri (dataset) bu klasörde tutulur:
# data/raw/<class_name>/*.jpg
DATA_DIR = PROJECT_ROOT / "data" / "raw"

# İşlenmiş/veri split + log + model çıktıları burada tutulur:
WORK_DIR = PROJECT_ROOT / "data" / "work"
WORK_DIR.mkdir(parents=True, exist_ok=True)

# Split klasörleri (WORK_DIR altında)
TRAIN_DIR = WORK_DIR / "train"
VAL_DIR   = WORK_DIR / "val"
TEST_DIR  = WORK_DIR / "test"

# Çıktı klasörleri
MODELS_DIR = WORK_DIR / "models"
LOGS_DIR   = WORK_DIR / "logs"
XAI_DIR    = WORK_DIR / "gradcam_examples"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)
XAI_DIR.mkdir(parents=True, exist_ok=True)

# Dataset klasör adlarını normalize etmek için kanonik isim eşlemesi
CANONICAL_NAMES = {
    "Cataract": "cataract",
    "Diabetic Retinopathy": "diabetic_retinopathy",
    "Glaucoma": "glaucoma",
    "Normal": "normal",
}

# Model giriş boyutu (MobileNetV2 için standart ve dengeli tercih)
IMG_SIZE = (224, 224)

# Batch size (donanımına göre artırılıp azaltılabilir)
BATCH_SIZE = 32

# Deney tekrarlanabilirliği için sabit seed
SEED = 42
