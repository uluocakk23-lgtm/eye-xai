"""
utils_logging.py

Amaç:
- Eğitim/deney çıktılarını hem ekrana hem de log dosyasına aynı anda yazmak (tee)
- Tezde "deney çıktıları" için geriye dönük kayıt (reproducibility) sağlamak

Kullanım:
with tee_stdout(LOGS_DIR, "mnv2"):
    ... print(...) ...
"""

import sys
import io
from pathlib import Path
from datetime import datetime
from contextlib import contextmanager


class _Tee(io.TextIOBase):
    """
    Basit bir 'tee' implementasyonu.
    write() gelen metni birden fazla stream'e yazar.
    """
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)
            s.flush()
        return len(data)

    def flush(self):
        for s in self.streams:
            s.flush()


@contextmanager
def tee_stdout(log_dir: Path, run_name: str):
    """
    stdout/stderr'i geçici olarak değiştirir.
    - Terminal çıktısı korunur
    - Aynı çıktı dosyaya da kaydedilir

    log_dir: logların gideceği klasör
    run_name: log dosya prefix'i (örn. "mnv2", "baseline_rf")
    """
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    log_path = log_dir / f"{run_name}_{datetime.now():%Y%m%d_%H%M%S}.txt"
    with open(log_path, "w", encoding="utf-8") as f:
        old_out, old_err = sys.stdout, sys.stderr
        sys.stdout = _Tee(old_out, f)
        sys.stderr = _Tee(old_err, f)
        try:
            print(f"[LOG] Başladı → {log_path}")
            yield log_path
            print(f"[LOG] Bitti   → {log_path}")
        finally:
            sys.stdout, sys.stderr = old_out, old_err
