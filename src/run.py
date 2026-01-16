"""
run_all.py

Amaç:
- Tüm pipeline adımlarını sırayla çalıştırmak:
  1) split_data
  2) explore_counts
  3) baseline_rf
  4) train_mobilenetv2
  5) eval
  6) plot_history
  7) batch_infer_explain (varsa)

Tez bağlantısı:
- 3.8 Çalışmanın Genel Akış Şeması: bu script birebir akışı temsil eder
"""

import sys
import subprocess
from pathlib import Path


def main():
    ROOT = Path(__file__).resolve().parent

    steps = [
        ROOT / "split_data.py",
        ROOT / "explore_counts.py",
        ROOT / "baseline_rf.py",
        ROOT / "train_mobilenetv2.py",
        ROOT / "eval.py",
        ROOT / "roc_pr_thresholds.py",
        ROOT / "plot_history.py",
        # ROOT / "batch_infer_explain.py",  # dosyan varsa aç
    ]

    for s in steps:
        if not s.exists():
            raise SystemExit(f"Dosya yok: {s}")

        print(f"\n=== ÇALIŞTIRIYORUM: {s.name} ===\n")
        r = subprocess.run([sys.executable, str(s)], cwd=str(ROOT))
        if r.returncode != 0:
            raise SystemExit(f"{s.name} başarısız oldu (kod {r.returncode}).")

    print("\n✅ Tüm adımlar bitti.")


if __name__ == "__main__":
    main()
