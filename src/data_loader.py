"""Veri kümesi yükleme, doğrulama ve ön işleme yardımcıları."""

from pathlib import Path
from typing import Tuple

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

DATASET_SPECS = {
    "restaurant_tip": {
        "filename": "O01_Restoran_Bahsis.csv",
        "target": "high_tip",
        "task": "classification",
        "title": "Restoran Bahşiş Durumu",
        "encode_categoricals": True,
    },
    "firm_investment": {
        "filename": "O02_Firma_Yatirim_Tutari.csv",
        "target": "invest",
        "task": "regression",
        "title": "Firma Yatırım Tutarı",
        "encode_categoricals": False,
    },
    "school_achievement": {
        "filename": "O03_Okul_Basari.csv",
        "target": "high_achievement",
        "task": "classification",
        "title": "Okul Başarı Durumu",
        "encode_categoricals": False,
    },
}


def load_dataset(name: str, data_dir: Path | None = None) -> Tuple[pd.DataFrame, pd.Series, dict]:
    """Belirtilen veri kümesini yükler, gerekiyorsa kategorik kodlar ve (X, y, meta) döndürür."""
    if name not in DATASET_SPECS:
        valid = ", ".join(DATASET_SPECS.keys())
        raise ValueError(f"Bilinmeyen veri kümesi: {name!r}. Geçerli seçenekler: {valid}")

    spec = DATASET_SPECS[name]
    path = (data_dir or DATA_DIR) / spec["filename"]
    if not path.exists():
        raise FileNotFoundError(f"Veri dosyası bulunamadı: {path}")

    df = pd.read_csv(path, encoding="utf-8-sig")
    target_col = spec["target"]
    if target_col not in df.columns:
        raise KeyError(f"Hedef sütun bulunamadı: {target_col!r} ({path.name})")

    missing_count = int(df.isna().sum().sum())
    X = df.drop(columns=[target_col])
    if spec["encode_categoricals"]:
        X = pd.get_dummies(X, drop_first=True)
    y = df[target_col]

    meta = {
        "name": name,
        "title": spec["title"],
        "filename": spec["filename"],
        "target": target_col,
        "task": spec["task"],
        "shape": list(df.shape),
        "feature_count_after_encoding": int(X.shape[1]),
        "missing_values": missing_count,
    }
    if spec["task"] == "classification":
        meta["class_distribution"] = {int(k): int(v) for k, v in y.value_counts().sort_index().items()}
    else:
        meta["target_summary"] = {
            "mean": round(float(y.mean()), 2),
            "median": round(float(y.median()), 2),
            "max": round(float(y.max()), 2),
        }

    return X, y, meta
