# Operasyonel Yapay Zeka — Makine Öğrenmesi Model Karşılaştırması

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML%20Pipeline-orange)
![License: MIT](https://img.shields.io/badge/License-MIT-green)

Sakarya Uygulamalı Bilimler Üniversitesi — **Bilişim Teknolojileri Meslek Yüksekokulu**  
**Program:** Yapay Zeka Operatörlüğü  
**Öğrenci:** Miraynur Kömürcü (25370701006)  
**Danışman:** Gökhan Dilek  
**Dönem:** 2026 - 2027 | Güz

---

## Proje Hakkında

Bu proje, üç farklı veri kümesi üzerinde **2 sınıflandırma** ve **1 regresyon** problemi için toplam **9 makine öğrenmesi modelini** uçtan uca eğiten, değerlendiren, **5-katlı çapraz doğrulama (5-Fold CV)** ile karşılaştıran ve görselleştiren modüler bir Python uygulamasıdır.

- **Kategorik ön işleme:** One-hot encoding (`pd.get_dummies(..., drop_first=True)`)
- **Tekrarlanabilir eğitim hattı:** `%80 / %20` eğitim-test ayrımı (`random_state=42`), sınıflandırmada `stratify=y`
- **Veri sızıntısız ölçekleme:** `Pipeline` içinde `StandardScaler`
- **Ek doğrulama:** Tüm modellerde `5-Fold CV` ortalama ± standart sapma skorları
- **Otomatik çıktılar:** `reports/metrics_summary.json` ve `reports/figures/*.png`
- **Birim testleri:** `unittest` ile veri bütünlüğü ve skor eşik kontrolleri

---

## Proje Yapısı

```text
operasyonel-yapay-zeka/
├── data/
│   ├── O01_Restoran_Bahsis.csv
│   ├── O02_Firma_Yatirim_Tutari.csv
│   └── O03_Okul_Basari.csv
├── notebooks/
│   └── operasyonel_yapay_zeka_analizi.ipynb
├── reports/
│   ├── operasyonel_yapay_zeka.pdf
│   ├── metrics_summary.json
│   └── figures/
│       ├── restaurant_tip_comparison.png
│       ├── firm_investment_regression.png
│       └── school_achievement_comparison.png
├── src/
│   ├── __init__.py
│   ├── data_loader.py     # Veri yükleme, doğrulama ve kategorik kodlama
│   ├── evaluate.py        # Hold-out ve 5-Fold CV değerlendirme
│   ├── train.py           # CLI eğitim hattı
│   └── visualize.py       # Karşılaştırma ve hata grafikleri
├── tests/
│   └── test_pipeline.py   # Birim testleri
├── .gitignore
├── LICENSE
├── requirements.txt
└── README.md
```

---

## Kurulum ve Çalıştırma

```bash
git clone https://github.com/miraynur1komurcu/operasyonel-yapay-zeka.git
cd operasyonel-yapay-zeka

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### Tüm Modelleri Eğit, Grafikleri ve Raporu Üret

```bash
python -m src.train
```

En iyi modelleri `models/` klasörüne `.joblib` olarak kaydetmek için:

```bash
python -m src.train --save-models
```

### Testleri Çalıştır

```bash
python -m unittest discover -s tests -v
```

---

## Sonuçlar

### 1. Restoran Bahşiş Durumu (`O01_Restoran_Bahsis.csv` — Sınıflandırma)
`244 × 7`, eksik değer: `0`, sınıf dağılımı: `{0: 135, 1: 109}`

| Model | Accuracy | F1 Skoru | 5-Fold CV F1 |
| --- | ---: | ---: | ---: |
| **Logistic Regression** | **0.6327** | **0.5909** | **0.4768 ± 0.0873** |
| Random Forest | 0.5918 | 0.5238 | 0.4730 ± 0.0547 |
| KNN (k=7) | 0.5510 | 0.4762 | 0.4511 ± 0.0636 |

![Restoran Bahşiş Model Karşılaştırması](reports/figures/restaurant_tip_comparison.png)

### 2. Firma Yatırım Tutarı (`O02_Firma_Yatirim_Tutari.csv` — Regresyon)
`220 × 3`, eksik değer: `0`, hedef özet: `ort 133.31, medyan 52.36, max 1486.70`

| Model | MAE | Test R² | 5-Fold CV R² |
| --- | ---: | ---: | ---: |
| **Random Forest Regressor** | **29.77** | **0.9478** | 0.7441 ± 0.1198 |
| Linear Regression | 41.89 | 0.9306 | 0.7474 ± 0.1550 |
| Ridge Regression | 41.71 | 0.9247 | **0.7498 ± 0.1474** |

> *Önemli Gözlem:* Tekil `%80 / %20` test bölmesinde `Random Forest Regressor` (`R² = 0.9478`, `MAE = 29.77`) öne çıkarken, `5-Fold CV` sonuçları uç değerlerin etkisiyle üç modelin de ortalama `R² ≈ 0.74–0.75` bandında benzer genelleme yaptığını göstermektedir.

![Firma Yatırım Regresyon Sonuçları](reports/figures/firm_investment_regression.png)

### 3. Okul Başarı Durumu (`O03_Okul_Basari.csv` — Sınıflandırma)
`303 × 9`, eksik değer: `0`, sınıf dağılımı: `{0: 165, 1: 138}`

| Model | Accuracy | F1 Skoru | 5-Fold CV F1 |
| --- | ---: | ---: | ---: |
| **Logistic Regression** | **0.8852** | **0.8679** | 0.8118 ± 0.0363 |
| **Random Forest** | **0.8852** | **0.8679** | **0.8179 ± 0.0523** |
| HistGradientBoosting | 0.8689 | 0.8571 | 0.7650 ± 0.0423 |

![Okul Başarı Model Karşılaştırması](reports/figures/school_achievement_comparison.png)

---

## Rapor ve Defter

- PDF Proje Raporu: [`reports/operasyonel_yapay_zeka.pdf`](reports/operasyonel_yapay_zeka.pdf)
- Jupyter/Colab Defteri: [`notebooks/operasyonel_yapay_zeka_analizi.ipynb`](notebooks/operasyonel_yapay_zeka_analizi.ipynb)
- Makine Okunabilir Metrikler: [`reports/metrics_summary.json`](reports/metrics_summary.json)

## Lisans

Bu proje [MIT Lisansı](LICENSE) altında lisanslanmıştır.
