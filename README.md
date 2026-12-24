# Operasyonel Yapay Zeka Ödevi

Sakarya Uygulamalı Bilimler Üniversitesi — Bilişim Teknolojileri Meslek Yüksekokulu  
**Program:** Yapay Zeka Operatörlüğü  
**Öğrenci:** Miraynur Kömürcü (25370701006)  
**Danışman:** Gökhan Dilek  
**Dönem:** 2026 - 2027 | Güz

## İçerik

- `operasyonel_yapay_zeka.pdf` — Proje raporu (metodoloji, model karşılaştırmaları ve sonuç yorumları)
- `Untitled1.ipynb` — Google Colab / Jupyter Notebook Python kodları ve çıktıları

## Kullanılan Veri Kümeleri ve Modeller

Üç farklı veri kümesi üzerinde (%80 eğitim / %20 test, `random_state=42`) toplam 9 makine öğrenmesi modeli eğitilmiş ve değerlendirilmiştir:

1. **Restoran Bahşiş Durumu (`O01_Restoran_Bahsis.csv` — Sınıflandırma):** Logistic Regression, Random Forest, KNN (n_neighbors=7)
2. **Firma Yatırım Tutarı (`O02_Firma_Yatirim_Tutari.csv` — Regresyon):** Linear Regression, Ridge Regression, Random Forest Regressor
3. **Okul Başarı Durumu (`O03_Okul_Basari.csv` — Sınıflandırma):** Logistic Regression, Random Forest, HistGradientBoosting
