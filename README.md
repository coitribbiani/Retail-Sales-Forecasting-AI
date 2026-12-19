# Yapay Zekâ Destekli Perakende Satış Tahmin Sistemi (XGBoost & LSTM)

Perakende sektöründeki stok dengesizliğini (aşırı stok ve stoksuz kalma) azaltmak amacıyla geliştirilmiş, CRISP-DM metodolojisine dayalı bir veri bilimi ve satış tahmin sistemidir. Proje, mağaza ve zaman serisi verilerini işleyerek **XGBoost**, **LSTM** ve bu iki modelin ağırlıklı birleşiminden oluşan **hibrit model** yaklaşımlarını karşılaştırır.

---

## Proje Özeti

- **Problem:** Tatil, promosyon, rekabet mesafesi ve mevsimsellik gibi dışsal etkenler altında günlük mağaza cirolarının doğru tahmin edilmesi.
- **Metodoloji:** Veri anlama, hazırlama, özellik mühendisliği, modelleme ve değerlendirme adımları **CRISP-DM** standardına göre kurgulanmıştır.
- **Veri Seti:** Rossmann perakende satış veri seti (`train.csv` ve `store.csv`; mağaza bazlı 1 milyondan fazla günlük satış kaydı).

---

## Uygulanan Veri İşleme ve Modelleme Adımları

1. **Veri Birleştirme ve Sıralama:** `train.csv` ve `store.csv` dosyaları `Store` anahtarıyla birleştirilir; gecikme ve hareketli ortalama hesaplarında veri sızıntısını önlemek için kayıtlar `['Store', 'Date']` sırasına göre dizilir.
2. **Eksik Veri Temizleme:**
   - Promosyon ve rekabet tarih sütunlarındaki eksik değerler `0`, `PromoInterval` eksikleri `'Yok'` ile doldurulur.
   - `CompetitionDistance` sütunundaki eksikler `KNNImputer (n_neighbors=5)` ile tamamlanır.
3. **Aykırı Değer Analizi (IQR):** Açık mağazalardaki satış dağılımı üzerinde alt/üst sınırlar hesaplanarak raporlanır. Gerçek kampanya ve tatil talep sıçramalarını korumak adına bu gözlemler silinmeden değerlendirilir.
4. **Keşifçi Veri Analizi (EDA):** Aylık ortalama satış trendi ve promosyonun satışlara etkisi görselleştirilir.
5. **Özellik Mühendisliği (Feature Engineering):**
   - **Zaman Özellikleri:** `Year`, `Month`, `Day`, `WeekOfYear`.
   - **Döngüsel Kodlama (Sin/Cos):** `Month_sin/cos` ve `DayOfWeek_sin/cos`.
   - **Gecikme (Lag) Özellikleri:** `Sales_Lag1` (t-1), `Sales_Lag7` (t-7).
   - **Hareketli Ortalamalar (Rolling):** Veri sızıntısını önlemek için `shift(1)` kullanılarak hesaplanan `Sales_Roll7` ve `Sales_Roll30`.
   - **Kategorik Kodlama:** `StateHoliday` sayısal dönüşümü ve `StoreType`, `Assortment`, `PromoInterval` için one-hot encoding (`drop_first=True`).
6. **Eğitim / Test Ayrımı:** Zaman serisi bütünlüğünü korumak için rastgele karıştırma yapılmadan (`shuffle=False`) %80 eğitim / %20 test ayrımı uygulanır.
7. **Modeller ve Topluluk (Ensemble) Yaklaşımı:**
   - **XGBoost (`XGBRegressor`):** Anlık ve doğrusal olmayan dışsal etkileri yakalamak için `n_estimators=200`, `learning_rate=0.08`, `max_depth=8`, `subsample=0.8`, `colsample_bytree=0.8`.
   - **LSTM (Keras/TensorFlow):** Her mağaza için bağımsız 7 günlük kayan pencere (`WINDOW = 7`) dizileri oluşturularak eğitilen iki katmanlı ağ (`LSTM(64) → Dropout(0.2) → LSTM(32) → Dense(1)`).
   - **Hibrit Model:** XGBoost ve LSTM tahminleri, RMSE değerlerinin tersine orantılı ağırlıklarla birleştirilir.
8. **Görselleştirme:** Korelasyon ısı haritası, XGBoost özellik önemi (Top 10) ve ilk 100 gözlem için gerçek vs. tahmin grafiği üretilir.

---

## Model Performans Sonuçları

| Model | R² | RMSE |
| --- | :---: | :---: |
| **XGBoost** | %95.89 | 753.88 |
| **Hibrit Model (XGBoost + LSTM)** | %93.70 | 933.13 |

> **Not:** `finalmain.py` çalıştırıldığında console çıktısında **R²**, **RMSE**, **MAE** ve **MAPE** metriklerinin tamamı raporlanır.

---

## Proje Yapısı

```text
Retail-Sales-Forecasting-AI/
├── README.md       # Proje dokümantasyonu
└── finalmain.py    # Veri hazırlama, EDA, XGBoost + LSTM eğitimi ve değerlendirme betiği
```

---

## Kurulum ve Çalıştırma

### Gereksinimler

- Python 3.9+
- Aşağıdaki Python kütüphaneleri:
  - `pandas`, `numpy`, `matplotlib`, `seaborn`
  - `scikit-learn`, `xgboost`, `tensorflow`

### Adımlar

1. Depoyu klonlayın:
   ```bash
   git clone https://github.com/coitribbiani/Retail-Sales-Forecasting-AI.git
   cd Retail-Sales-Forecasting-AI
   ```

2. Gerekli kütüphaneleri yükleyin:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn xgboost tensorflow
   ```

3. Rossmann veri setine ait `train.csv` ve `store.csv` dosyalarını proje ana dizinine ekleyin (dosyalar boyut nedeniyle depoya dahil edilmemiştir).

4. Modeli ve analiz akışını çalıştırın:
   ```bash
   python finalmain.py
   ```

---

## Kullanılan Teknolojiler

- **Dil:** Python
- **Makine Öğrenmesi / Derin Öğrenme:** XGBoost, TensorFlow (Keras / LSTM), Scikit-learn
- **Veri İşleme ve Görselleştirme:** Pandas, NumPy, Matplotlib, Seaborn
