# Duygu Tanıma ML — Mobil Web (PWA) Uygulaması

Bu proje, `Paylaş.docx` değerlendirme kurallarındaki (Soru 1–4, toplam 100 puan) tüm teknik gereksinimleri karşılayan, **MediaPipe FaceLandmarker + klasik ML (`scikit-learn` / `ONNX`)** hibrit yüz ifadesi duygu tanıma sistemi ve **Render.com** üzerinde kolayca yayınlanabilen 2 ekranlı Türkçe mobil web (PWA) uygulamasıdır.

---

## 1. Proje Yapısı

```text
Duygu_analız/
├── data/
│   ├── raw/                        # FER-2013 Parquet dosyaları (git'e eklenmez)
│   └── processed/                  # features.csv, train.csv, test.csv, extraction_summary.json
├── ml_pipeline/
│   ├── feature_extractor.py        # Eğitim ve çıkarımda ortak 37 öznitelikli MediaPipe çıkarıcı
│   ├── 01_extract_features.py      # FER-2013 indirme + yüz noktası/blendshape çıkarımı
│   ├── 02_eda_and_split.py         # Tabakalı %80/%20 bölme + yalnızca train üzerinde EDA
│   ├── 03_train_evaluate.py        # Dummy + 5 model, 5-katlı CV, aşırı öğrenme & ONNX dışa aktarım
│   ├── 04_explain_errors.py        # Karışıklık matrisi, ROC/PR, hata analizi, permütasyon & PDP/ICE
│   └── artifacts/
│       ├── face_landmarker.task    # MediaPipe FaceLandmarker modeli (3.76 MB)
│       ├── model.onnx              # Doğrulanmış HistGradientBoosting ONNX (1.58 MB)
│       ├── emotion_pipeline.joblib # Eşdeğer scikit-learn Pipeline (2.55 MB)
│       ├── eda_summary.json
│       ├── metrics.json
│       ├── limitations.json
│       └── figures/                # 10 yüksek çözünürlüklü PNG grafik
├── mobile_app/
│   ├── main.py                     # FastAPI + ONNXRuntime çıkarım sunucusu
│   └── static/                     # 2 ekranlı Türkçe PWA (Tahmin + Model Kartı)
├── requirements.txt                # Eğitim + API bağımlılıkları
├── requirements-render.txt         # Hafif Render üretim bağımlılıkları (512 MB RAM uyumlu)
└── render.yaml                     # Render.com tek tık Blueprint yapılandırması
```

---

## 2. `Paylaş.docx` Gereksinim Eşlemesi

| Bölüm | Durum | Uygulanan Kanıt / Çıktı |
| --- | --- | --- |
| **Soru 1 (25p):** Problem, veri, bölme, EDA, sızıntısız Pipeline | Tamamlandı | Ana ölçüt `Macro F1`; `StratifiedShuffleSplit` (%80 train / %20 test); yalnızca `train.csv` üzerinde EDA ([eda_summary.json](ml_pipeline/artifacts/eda_summary.json), 3 EDA PNG); `SimpleImputer` + `StandardScaler` + model tek `Pipeline` içinde. |
| **Soru 2 (25p):** Dummy, ≥2 model, CV, hiperparametre, süre, aşırı öğrenme, kayıt | Tamamlandı | 2 `DummyClassifier` + 5 model (`LogisticRegression`, `RandomForest`, `MLP`, `HistGradientBoosting`, `XGBoost`), 5-katlı `StratifiedKFold`, `GridSearchCV`/`RandomizedSearchCV`, eğitim süreleri, düzenlileştirme analizi (`regularization_overfitting.png`), `joblib` + `model.onnx` kaydı. |
| **Soru 3 (25p):** Belirsizlik, grafikler, hata analizi, XAI, sınırlılıklar | Tamamlandı | CV `ort ± ss` + tekil test karşılaştırması, karışıklık matrisi (adet + %), çok sınıflı ROC/PR, parlaklık ve baş açısı alt grup hata analizi, `permutation_importance`, `PartialDependenceDisplay` (PDP/ICE), ölçülmüş sınırlılıklar ve yasaklı kullanımlar ([limitations.json](ml_pipeline/artifacts/limitations.json)). |
| **Soru 4 (25p):** 2 ekranlı mobil uygulama, UX hata yönetimi, entegrasyon | Tamamlandı | **Tahmin** ve **Model Kartı** ekranları; kamera izni reddi, yüz bulunamadı, `<%45` düşük güven, çevrimdışı/zaman aşımı uyarıları; çıkarım süresi (`ms`), 7 sınıf olasılık çubukları; Render + yerel Wi-Fi PWA. |

---

## 3. Gerçek Ölçüm Sonuçları

### Veri Seti ve Yüz Tespiti (`FER-2013`)
- **Kaynak:** `AutumnQiu/fer2013` (Hugging Face Parquet aynası, ticari olmayan akademik araştırma amaçlı).
- **Toplam ham görsel:** `35.887` | **Yüz tespit edilen:** `33.684` (`%93,86`) | **Elenen (yüz yok):** `2.203` (`%6,14`) | **Bozuk:** `0`
- **Bölme:** Eğitim `26.947` (%80) / Test `6.737` (%20, tabakalı, eğitim ve ayar sırasında dokunulmadı).
- **Sınıf dengesizliği (`train`):** `17,05x` (`happy`: en kalabalık, `disgust`: en az).
- **Öznitelik sayısı:** `37` (16 IOD-normalize geometrik oran + 21 MediaPipe ARKit blendshape).

### Model Karşılaştırması (5-Katlı `StratifiedKFold`, Ana Ölçüt: `Macro F1`)

| Model | CV Macro F1 (ort ± ss) | Train Macro F1 | Fark (Overfit) | Test Macro F1 | Test Accuracy | Süre (s) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Dummy (`most_frequent`) | `0.0589 ± 0.0000` | `0.0589` | `0.0000` | `0.0589` | `0.2595` | `2.35` |
| Dummy (`stratified`) | `0.1436 ± 0.0031` | `0.1419` | `-0.0017` | `0.1442` | `0.1772` | `1.79` |
| LogisticRegression | `0.4346 ± 0.0056` | `0.4397` | `0.0051` | — | — | `3.37` |
| MLP | `0.5055 ± 0.0173` | `0.5912` | `0.0857` | — | — | `24.35` |
| **HistGradientBoosting (ONNX ★)** | **`0.5226 ± 0.0062`** | **`0.7140`** | **`0.1915`** | **`0.5104`** | **`0.5651`** | **`22.35`** |
| RandomForest (d=16) | `0.5599 ± 0.0115` | `0.9458` | `0.3859` | — | — | `39.03` |
| XGBoost | `0.5641 ± 0.0121` | `0.9878` | `0.4237` | `0.5516` | `0.6053` | `134.88` |

> **Neden `HistGradientBoosting` dışa aktarıldı?** `XGBoost` ve `RandomForest` biraz daha yüksek CV skoruna ulaşsa da sırasıyla `+0.42` ve `+0.39` eğitim-doğrulama farkı ile güçlü aşırı öğrenme gösterdi. Ayrıca `RandomForest` ONNX çıktısı **78.8 MB** olduğu için mobil/Render bütçesini aştı; `XGBoost` `onnxmltools` dönüşümünde `0.035` olasılık farkı üretti. `HistGradientBoosting` ise **1.58 MB ONNX** boyutunda **`max_prob_diff = 1.7e-7`** sayısal eşdeğerlik ile doğrulandı ve Render ücretsiz paket (512 MB RAM) için idealdir.

### Hata Analizi ve Ölçülmüş Sınırlılıklar (`HistGradientBoosting`, Test)
- **Macro ROC-AUC:** `0.8610` | **Macro PR-AP:** `0.5505`
- **En düşük / en yüksek sınıf F1:** `Korkmuş (fear)` = **`0.2951`** | `Mutlu (happy)` = **`0.8156`**
- **Parlaklık alt grupları (Macro F1):** Düşük (`<115`): `0.4879` | Orta (`115–143`): `0.5003` | Yüksek (`>143`): `0.5182` (**-0.0303** düşüş)
- **Baş açısı alt grupları (Macro F1):** Ön cephe (`≤0.151`): `0.5220` | Açılı/Yan (`>0.151`): `0.4616` (**-0.0604** düşüş)
- **En etkili 5 öznitelik (Permütasyon Önemi):** `bs_browInnerUp`, `mouth_open_ratio`, `bs_jawOpen`, `bs_mouthSmileRight`, `bs_mouthSmileLeft`
- **Kullanılmaması gereken durumlar:** Tıbbi/psikiyatrik tanı, işe alım/İK değerlendirmesi, sınav gözetimi, kolluk kuvvetleri/gözetim.

---

## 4. Yerel Bilgisayarda Çalıştırma

```powershell
# 1. Sanal ortamı etkinleştir ve sunucuyu başlat
.\.venv\Scripts\python.exe -m uvicorn mobile_app.main:app --host 0.0.0.0 --port 8000
```

- Bilgisayardan: `http://localhost:8000`
- Aynı Wi-Fi'daki telefondan: `http://<BILGISAYAR_IP>:8000`

*(Not: Modern telefon tarayıcıları canlı kamera (`getUserMedia`) iznini yalnızca `HTTPS` veya `localhost` üzerinden verir; Render.com otomatik HTTPS sağladığı için telefon kamerası orada doğrudan çalışır.)*

---

## 5. Render.com Üzerinde 3 Adımda Yayınlama

1. Bu klasörü bir GitHub deposuna yükleyin (`data/raw/` `.gitignore` ile hariç tutulur; `ml_pipeline/artifacts/` repoda kalmalıdır).
2. [Render.com](https://render.com) → **New +** → **Blueprint** (veya **Web Service**) seçeneğinden GitHub deponuzu bağlayın. Depodaki [render.yaml](render.yaml) otomatik olarak `requirements-render.txt` ile kurulum yapıp `uvicorn mobile_app.main:app --host 0.0.0.0 --port $PORT` komutunu çalıştırır.
3. Render'ın verdiği `https://duygu-tanima-ml.onrender.com` adresini telefonunuzda açın ve tarayıcı menüsünden **"Ana Ekrana Ekle"** diyerek uygulama gibi kullanın.

---

## 6. Üretilen Grafikler (`ml_pipeline/artifacts/figures/`)

- `eda_class_distribution.png` — Eğitim kümesi sınıf dağılımı
- `eda_correlation_matrix.png` — 37 öznitelik korelasyon matrisi (yalnızca train)
- `eda_feature_distributions.png` — 6 temel özelliğin duygulara göre dağılımı ve aykırı değerleri
- `regularization_overfitting.png` — `LogisticRegression (C)` ve `RandomForest (max_depth)` aşırı öğrenme analizi
- `cv_vs_test_comparison.png` — 5-katlı CV (`ort ± ss`) ve tekil test karşılaştırması
- `confusion_matrix.png` — Karışıklık matrisi (ham adet + satır bazlı %)
- `roc_pr_curves.png` — Çok sınıflı ROC ve Precision-Recall eğrileri
- `error_analysis_subgroups.png` — Sınıf, parlaklık ve baş açısı alt grup hata analizi
- `permutation_importance.png` — En önemli 15 öznitelik (`permutation_importance`)
- `pdp_ice_top_features.png` — En önemli 2 öznitelik için PDP ve ICE grafikleri
