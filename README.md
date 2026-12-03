# Trafik Kazası Şiddetinin Sınıflandırılması ve Risk Faktörleri Analizi (UK STATS19)

İstatistik ve Bilgisayar Bilimleri Seminer 2 dersi kapsamında geliştirilmiş; veri ön işleme, 3 aşamalı özellik seçimi, istatistiksel bağımsızlık testleri, çok sınıflı makine öğrenmesi modelleri ve etkileşimli web arayüzünden oluşan uçtan uca veri bilimi ve web uygulaması projesidir.

> **Metodolojik Sınır:** Bu sistem belirli bir konumda kaza olma olasılığını (mutlak kaza riskini) değil, **gerçekleşmiş bir trafik kazasının şiddet sınıfını** (`Slight`, `Serious`, `Fatal`) yol ve çevre koşullarına göre geçmiş kayıtlara dayanarak tahmin eder. İstatistiksel analizler nedensellik değil birliktelik gösterir.

---

## Proje Mimarisi

```text
trafik analizi/
├── data/
│   ├── Accident_Information.csv     # Temel kaza tablosu (2.047.256 kayıt, 2005–2017)
│   └── Vehicle_Information.csv      # Araç tablosu (kapsam dışı bırakıldı)
├── backend/
│   ├── main.py                      # FastAPI sunucusu ve REST API uç noktaları
│   ├── db.py                        # SQLite harita sorgu yardımcısı
│   ├── requirements.txt             # Python bağımlılıkları
│   ├── ml/
│   │   ├── config.py                # Sütun planı, sızıntı elemeleri ve sabitler
│   │   ├── preprocess.py            # Bellek dostu yükleme, temizleme ve SQLite üretimi
│   │   ├── analysis.py              # Keşifsel istatistikler, Ki-Kare ve Cramér's V
│   │   ├── feature_selection.py     # 3 aşamalı özellik seçimi ve ablation analizi
│   │   ├── train.py                 # Zamansal ayrım, sınıf dengeleme, LR/RF/XGBoost eğitimi
│   │   └── run_pipeline.py          # Uçtan uca ML pipeline çalıştırıcısı
│   └── artifacts/                   # Üretilen modeller (.joblib), JSON raporlar ve accidents.db
└── frontend/                        # React + Vite + Tailwind CSS + Recharts + Leaflet
```

---

## Kurulum ve Çalıştırma

### 1. Python Bağımlılıklarının Kurulumu
Proje kök dizininde:
```bash
pip install -r backend/requirements.txt
```

### 2. Veri İşleme, İstatistiksel Analiz ve Model Eğitimi (ML Pipeline)
`data/Accident_Information.csv` üzerinden ön işleme, SQLite oluşturma (`backend/artifacts/accidents.db`), Ki-Kare/Cramér's V istatistikleri, 3 aşamalı özellik seçimi ve 3 modelin (Lojistik Regresyon, Random Forest, XGBoost) eğitimini çalıştırmak için:

```bash
python -m backend.ml.run_pipeline
```

İsteğe bağlı parametreler:
* `--max-train-rows 400000` (Varsayılan `400000` stratified eğitim alt örneklemi; `0` verilirse `2005–2016` havuzundaki tüm `1.917.274` kayıt kullanılır.)
* `--train-start-year 2005 --train-end-year 2016 --test-year 2017`
* `--skip-sqlite` (Mevcut `accidents.db` dosyasını yeniden oluşturmayı atlar.)

### 3. FastAPI Backend Sunucusunu Başlatma
Proje kök dizininden:
```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```
API dokümantasyonu: `http://127.0.0.1:8000/docs`

### 4. React Frontend Uygulamasını Başlatma
Yeni bir terminalde `frontend/` dizinine geçip:
```bash
cd frontend
npm install
npm run dev
```
Ardından tarayıcıda `http://localhost:5173` adresini açın (Vite proxy üzerinden `/api` istekleri otomatik olarak `http://127.0.0.1:8000` adresine yönlendirilir).

---

## Web Uygulaması Bölümleri
1. **Genel Bakış (Dashboard):** Toplam kaza KPI'ları, şiddet sınıflarının dağılımı, yıllık trendler, saatlik ve günlük yoğunluk/şiddet grafikleri.
2. **İstatistiksel Analiz ve Risk Faktörleri:** Hava durumu, yol yüzeyi, ışık, hız limiti, yol türü, kentsel/kırsal alan ve kavşak detayına göre kaza sayısı ve şiddet oranı grafikleri; Ki-Kare bağımsızlık testi ve Cramér's V tablosu.
3. **Kaza Haritası (Leaflet):** SQLite üzerinden şiddet, hava durumu, hız limiti ve yıla göre filtrelenmiş, renk kodlu etkileşimli harita.
4. **Model Karşılaştırma ve Özellik Seçimi:** Lojistik Regresyon, Random Forest ve XGBoost metrik karşılaştırması, Confusion Matrix ısı tablosu, Özellik Önemi grafiği ve 3 aşamalı özellik seçimi raporu.
5. **Kaza Şiddeti Tahmini:** Kullanıcının yol/çevre/zaman koşullarını seçerek gerçek modellerle `Slight / Serious / Fatal` olasılık tahmini alabildiği etkileşimli form.
