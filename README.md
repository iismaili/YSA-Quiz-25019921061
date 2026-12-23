# MNIST El Yazısı Rakam Tanıma – Yapay Sinir Ağı (YSA)

## Öğrenci Bilgileri

- **Ad Soyad:** İsmail Şaban Yıldırım
- **Öğrenci Numarası:** 25019921061

---

## Projenin Adı ve Amacı

**Proje Adı:** MNIST El Yazısı Rakam Tanıma (Yapay Sinir Ağı Uygulaması)

**Amaç:** Bu projenin amacı, MNIST el yazısı rakam veri setini kullanarak `0`–`9` arasındaki el yazısıyla yazılmış rakamları yüksek doğrulukla sınıflandırabilen çok katmanlı bir Yapay Sinir Ağı (YSA / MLP) modeli geliştirmek, eğitmek, test etmek ve elde edilen sonuçları görselleştirerek yorumlamaktır.

---

## Kullanılan Veri Seti

- **Veri Seti:** MNIST (Modified National Institute of Standards and Technology)
- **Görüntü Boyutu:** `28 × 28` piksel, tek kanallı (gri tonlamalı)
- **Sınıf Sayısı:** 10 sınıf (`0, 1, 2, 3, 4, 5, 6, 7, 8, 9`)
- **Eğitim Seti:** `60.000` görüntü (`(60000, 28, 28)`) ve `60.000` etiket (`(60000,)`)
- **Test Seti:** `10.000` görüntü (`(10000, 28, 28)`) ve `10.000` etiket (`(10000,)`)
- **Ön İşleme:** Piksel değerleri `[0, 255]` aralığından `255.0` değerine bölünerek `[0.0, 1.0]` aralığına normalize edilmiştir.

![MNIST Eğitim Veri Setinden 5 Örnek Görüntü](outputs/ornek_goruntuler.png)

---

## Kullanılan Teknolojiler ve Kütüphaneler

- **Python** (3.12)
- **TensorFlow / Keras** (`tensorflow-cpu 2.22.1`, `keras 3.16.0`) – Model oluşturma, eğitim ve değerlendirme
- **NumPy** (`2.5.5`) – Sayısal dizi işlemleri
- **Matplotlib** (`3.11.2`) – Örnek görüntülerin, eğitim grafiklerinin ve tahmin sonuçlarının görselleştirilmesi
- **Jupyter Notebook** (`.ipynb`) ve Python betiği (`.py`)

---

## Model Mimarisi ve Eğitim Parametreleri

### Model Mimarisi (`MNIST_YSA_Modeli`)

| Katman Adı | Katman Tipi | Aktivasyon | Çıkış Boyutu | Parametre Sayısı |
| :--- | :--- | :--- | :--- | ---: |
| `giris_katmani` | Input | - | `(None, 28, 28)` | 0 |
| `duzlestirme_katmani` | Flatten | - | `(None, 784)` | 0 |
| `gizli_katman_1` | Dense (128 nöron) | ReLU | `(None, 128)` | 100.480 |
| `gizli_katman_2` | Dense (64 nöron) | ReLU | `(None, 64)` | 8.256 |
| `cikis_katmani` | Dense (10 nöron) | Softmax | `(None, 10)` | 650 |

- **Toplam Parametre Sayısı:** `109.386` (Tamamı eğitilebilir)

### Eğitim Parametreleri

- **Optimizer:** Adam
- **Loss Function:** `sparse_categorical_crossentropy` (etiketler tam sayı formatında olduğu için çok sınıflı sınıflandırmaya en uygun kayıp fonksiyonu)
- **Değerlendirme Metriği:** Accuracy
- **Epoch Sayısı:** `5`
- **Batch Size:** `64`
- **Rastgelelik Tohumu (Seed):** `42` (tekrarlanabilirlik için)

---

## Eğitim ve Test Sonuçları (Modelin Başarı Oranı)

### Epoch Bazlı Eğitim Performansı

| Epoch | Eğitim Kaybı (Loss) | Eğitim Doğruluğu (Accuracy) |
| :---: | :---: | :---: |
| 1 / 5 | 0.2750 | %92.08 (`0.9208`) |
| 2 / 5 | 0.1155 | %96.49 (`0.9649`) |
| 3 / 5 | 0.0797 | %97.60 (`0.9760`) |
| 4 / 5 | 0.0596 | %98.19 (`0.9819`) |
| 5 / 5 | 0.0447 | %98.69 (`0.9869`) |

### Test Veri Seti Sonuçları

- **Test Doğruluğu (Test Accuracy):** **%97.57** (`0.9757`)
- **Test Kaybı (Test Loss):** **0.0833**

![Model Eğitim Süreci Grafikleri](outputs/egitim_grafikleri.png)

### Test Veri Setinden 5 Örnek Tahmin Sonucu

| Test İndeksi | Gerçek Etiket | Model Tahmini | Güven Oranı | Durum |
| :---: | :---: | :---: | :---: | :---: |
| 0 | 7 | 7 | %99.95 | Doğru |
| 1 | 2 | 2 | %99.98 | Doğru |
| 2 | 1 | 1 | %99.85 | Doğru |
| 3 | 0 | 0 | %100.00 | Doğru |
| 4 | 4 | 4 | %99.95 | Doğru |

![Test Veri Setinden 5 Görüntü İçin Model Tahminleri](outputs/test_tahminleri.png)

Detaylı metin çıktıları [`outputs/egitim_ve_test_sonuclari.txt`](outputs/egitim_ve_test_sonuclari.txt) ve [`outputs/tahmin_sonuclari.txt`](outputs/tahmin_sonuclari.txt) dosyalarında yer almaktadır.

---

## Aşama 5 – Sonuçların Yorumlanması

### 1. Görüntüleri neden normalize ettiniz?

MNIST veri setindeki piksel parlaklık değerleri ham hâlde `0` ile `255` arasında değişmektedir. Bu değerleri `255.0`’a bölerek `[0.0, 1.0]` aralığına ölçeklemek, tüm giriş özelliklerinin aynı küçük ölçekte olmasını sağlar. Büyük sayısal girdilerle eğitim yapıldığında gradyan değerleri çok büyüyebilir, ağırlık güncellemeleri dengesizleşebilir ve modelin öğrenme süreci yavaşlayabilir. Normalizasyon sayesinde kayıp fonksiyonu daha düzgün ve hızlı bir şekilde minimuma yaklaşır, Adam optimizasyon algoritması daha kararlı çalışır ve modelin doğruluk oranı artar.

### 2. Çıkış katmanında neden 10 nöron kullandınız?

MNIST probleminde amaç, verilen bir el yazısı görüntüsünün `0, 1, 2, 3, 4, 5, 6, 7, 8, 9` rakamlarından hangisine ait olduğunu belirlemektir; yani toplamda **10 ayrı sınıf** bulunmaktadır. Çok sınıflı sınıflandırma modellerinde çıkış katmanındaki her bir nöron bir sınıfa karşılık gelir. Bu nedenle her rakam sınıfı için ayrı bir çıkış skoru ve olasılık değeri üretebilmek adına çıkış katmanında 10 nöron kullanılmıştır.

### 3. Softmax aktivasyon fonksiyonunun görevi nedir?

Softmax aktivasyon fonksiyonu, çıkış katmanındaki nöronların ürettiği ham sayısal skorları (logitleri) her biri `0` ile `1` arasında değer alan ve **toplamları 1’e eşit** olan bir olasılık dağılımına dönüştürür. Böylece çıkış vektöründeki her eleman, giriş görüntüsünün ilgili rakama ait olma olasılığını ifade eder. En yüksek olasılık değerine sahip sınıf, modelin nihai tahmini olarak seçilir.

### 4. 60.000 eğitim örneği, 64 batch size ve 5 epoch için bir epoch içerisindeki ve toplam iterasyon sayısını hesaplayınız.

- **Bir epoch içerisindeki iterasyon sayısı:**
  $$\frac{60.000}{64} = 937{,}5$$
  İlk `937` batch’te $937 \times 64 = 59.968$ örnek işlenir; geriye kalan $60.000 - 59.968 = 32$ örnek ise son eksik batch’i oluşturur. Son eksik batch’in de işlendiği kabul edildiğinden yukarı yuvarlanır:
  $$\text{Bir epoch’taki iterasyon sayısı} = \lceil 937{,}5 \rceil = \mathbf{938}$$

- **5 epoch için toplam iterasyon sayısı:**
  $$\text{Toplam iterasyon sayısı} = 938 \times 5 = \mathbf{4.690}$$

### 5. Modelinizin başarı oranı nedir? Modelinizin performansını artırmak için neler yapılabilir?

Modelimiz 5 epoch sonunda eğitim veri setinde **%98.69**, hiç görmediği test veri setinde ise **%97.57** doğruluk oranına (Test Kaybı: `0.0833`) ulaşmıştır.

Modelin performansını daha da artırmak için şu yöntemler uygulanabilir:
- **Evrişimli Sinir Ağı (CNN) kullanmak:** Tam bağlantılı (Dense) katmanlar görüntüyü düzleştirirken pikseller arası uzamsal komşuluk bilgisini kaybeder. `Conv2D` ve `MaxPooling2D` katmanları içeren bir CNN mimarisi ile MNIST doğruluğu %99’un üzerine taşınabilir.
- **Epoch sayısını artırmak ve Early Stopping eklemek:** Daha fazla epoch ile eğitim yapıp doğrulama kaybı iyileşmediğinde eğitimi durdurarak hem daha yüksek doğruluk hem de aşırı öğrenmeden korunma sağlanabilir.
- **Dropout ve Batch Normalization eklemek:** Gizli katmanlar arasına `Dropout` ekleyerek aşırı öğrenme (overfitting) azaltılabilir; `BatchNormalization` ile eğitim daha kararlı hâle getirilebilir.
- **Veri artırma (Data Augmentation):** Eğitim görüntülerine küçük açılı döndürme, kaydırma veya yakınlaştırma uygulanarak modelin farklı el yazısı biçimlerine karşı genelleme gücü artırılabilir.
- **Hiperparametre optimizasyonu:** Öğrenme oranı (learning rate) planlaması (`ReduceLROnPlateau`), farklı gizli katman/nöron sayıları ve farklı batch size değerleri denenerek daha yüksek başarı elde edilebilir.

---

## Proje Dosya Yapısı

```text
.
├── mnist_ysa.py                        # Tüm aşamaları çalıştıran Python kaynak kodu
├── mnist_ysa.ipynb                     # Çıktıları ve grafikleri içeren Jupyter Notebook
├── requirements.txt                    # Gerekli Python kütüphaneleri
├── outputs/
│   ├── ornek_goruntuler.png            # Eğitim setinden 5 örnek görüntü
│   ├── egitim_grafikleri.png           # Eğitim doğruluğu ve kayıp grafikleri
│   ├── test_tahminleri.png             # Test setinden 5 örnek tahmin görseli
│   ├── egitim_ve_test_sonuclari.txt    # Eğitim ve test metin çıktıları
│   ├── tahmin_sonuclari.txt            # 5 test tahmininin tablo çıktısı
│   └── metrics.json                    # Sayısal metriklerin JSON kaydı
└── README.md                           # Proje dokümantasyonu ve Aşama 5 cevapları
```

---

## Kurulum ve Çalıştırma

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python mnist_ysa.py
```

Alternatif olarak `mnist_ysa.ipynb` dosyası Jupyter Notebook veya Google Colab üzerinde doğrudan açılıp çalıştırılabilir.
