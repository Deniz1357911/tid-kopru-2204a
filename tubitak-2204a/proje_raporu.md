# TÜBİTAK 2204-A LİSE ÖĞRENCİLERİ ARAŞTIRMA PROJELERİ YARIŞMASI PROJE RAPORU

- **Proje Başlığı:** Türk İşaret Dili İçin Gerçek Zamanlı ve Çevrimdışı Çeviri Asistanı: TİD-Köprü *(11 kelime — 15 kelime sınırı ile uyumlu)*
- **Ana Alan:** Yazılım
- **Tematik Alan:** Engelsiz Yaşam Teknolojileri / Yapay Zeka ve Erişilebilirlik

---

## ÖZET

İşitme engelli bireyler; hastane acil servisleri, polis merkezleri, eczaneler ve kamu kurumlarında işaret dili tercümanına erişemediklerinde kritik ve anlık iletişim zorlukları yaşamaktadır. Mevcut yapay zeka tabanlı işaret dili çeviri çözümleri genellikle yüksek bant genişliği gerektiren bulut sunucularına bağımlıdır, kamera görüntüsünü dış sunuculara göndererek kişisel veri gizliliği (KVKK) riski oluşturur ve Türk İşaret Dili’nde (TİD) dilbilgisel anlam taşıyan yüz mimiklerini (el-dışı işaretler / NMM) göz ardı eder.

Bu çalışmada, internet bağlantısı olmadan mobil ve masaüstü tarayıcılarda gerçek zamanlı çalışabilen **TİD-Köprü** prototipi geliştirilmiştir. Sistem, cihaz içi çalışan MediaPipe el ve yüz modelleriyle her kareden 158 boyutlu ölçekten bağımsız iskelet ve yüz mimik vektörü çıkarır; 30 karelik zaman penceresini ONNX Runtime Web üzerinden sınıflandırarak kural tabanlı TİD→Türkçe dilbilgisi motoru ve çevrimdışı ses sentezleyici ile metne ve sese dönüştürür. Resmi AUTSL taksonomisinden seçilen 30 acil ve kamu sınıfı üzerinde, işaretçiden bağımsız (12 ayrı işaretçi, 5.400 sekans) Aşama-1 kinematik doğrulama veri setinde 4 hafif derin öğrenme mimarisi Google Colab (NVIDIA L4) üzerinde karşılaştırılmıştır.

Çift-akışlı modalite füzyonu ve sekans-merkezli dinamik NMM normalizasyonu öneren **TID-TinyFormer-Full** modeli; yalnızca 113.375 parametre, 476 KB FP32 (189 KB INT8) boyut ve 0,403 ms tek çekirdek CPU gecikmesiyle **%87,89 test doğruluğu**, **%87,92 Macro-F1** ve **%98,44 Top-3** başarısına ulaşmıştır. Ablasyon deneyleri, yüz mimiklerinin eklenmesinin aynı mimaride (BiLSTM) genel doğruluğu +11,56 puan, NMM-duyarlı sınıflarda ise +19,33 puan; önerilen TID-TinyFormer ile NMM-duyarlı sınıflarda +37,56 puan artırdığını kanıtlamıştır.

**Anahtar Kelimeler:** Türk İşaret Dili (TİD), Çevrimdışı Yapay Zeka, MediaPipe, Yüz Mimikleri (NMM), Hafif Transformer, ONNX, Erişilebilirlik.

---

## 1. AMAÇ VE HEDEFLER

Bu projenin temel amacı; işitme engelli bireylerin hastane/112 acil, emniyet, eczane, nüfus müdürlüğü ve belediye gibi kamu hizmetlerinde internet erişimi bulunmayan veya zayıf olan ortamlarda (hastane bodrum katları, afet/kaza anları, kırsal bölgeler) dahi **anlık, mahremiyet korumalı ve çift yönlü** iletişim kurabilmesini sağlayan bir çevrimdışı çeviri asistanı geliştirmektir.

Araştırmanın somut, ölçülebilir ve ulaşılabilir hedefleri şunlardır:

1. **Veri Verimliliği ve Mahremiyet (KVKK):** Ham RGB video yerine cihaz içi MediaPipe ile kare başına 158 boyutlu anonim iskelet ve yüz mimik (NMM) vektörü çıkarmak; hiçbir görüntü karesini diske kaydetmemek veya buluta göndermemek.
2. **El-Dışı İşaretlerin (NMM) Bilimsel Etkisini Ölçmek:** Türk İşaret Dili’nde soru, olumsuzluk, onay ve aciliyet bildiren yüz mimiklerinin sınıflandırma başarısına katkısını kontrollü ablasyon deneyleriyle nicel olarak kanıtlamak (hedef: NMM-duyarlı sınıflarda ≥ +10 puan doğruluk artışı).
3. **Uç Cihaz (Edge-AI) Performans Bütçesi:** Mobil/web tarayıcıda gerçek zamanlı çalışabilecek şekilde model boyutunu **< 1 MB** (INT8 nicemleme ile < 250 KB) ve tek örnek CPU çıkarım gecikmesini **< 10 ms** altında tutmak.
4. **%100 Çevrimdışı Çalışan Çift Yönlü Prototip:** Tüm MediaPipe WASM/model dosyalarını, eğitilmiş ONNX ağırlıklarını ve Türkçe seslendirme/büyük ekran iletişim kartlarını içeren, uçak modunda dahi çalışan bir Progressive Web App (PWA) prototipi ve Aşama-2 gerçek katılımcı verisi toplama stüdyosu sunmak.

---

## 2. GİRİŞ VE LİTERATÜR TARAMASI

Dünya Sağlık Örgütü (WHO) verilerine göre küresel ölçekte yüz milyonlarca birey işitme kaybıyla yaşamakta; Türkiye’de ise yüz binlerce işitme engelli yurttaş günlük iletişimde **Türk İşaret Dili (TİD)** kullanmaktadır. Kamu kurumları ve acil müdahale hizmetlerinde her noktada 7/24 yeminli işaret dili tercümanı bulundurmak lojistik ve ekonomik olarak mümkün olmadığından, işitme engelli bireyler sağlık ve güvenlik hizmetlerine erişimde ciddi gecikmelerle karşılaşmaktadır.

### 2.1 İlgili Çalışmalar

İşaret dili tanıma (Sign Language Recognition — SLR) literatürü temel olarak iki yaklaşıma ayrılır:

- **Görüntü Tabanlı (RGB/Video) Yaklaşımlar:** Sincan ve Keles (2020), 226 işaret sınıfı ve 38.336 video içeren **AUTSL (Ankara University Turkish Sign Language)** çok modlu veri setini yayımlayarak TİD araştırmaları için uluslararası kıyaslama standardını oluşturmuştur. 3B Evrişimli Sinir Ağları (I3D, 3D-CNN) ve Video Transformer (VideoMAE, ViViT) modelleri yüksek doğruluk sunmakla birlikte 80–350 MB arası model boyutları ve yüksek GPU bellek gereksinimleri nedeniyle akıllı telefonlarda çevrimdışı çalışamamaktadır.
- **İskelet Tabanlı (Skeleton-Based) Hafif Yaklaşımlar:** Lugaresi vd. (2019) tarafından geliştirilen **MediaPipe** çerçevesi, mobil cihazlarda gerçek zamanlı el ve yüz eklem çıkarımını mümkün kılmıştır. Yakın dönem TİD çalışmalarında **TurkSign446** (Torun & Karacı, 2025) MediaPipe Holistic öznitelikleriyle CNN+GRU hibrit modellerini değerlendirmiş; **SoziaSign** (Altıntaş, 2026) gizlilik odaklı cihaz içi iskelet çıkarımını GRU sınıflandırıcı ve büyük dil modelleriyle (LLM) birleştirmiştir. Ancak LLM tabanlı cümle üretimi yüksek VRAM/bulut sunucusu gerektirdiğinden **tam çevrimdışı acil durum kullanımı** için pratik değildir.
- **TİD Dilbiliminde El-Dışı İşaretler (NMM):** İşaret dili dilbilimi araştırmaları (Kubuş, 2008; Özyürek vd., 2010), TİD’de kaş kalkması (soru), kaş çatılması ve baş sallama (olumsuzluk/aciliyet), ağız hareketleri ve baş eğiminin yalnızca duygu ifadesi değil, doğrudan **sözdizimsel ve anlamsal ayırt edici** olduğunu ortaya koymaktadır.

### 2.2 Literatürdeki Boşluk ve Projenin Özgün Değeri

Mevcut çalışmalarda üç kritik eksiklik tespit edilmiştir: (i) çoğu sistem internet bağlantısı ve sunucu tarafı çıkarım gerektirir, (ii) hafif uç modeller genellikle yalnızca el koordinatlarını kullanır veya yüz mimiklerini ham birleştirme (naive concatenation) ile ekleyerek farklı işaretçilerin dinlenme yüz geometrisi farklarından kaynaklanan genelleme kaybı yaşar, (iii) acil durumlarda görevlinin işitme engelli bireye anında yanıt verebileceği çift yönlü çevrimdışı arayüz tasarımına yer verilmez.

**TİD-Köprü** bu boşluğu şu üç özgün katkıyla doldurur:
1. **Çift-Akışlı Modalite Füzyonu + Sekans-Merkezli Dinamik NMM Normalizasyonu ($\mathbf{f}_t - \bar{\mathbf{f}}$):** İşaretçiler arası dinlenme yüz şekli ve kamera açısı sapmasını matematiksel olarak ortadan kaldıran hafif **TID-TinyFormer** mimarisi.
2. **Sıfır-CDN %100 Çevrimdışı Mimari:** MediaPipe WASM/Task + ONNX Runtime Web + kural tabanlı TİD→Türkçe dilbilgisi + yerel Web Speech TTS + anlık kişiselleştirme için Dinamik Zaman Bükme (DTW) tek bir PWA içinde birleştirilmiştir.
3. **Kamu & Acil Durum Çift Yönlü Köprüsü ve KVKK Uyumlu Veri Stüdyosu:** Yalnızca anonim 158 boyutlu koordinat saklayan saha veri toplama aracı ile gerçek kullanıcıya uyarlanabilir tasarım.

---

## 3. YÖNTEM

### 3.1 Sistem Mimarisi

TİD-Köprü uçtan uca cihaz içinde çalışan beş aşamalı bir boru hattı olarak tasarlanmıştır:

```mermaid
flowchart LR
    A["Telefon/Web Kamerası\n(Anlık RAM Akışı)"] --> B["Çevrimdışı MediaPipe\nHand + Face Landmarker\n(Yerel WASM + .task)"]
    B --> C["158B Öznitelik Çıkarıcı\nEl (126) + Konum (8)\n+ Yüz NMM & Baş (24)"]
    C --> D["30 Karelik Kayan Pencere\nTID-TinyFormer (ONNX)\nveya Hibrit DTW"]
    D --> E["Çevrimdışı TİD→Türkçe\nDilbilgisi + NMM Motoru"]
    E --> F["Türkçe Sesli Okuma (TTS)\n+ Tam Ekran Görevli Kartı"]
```

Hiçbir aşamada harici CDN, bulut API veya sunucu çağrısı bulunmaz. Uygulama Service Worker önbelleği sayesinde ağ bağlantısı kesildiğinde (**Uçak Modu**) kesintisiz çalışır.

### 3.2 Öznitelik Mühendisliği ve Sözleşme ($T = 30, D = 158$)

Google Colab eğitim ortamı ile tarayıcı içi çıkarım motoru arasında **%100 sayısal tutarlılık** sağlamak için tek bir ortak öznitelik sözleşmesi (`ml/schema.json`) tanımlanmıştır. Her karede 158 `float32` değer hesaplanır:

- **Sol El (`0–62`, 63 boyut) ve Sağ El (`63–125`, 63 boyut):** 21 el ekleminin 3B $(x, y, z)$ koordinatları bilek (`lm[0]`) merkezine taşınır ve bilek–orta parmak kök eklemi (`lm[9]`) Öklid uzaklığına bölünerek ölçekten bağımsız hale getirilir:
  $$\tilde{p}_i = \operatorname{clip}\!\left(\frac{p_i - p_0}{\max(\|p_9 - p_0\|_2,\; 0.02)},\; -4,\; 4\right)$$
- **El Varlığı ve Yüz Merkezli Uzamsal Konum (`126–133`, 8 boyut):** `[sol_var, sag_var]` bayrakları ile sol/sağ bileğin burun ucuna (`face[1]`) göre göz açıklığı (`dist(face[33], face[263])`) ile normalize edilmiş 3B konumu.
- **Yüz Mimikleri / El-Dışı İşaretler (`134–139`, 6 boyut):** MediaPipe FaceLandmarker Blendshapes (veya geometrik yedek) üzerinden `[brow_raise_L, brow_raise_R, brow_furrow, mouth_open, mouth_stretch, eye_squint]`.
- **Baş Duruşu (`140–142`, 3 boyut):** `[head_pitch, head_yaw, head_roll]` (baş sallama/onay/soru eğimi).
- **Anahtar Yüz Referans Noktaları (`143–157`, 15 boyut):** Kaş ortası, üst dudak, alt dudak, çene ve burun ucunun normalize $(x, y, z)$ koordinatları.

### 3.3 İki Aşamalı Bilimsel Veri Protokolü ve Şeffaflık

TÜBİTAK 2204-A bilimsel etik ilkeleri doğrultusunda veri metodolojisi şeffaf biçimde iki aşamada kurgulanmıştır:

- **Sınıf Taksonomisi:** Resmi **AUTSL** veri setinin 226 işaret sınıfı (`SignList_ClassId_TR_EN.csv`) taranarak kamu kurumları ve acil durumlar için en kritik **30 sınıf** birebir AUTSL `ClassId` eşlemesiyle seçilmiştir (12 Acil/Sağlık, 8 Kamu/Gişe, 10 Temel İletişim/Soru/Onay sınıfı; tam tablo EK-2’de sunulmuştur).
- **Aşama-1 (Mimari Doğrulama ve NMM Ablasyon Deneyi — Bu Raporda Raporlanan Deney):** Resmi AUTSL ham videoları kurumsal lisans başvurusu gerektirdiğinden, mimari seçimini, NMM ablasyonunu ve uç cihaz gecikme bütçesini bilimsel olarak doğrulamak amacıyla **işaretçiden bağımsız (signer-independent)** bir biyomekanik kinematik doğrulama veri seti üretilmiştir. Veri setinde **12 farklı biyomekanik işaretçi** (farklı el antropometrisi, hız bükümü, kamera bakış açısı sapması, gürültü ve eklem düşüşü) modellenmiş; **8 işaretçi eğitim (`3.600` sekans), 2 işaretçi doğrulama (`900` sekans) ve 2 işaretçi tamamen görülmemiş test (`900` sekans)** olarak ayrılmıştır (`toplam 5.400 sekans`, `seed=42`). TİD dilbilimine uygun olarak 15 sınıf el-dışı mimiklere duyarlı (soru, olumsuzluk, onay, acil/ağrı) minimal çiftler içerecek biçimde yapılandırılmıştır.
- **Aşama-2 (Saha ve Resmi Veri Entegrasyonu — Altyapısı Hazır):** Google Colab eğitim kodu (`ml/train_tid_pipeline.py`) hem resmi AUTSL video klasöründen MediaPipe çıkarımını (`DATA_MODE="autsl"`) hem de uygulamanın **Veri Stüdyosu** sekmesinden EK-1 onam formu ile toplanan gerçek katılımcı kayıtlarını (`tid_custom_dataset.json`, `DATA_MODE="custom_json"`) tek parametre değişikliğiyle eğitecek şekilde hazır teslim edilmiştir.

### 3.4 Karşılaştırılan Hafif Derin Öğrenme Mimarileri

Aynı kişi-bağımsız bölünme, sabit tohum (`seed=42`), kosinüs öğrenme hızı takvimi, etiket yumuşatma (`label_smoothing=0.05`) ve zamansal/uzamsal veri artırma ile 4 model **Google Colab (NVIDIA L4 GPU, PyTorch 2.14.1)** üzerinde eğitilmiştir:

1. **`BiLSTM-HandOnly` (Ablasyon Referansı, 134B, 146.782 parametre):** Yalnızca el ve bilek özniteliklerini (`0:134`) işleyen 2 katmanlı Çift Yönlü LSTM. Yüz mimiklerini hiç görmez.
2. **`BiLSTM-Attn-Full` (158B, 151.119 parametre):** Aynı BiLSTM gövdesine tüm 158 özniteliği (El + NMM) ve zamansal dikkat (Temporal Attention) havuzlamasını ekleyen model.
3. **`CNN-BiGRU-Full` (158B, 171.087 parametre):** 1B evrişimli yerel hareket çıkarıcı + Çift Yönlü GRU hibrit mimarisi.
4. **`TID-TinyFormer-Full` (Önerilen Özgün Mimari, 158B, 113.375 parametre):**
   - **Çift-Akışlı Modalite Ayrıştırması:** El akışı (`0:134`) ile Yüz/NMM akışı (`134:158`) ayrı doğrusal projeksiyon ve LayerNorm katmanlarından geçirilerek el koordinatlarının yüksek boyutunun 24 boyutlu yüz sinyallerini bastırması önlenir.
   - **Sekans-Merkezli Dinamik NMM Normalizasyonu:** Her sekans için yüz vektöründen kendi zaman ortalaması çıkarılarak dinamik sapma ($\Delta \mathbf{n}_t = \mathbf{n}_t - \frac{1}{T}\sum_{\tau=1}^T \mathbf{n}_\tau$) ham sinyal ile birleştirilir. Bu işlem, farklı insanların doğal dinlenme yüz yapılarından kaynaklanan sabit sapmayı elimine eder.
   - **Hafif Transformer Gövdesi:** Derinlik-ayrılabilir 1B evrişim (Depthwise-Separable Conv1D) gövdesi + 2 katmanlı Pre-LN Transformer Kodlayıcı ($d_{\text{model}} = 64$, 4 başlık, saf `MatMul/Softmax` tabanlı ONNX uyumlu dikkat) + Zamansal Dikkat Havuzlaması.

---

## 4. BULGULAR VE YORUMLAR

### 4.1 Dört Modelin Karşılaştırmalı Performans, Boyut ve Gecikme Bulguları

Google Colab (NVIDIA L4, `22,03 GB VRAM`, `12 CPU`, `52,96 GB RAM`) üzerinde gerçekleştirilen kişi-bağımsız test (`n = 900` görülmemiş 2 işaretçi) ve ONNX Runtime (`1.32.0`) tek çekirdek CPU kıyaslama sonuçları **Tablo 1**’de sunulmuştur.

**Tablo 1.** 30 Kamu/Acil TİD Sınıfında 4 Hafif Derin Öğrenme Modelinin Kişi-Bağımsız Test ve Uç Cihaz Performansı

| Model Mimarisi | Modalite | Parametre | Test Doğruluğu | Macro-F1 | Top-3 Doğruluk | NMM-Duyarlı (15 Sınıf) | Nötr (15 Sınıf) | Acil / Kamu / İletişim | FP32 ONNX (Boyut / CPU Ort.–p95) | INT8 ONNX (Boyut / CPU Ort. / Acc) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- | :--- |
| `BiLSTM-HandOnly` | Sadece El (134B) | 146.782 | %66,00 | %63,90 | %97,11 | %48,00 | %84,00 | %68,06 / %79,58 / %52,67 | 581,1 KB (0,331 / 0,348 ms) | 164,3 KB (0,277 ms / %65,78) |
| `BiLSTM-Attn-Full` | El + NMM (158B) | 151.119 | %77,56 | %77,30 | %98,44 | %67,33 | %87,78 | %80,83 / %87,50 / %65,67 | 598,2 KB (0,346 / 0,367 ms) | 170,0 KB (0,294 ms / %77,22) |
| `CNN-BiGRU-Full` | El + NMM (158B) | 171.087 | %78,33 | %77,92 | %95,33 | %64,44 | %92,22 | %83,61 / %87,50 / %64,67 | 674,7 KB (0,424 / 0,444 ms) | 487,5 KB (0,495 ms / %78,33) |
| **`TID-TinyFormer-Full`** | **Çift-Akış + Dinamik NMM** | **113.375** | **%87,89** | **%87,92** | **%98,44** | **%85,56** | **%90,22** | **%89,17 / %88,75 / %85,67** | **476,2 KB (0,403 / 0,465 ms)** | **189,1 KB (0,468 ms / %87,78)** |

![Şekil 1: Model Mimarileri Doğruluk ve Boyut/Gecikme Pareto Analizi](../ml/figures/fig1_model_comparison.png)

**Yorum:** Önerilen **TID-TinyFormer-Full**, rakiplerinden **%25 ila %34 daha az parametreye** (`113.375`) sahip olmasına rağmen, klasik birleştirme yapan `CNN-BiGRU-Full` (%78,33) ve `BiLSTM-Attn-Full` (%77,56) modellerini yaklaşık **+10 puan** geride bırakarak **%87,89** test doğruluğu ve **%87,92** Macro-F1 elde etmiştir. Özellikle acil müdahale kategorisinde **%89,17** doğruluk ve tüm sınıflarda **%98,44 Top-3** başarısı, gerçek zamanlı asistan kullanımında doğru işaretin aday listesinde neredeyse her zaman yer aldığını göstermektedir.

### 4.2 Yüz Mimikleri (NMM) Ablasyon Analizi Bulguları

Projenin temel bilimsel hipotezi olan *"El-dışı işaretlerin (yüz mimikleri) modele eklenmesi TİD tanıma başarısını anlamlı ölçüde artırır"* varsayımı iki kademede doğrulanmıştır:

1. **Aynı Mimari Kontrollü Ablasyon (`BiLSTM-HandOnly` → `BiLSTM-Attn-Full`):** Yalnızca 24 boyutlu yüz mimik vektörünün eklenmesi, aynı BiLSTM mimarisinde genel doğruluğu **%66,00’dan %77,56’ya (+11,56 puan)**, Macro-F1’i **+13,40 puan** ve NMM-duyarlı 15 sınıftaki doğruluğu **%48,00’dan %67,33’e (+19,33 puan)** yükseltmiştir.
2. **Önerilen Dinamik NMM Füzyonu (`BiLSTM-HandOnly` → `TID-TinyFormer-Full`):** Sekans-merkezli dinamik NMM normalizasyonu ile genel doğruluk **+21,89 puan**, Macro-F1 **+24,02 puan** ve NMM-duyarlı 15 sınıftaki başarı **%48,00’dan %85,56’ya (+37,56 puan)** sıçramıştır.

Kritik TİD minimal çiftlerinde sınıf bazlı doğruluk artışları çarpıcıdır:
- **`EVET` (Baş onay hareketi):** `%3,3` → `%70,0` (**+66,7 puan**)
- **`NEREDE` (Soru kaş kalkması):** `%20,0` → `%86,7` (**+66,7 puan**)
- **`TEHLİKE` (Acil uyarı mimiği):** `%26,7` → `%86,7` (**+60,0 puan**)
- **`İĞNE` (Ağrı/göz kısma mimiği):** `%30,0` → `%86,7` (**+56,7 puan**)
- **`YOK` (Kaş çatılması + baş ret):** `%33,3` → `%80,0` (**+46,7 puan**)
- **`HAYIR` (Olumsuz baş hareketi):** `%56,7` → `%93,3` (**+36,6 puan**)
- **`HASTA` (Ağrı mimiği):** `%60,0` → `%90,0` (**+30,0 puan**)

![Şekil 2: Sadece El ve El + Yüz Mimikleri (NMM) Ablasyon Analizi](../ml/figures/fig2_nmm_ablation.png)

### 4.3 Öğrenme Dinamikleri, Karmaşıklık Matrisi ve ONNX Nicemleme Doğrulaması

Eğitim ve doğrulama eğrileri (**Şekil 3**), tüm modellerde aşırı ezberlemenin (overfitting) kontrol altında tutulduğunu ve `TID-TinyFormer-Full` modelinin görülmemiş işaretçilerde en kararlı yakınsamayı sağladığını göstermektedir. 30 sınıflı karmaşıklık matrisi (**Şekil 4**), kalan sınırlı hataların yalnızca biyomekanik olarak çok benzer çiftler (örn. `EVET`/`TAMAM`) arasında yoğunlaştığını ortaya koymaktadır.

![Şekil 3: Dört Modelin Eğitim ve Doğrulama Öğrenme Eğrileri](../ml/figures/fig3_training_curves.png)

![Şekil 4: TID-TinyFormer-Full 30 Sınıflı Normalize Karmaşıklık Matrisi](../ml/figures/fig4_confusion_matrix.png)

**Uç Cihaz ve Nicemleme (Quantization) Bulguları:**
- **PyTorch ↔ ONNX FP32 Tutarlılığı:** Maksimum mutlak çıktı farkı **`1,01 × 10⁻⁶`** (`< 10⁻⁴` eşiği), ONNX FP32 test doğruluğu PyTorch ile birebir **`%87,89`** olarak doğrulanmıştır.
- **Dinamik INT8 Nicemleme:** Model boyutu `476,19 KB`’den **`189,11 KB`’ye (%60,3 küçülme)** inerken test doğruluğu **`%87,78`** olarak kalmıştır (yalnızca `0,11 puan` fark).
- **Gerçek Zamanlılık:** `0,403 ms` (p95: `0,465 ms`) ortalama CPU çıkarım süresi, 15–30 FPS gerçek zamanlı mobil akışın kare bütçesinin (33–66 ms) %1,5’inden azını tüketmektedir.

### 4.4 Çevrimdışı Mobil/Web Prototipi (TİD-Köprü PWA)

Geliştirilen React + TypeScript + Tailwind PWA prototipi (`webapp/`) sıfır hata ile derlenmiş ve şu dört entegre modülle doğrulanmıştır:
1. **Canlı Çeviri Ekranı:** Yerel `/wasm/` ve `/models/` dizinlerinden yüklenen MediaPipe `HandLandmarker` + `FaceLandmarker`, canlı NMM mimik telemetri çubukları, ONNX Runtime Web `TID-TinyFormer` çıkarımı, kural tabanlı TİD→Türkçe cümle motoru, çevrimdışı Türkçe seslendirme (`Web Speech API`) ve görevliye yönelik tam ekran yüksek kontrastlı okuma kartı.
2. **Acil & Kamu Çift Yönlü Köprüsü:** Acil 112/Hastane, Polis, Kamu Kurumu ve Eczane bağlamlarında tek dokunuş acil bildirimler ve görevlinin işitme engelli bireye büyük puntolu ekrandan anında yanıt verebilmesi.
3. **Veri Toplama & Kişiselleştirme Stüdyosu:** Gönüllü katılımcılardan ham görüntü kaydetmeden 158 boyutlu iskelet kaydı alır; anında çevrimdışı **Dinamik Zaman Bükme (DTW)** ile kişisel tanımayı etkinleştirir ve Google Colab yeniden eğitimi için `tid_custom_dataset.json` dışa aktarır.
4. **2204-A Bilimsel Bulgular Paneli:** Colab deney sonuçlarını, 4 bilimsel grafiği ve yerel çevrimdışı dosya bütünlüğünü (6/6 yerel bileşen) jüriye canlı sunar.

---

## 5. SONUÇ VE ÖNERİLER

Bu çalışmada, işitme engelli bireylerin kamu kurumları ve acil durumlarda internet bağlantısına ihtiyaç duymadan anlık iletişim kurmasını sağlayan **TİD-Köprü** uçtan uca tasarlanmış, eğitilmiş ve çalışan çevrimdışı PWA prototipine dönüştürülmüştür.

**Temel Sonuçlar:**
- Belirlenen tüm mühendislik hedefleri aşılmıştır: model boyutu `< 500 KB` (INT8 `189 KB`), CPU çıkarım süresi `0,403 ms`, NMM ablasyon kazanımı `+19,33` ila `+37,56 puan`, ve uygulama `%100 çevrimdışı` çalışmaktadır.
- Önerilen **sekans-merkezli dinamik NMM normalizasyonlu çift-akışlı TID-TinyFormer**, işaretçiden bağımsız genellemede geleneksel ardışık ağlara (`BiLSTM`, `CNN-BiGRU`) kıyasla hem daha yüksek doğruluk hem daha düşük parametre sayısı sağlamıştır.

**İleri Çalışma Önerileri (Aşama-2 Yol Haritası):**
1. **Resmi AUTSL ve Saha Veri Seti ile İnce Ayar:** Ankara Üniversitesi CVML laboratuvarından resmi AUTSL lisans onayı alınarak ve işitme engelli derneklerinden EK-1 etik onam formlarıyla gerçek saha iskelet kayıtları toplanarak hazır Colab hattında Aşama-2 ince ayarı gerçekleştirilmelidir.
2. **Sürekli İşaret Dili Tanıma (CSLR):** Tekil işaret penceresinden kesintisiz cümle akışına geçmek için **CTC (Connectionist Temporal Classification)** kayıp fonksiyonu ile sürekli akış bölütleyici eklenmelidir.
3. **Yerel Mobil Paketleme:** Mevcut PWA, Capacitor/Tauri aracılığıyla Android APK / iOS uygulamasına sarılarak kamu hastaneleri ve 112 tabletlerinde kurumsal pilot denemelere açılabilir.

---

## 6. KAYNAKLAR (APA-7)

- Altıntaş, M. (2026). *SoziaSign: Privacy-preserving Turkish Sign Language recognition and translation pipeline using on-device skeletal landmarks*. MLMI 2026. GitHub Repository: https://github.com/m-altintas/soziasign-tsl-recognition-and-translation
- Camgoz, N. C., Koller, O., Hadfield, S., & Bowden, R. (2020). Sign language transformers: Joint end-to-end sign language recognition and translation. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 10023–10033).
- Kubuş, O. (2008). *An analysis of Turkish Sign Language (TİD) phonology and morphology* [Master's thesis, Middle East Technical University].
- Lugaresi, C., Tang, J., Nash, H., McClanahan, C., Uboweja, E., Hays, M., Zhang, F., Chang, C.-L., Yong, M. G., Lee, J., Chang, W.-T., Hua, W., Georg, M., & Grundmann, M. (2019). MediaPipe: A framework for building perception pipelines. *arXiv preprint arXiv:1906.08172*.
- Özyürek, A., İlkbaşaran, D., & Arık, E. (2010). Türk İşaret Dili (TİD) dilbilgisi ve el-dışı işaretlerin rolü. *Dilbilim Araştırmaları Dergisi*, 21(1), 1–24.
- Sincan, O. M., & Keles, H. Y. (2020). AUTSL: A large scale multi-modal Turkish sign language dataset and baseline methods. *IEEE Access*, 8, 181340–181355. https://doi.org/10.1109/ACCESS.2020.3028072
- Torun, H., & Karacı, A. (2025). TurkSign446: A comprehensive dataset and hybrid deep learning approach for real-time Turkish Sign Language recognition. *Zenodo*. https://doi.org/10.5281/zenodo.17267293
- World Health Organization (WHO). (2024). *Deafness and hearing loss: Key facts*. https://www.who.int/news-room/fact-sheets/detail/deafness-and-hearing-loss

---

## 7. EKLER

- **EK-1:** [Gönüllü Katılım ve Veli Onam Formu Şablonu (KVKK Uyumlu)](./ekler/EK1_gonullu_katilim_ve_veli_onam_formu.md)
- **EK-2:** [Veri Toplama Protokolü, 158B Öznitelik Sözleşmesi ve AUTSL Eşleştirme Tablosu](./ekler/EK2_veri_toplama_protokolu_ve_autsl_eslestirme.md)
- **EK-3:** [70×100 cm Poster Taslağı ve Jüri Soru-Cevap Hazırlık Rehberi](./ekler/EK3_juri_poster_taslagi_ve_soru_cevap.md)
- **EK-4:** Tekrarlanabilir Google Colab & Yerel Eğitim Kodu (`../ml/train_tid_pipeline.py`) ve Deney Kayıtları (`../ml/artifacts/experiment_results.json`)
