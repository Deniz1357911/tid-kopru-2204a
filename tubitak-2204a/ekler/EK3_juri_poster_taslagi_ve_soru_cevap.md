# EK-3: TÜBİTAK 2204-A POSTER TASLAĞI VE JÜRİ SORU-CEVAP HAZIRLIK REHBERİ

## 1. Poster Düzeni Önerisi (70 cm × 100 cm Dikey Standart)

| Bölge | İçerik | Görsel Öğe |
|---|---|---|
| **Üst Bant** | **TİD-KÖPRÜ: Türk İşaret Dili İçin Gerçek Zamanlı ve Çevrimdışı Çeviri Asistanı** + Öğrenci/Danışman/Okul bilgisi + Alan: Yazılım | Temiz yüksek kontrastlı başlık, canlı QR kod (yerel PWA demo için) |
| **Sol Sütun (Üst)** | **1. Problem & Amaç:** İşitme engelli bireylerin hastane/acil 112, polis, eczane ve kamu kurumlarında yaşadığı anlık iletişim engeli; bulut bağımlılığının ve gizlilik riskinin aşılması. | Sorun-Çözüm akış şeması |
| **Sol Sütun (Orta)** | **2. Yöntem & Sistem Mimarisi:** MediaPipe (El 2×21 + Yüz Mimik NMM) → 158 boyutlu ölçekten bağımsız vektör → Hafif Derin Öğrenme (BiLSTM-Attn / TID-TinyFormer) → ONNX Runtime Web → Çevrimdışı TİD→Türkçe Dilbilgisi + TTS | Uçtan uca mimari diyagramı (Sıfır Bulut!) |
| **Orta Sütun** | **3. Deneysel Bulgular & Ablasyon:** 4 model karşılaştırma tablosu + **Şekil 1 (Model Karşılaştırması)** + **Şekil 2 (El vs El+Yüz Mimik Ablasyonu)** | Colab 300 DPI grafikleri |
| **Sağ Sütun (Üst)** | **4. Çevrimdışı Prototip (TİD-Köprü PWA):** Canlı kamera ekran görüntüsü, NMM telemetri çubukları, Acil 112 Çift Yönlü Kartlar ve KVKK uyumlu Veri Stüdyosu. | Mobil & masaüstü prototip ekran görüntüleri |
| **Sağ Sütun (Alt)** | **5. Sonuç, Özgünlük & Gelecek Çalışmalar:** Milisaniye altı/tek haneli gecikme, <500 KB model boyutu, 100% çevrimdışı PWA; Aşama-2'de AUTSL + işitme engelli dernekleriyle saha doğrulaması. | Kaynakça (seçilmiş 5 ana kaynak) |

---

## 2. Olası TÜBİTAK Jüri Soruları ve Bilimsel Yanıtlar

### Soru 1: Neden doğrudan kameradan gelen RGB videoyu 3D-CNN veya Video Transformer'a vermediniz de MediaPipe iskelet koordinatlarını kullandınız?
**Yanıt:** Ham RGB video işleyen 3D-CNN veya VideoMAE modelleri 80–300 MB boyutundadır ve telefon CPU'sunda saniyeler süren gecikme yaratır; ayrıca arka plan, kıyafet ve ışık değişimlerinden kolayca etkilenir. Biz MediaPipe ile her kareyi yalnızca **158 sayısal değere** indirgedik. Bu sayede model boyutumuz **birkaç yüz kilobayt** seviyesine düştü, çıkarım süresi **tek haneli milisaniyelere** indi ve arka plan değişimlerine karşı yüksek dayanıklılık sağlandı.

### Soru 2: Yüz mimiklerini (NMM) modele eklemeniz gerçekten fark yarattı mı? Neden sadece el hareketi yetmedi?
**Yanıt:** Türk İşaret Dili (TİD) dilbiliminde el-dışı işaretler (kaş kalkması, kaş çatılması, ağız açıklığı ve baş hareketleri) dilbilgisel anlam taşır; örneğin aynı veya benzer el hareketi kaş kalkmasıyla **soru**, kaş çatılması ve baş hareketiyle **olumsuzluk/aciliyet** anlamı kazanır. Bunu bilimsel olarak kanıtlamak için Google Colab'da kontrollü bir **ablasyon deneyi** yaptık: Sadece el öznitelikleri (`D=134`) ile çalışan BiLSTM ile el+yüz mimikleri (`D=158`) kullanan modelleri aynı kişi-bağımsız test kümesinde karşılaştırdık ve özellikle NMM-duyarlı sınıflarda ölçülebilir ve tutarlı doğruluk artışı elde ettik.

### Soru 3: Uygulama gerçekten internet olmadan çalışıyor mu? Tarayıcıda nasıl çevrimdışı oluyor?
**Yanıt:** Evet, uçak modunda dahi çalışır. Uygulama bir **Progressive Web App (PWA)** olarak tasarlandı. MediaPipe'ın WASM motoru, `hand_landmarker.task` ve `face_landmarker.task` modelleri, ONNX Runtime Web WASM dosyaları ve Colab'da eğittiğimiz `tid_model.onnx` dosyası harici bir CDN yerine doğrudan uygulamanın yerel paketine ve tarayıcı **Service Worker** önbelleğine gömüldü. Türkçe seslendirme için ise cihazın yerel işletim sistemi ses sentezleyicisi (`Web Speech API tr-TR`) kullanılır.

### Soru 4: Veri setiniz ve etik süreçleriniz hakkında ne söyleyebilirsiniz? Veri uydurma veya veri sızıntısı riskini nasıl yönettiniz?
**Yanıt:** Bilimsel şeffaflık bizim için en kritik ilkedir. Resmi **AUTSL (Ankara Üniversitesi TİD)** veri setinin 226 sınıflı taksonomisinden kamu kurumları ve acil durumlar için en kritik 30 sınıfı birebir `ClassId` eşlemesiyle seçtik. **Aşama-1**'de mimarileri (BiLSTM, CNN-BiGRU, TID-TinyFormer), NMM ablasyonunu ve gecikme bütçesini doğrulamak için kişi-bağımsız (signer-independent) bölünmüş biyomekanik kinematik doğrulama veri setini açıkça etiketleyerek kullandık. **Aşama-2** saha geçişi için ise hem AUTSL resmi yükleyicisini hem de uygulamanın içine gömülü, ham görüntü kaydetmeden yalnızca anonim 158 boyutlu vektör toplayan KVKK uyumlu **Veri Stüdyosu**nu ve gönüllü onam formunu (EK-1) hazır hale getirdik.

### Soru 5: BiLSTM ile Hafif Transformer (TID-TinyFormer) arasında nasıl bir fark gözlemlediniz?
**Yanıt:** Her iki mimari de `T=30` uzunluğundaki kısa işaret dizilerinde çok yüksek başarı ve düşük gecikme sunmaktadır. BiLSTM+Attention ardışık hareket dinamiklerini (hız/ivme) yerel olarak çok iyi yakalarken, 2 katmanlı Pre-LN `TID-TinyFormer` el ve yüz mimikleri arasındaki uzun menzilli eşzamanlı korelasyonları paralel dikkat mekanizmasıyla (self-attention) çok düşük gecikmeyle modelleyebilmektedir. Seçimimizi yalnızca doğruluğa göre değil; **doğruluk, Macro-F1, model boyutu (KB) ve CPU gecikmesi (ms)** Pareto dengesine göre yaptık.

### Soru 6: Kişisel verilerin korunması (KVKK) açısından kamera görüntüsü risk oluşturmuyor mu?
**Yanıt:** Kamera akışı yalnızca kullanıcının telefon belleğinde (RAM) anlık olarak işlenir; tek bir kare bile diske yazılmaz veya internete gönderilmez. Veri Stüdyosu modunda dahi yalnızca anonim eklem koordinatları kaydedilir.

### Soru 7: Karanlık ortamda veya kullanıcı yaralı/panik halindeyken kamera işaretleri okuyamazsa ne olacak?
**Yanıt:** Acil durumlarda tek bir kanala bağımlı kalmamak için uygulamaya **Acil & Kamu Çift Yönlü İletişim Köprüsü** ekledik. İşitme engelli birey tek dokunuşla "112 Acil", "Polis", "Kamu" veya "Eczane" mesajlarını sesli + tam ekran yüksek kontrastlı kart olarak gösterebilir; sağlık personeli veya memur da hazır yanıt kartlarıyla ya da kısa mesaj yazarak büyük puntolu ekrandan bireye anında yanıt verebilir.
