# TİD-Köprü — Türk İşaret Dili İçin Gerçek Zamanlı ve Çevrimdışı Çeviri Asistanı

[![TÜBİTAK 2204-A](https://img.shields.io/badge/T%C3%9CB%C4%B0TAK-2204--A-0F766E?style=for-the-badge)](./tubitak-2204a/proje_raporu.md)
[![Çevrimdışı](https://img.shields.io/badge/%C3%87evrimd%C4%B1%C5%9F%C4%B1-%25100%20Yerel%20(S%C4%B1f%C4%B1r%20Bulut)-0F172A?style=for-the-badge)](#cevrimdisi-mimari)
[![ONNX](https://img.shields.io/badge/ONNX-476KB%20FP32%20%7C%20189KB%20INT8-D97706?style=for-the-badge)](#deney-sonuclari)
[![License: MIT](https://img.shields.io/badge/Lisans-MIT-blue?style=for-the-badge)](./LICENSE)

**Problem:** İşitme engelli bireylerin hastane/112 acil servisleri, emniyet birimleri, eczaneler, nüfus müdürlükleri ve belediyeler gibi kamu kurumlarında anlık iletişim zorluğu yaşaması; mevcut bulut tabanlı sistemlerin internet bağlantısına bağımlı olması, kamera görüntüsünü sunucuya göndererek KVKK riski taşıması ve Türk İşaret Dili’ndeki (TİD) yüz mimiklerini (el-dışı işaretler / NMM) ihmal etmesi.

**Çözüm:** **MediaPipe (El 2×21 + Yüz Mimikleri/NMM)** ve özgün hafif derin öğrenme mimarisi (**TID-TinyFormer**) ile kamera görüntüsünü yalnızca cihaz belleğinde (RAM) işleyen, **internet bağlantısı olmadan (Uçak Modu dahil)** `0,40 ms` gecikmeyle Türkçe metne, sese ve yüksek kontrastlı tam ekran görevli kartına dönüştüren bütünleşik **mobil/web PWA + Windows kurulum paketi**.

---

## Hızlı İndirme (GitHub Releases — v1.0.0)

Tüm bileşenleri otomatik indirip kuran derlenmiş Windows kurulum aracını ve kapsamlı PDF kılavuzlarını doğrudan [**Releases (v1.0.0)**](https://github.com/Deniz1357911/tid-kopru-2204a/releases/tag/v1.0.0) sayfasından indirebilirsiniz:

- **[`TID-Kopru-Setup.exe`](https://github.com/Deniz1357911/tid-kopru-2204a/releases/download/v1.0.0/TID-Kopru-Setup.exe)** — Tek tıkla tüm çevrimdışı AI/WASM bileşenlerini kurar, masaüstü kısayolu oluşturur ve programı otomatik başlatır (**Hızlı Çevrimdışı Kurulum** veya **Geliştirici Git+Node.js Kurulumu** seçenekli).
- **[`TID_Kopru_Sistem_ve_Kullanim_Kilavuzu.pdf`](https://github.com/Deniz1357911/tid-kopru-2204a/releases/download/v1.0.0/TID_Kopru_Sistem_ve_Kullanim_Kilavuzu.pdf)** — Sistemin her katmanının nasıl çalıştığını, 158B öznitelik matematiğini, Colab sonuçlarını, kurulumu ve ekran ekran kullanımı anlatan kapsamlı görsel PDF kılavuzu (9 sayfa).
- **[`TUBITAK_2204A_Proje_Raporu.pdf`](https://github.com/Deniz1357911/tid-kopru-2204a/releases/download/v1.0.0/TUBITAK_2204A_Proje_Raporu.pdf)** — Resmî TÜBİTAK 2204-A formatına uygun, 300 DPI grafikli proje raporu PDF’i (5 sayfa).

---

## <a id="cevrimdisi-mimari"></a>Sistem Nasıl Çalışır? (Uçtan Uca Çevrimdışı Mimari)

```mermaid
flowchart LR
    A["Kamera Akışı\n(Sadece RAM · KVKK)"] --> B["Çevrimdışı MediaPipe\nHand (2×21) + Face NMM\n(Yerel WASM + .task)"]
    B --> C["158B Normalizasyon\nEl (126) + Konum (8)\n+ Yüz Mimik & Baş (24)"]
    C --> D["30 Karelik Pencere\nTID-TinyFormer (ONNX)\nveya Hibrit DTW"]
    D --> E["Çevrimdışı TİD→TR\nDilbilgisi + NMM Motoru"]
    E --> F["Yerel Türkçe Ses (TTS)\n+ Tam Ekran Görevli Kartı"]
```

1. **Sıfır Bulut / Tam KVKK Mahremiyeti:** Görüntü kareleri hiçbir sunucuya gönderilmez ve diske kaydedilmez. Uygulama içi **Veri Stüdyosu** dahi yalnızca anonim 158 boyutlu sayısal eklem vektörlerini kaydeder.
2. **Çift-Akışlı Modalite Füzyonu + Sekans-Merkezli Dinamik NMM Normalizasyonu:** `TID-TinyFormer-Full` el akışını (`0:134`) ve yüz mimik/baş akışını (`134:158`) ayrı projeksiyonlarla işler; yüz vektöründen sekans ortalamasını çıkararak ($\Delta \mathbf{n}_t = \mathbf{n}_t - \bar{\mathbf{n}}$) farklı katılımcıların doğal dinlenme yüz şekli sapmasını giderir.
3. **Çift Yönlü Acil & Kamu İletişimi:** Acil 112/Hastane, Polis, Kamu Kurumu ve Eczane bağlamlarında tek dokunuş acil sesli bildirimler ve görevlinin işitme engelli bireye yüksek kontrastlı büyük ekranla anında yanıt vermesi.
4. **Anlık Kişiselleştirme (Hibrit ONNX + DTW):** Veri Stüdyosu’nda kaydedilen 1–3 örnek işaret, Google Colab yeniden eğitimini beklemeden çevrimdışı **Dinamik Zaman Bükme (DTW)** ile anında tanınabilir.

---

## <a id="deney-sonuclari"></a>Google Colab Deney Sonuçları ve NMM Ablasyonu

Resmî **AUTSL** taksonomisinden seçilen 30 kamu/acil sınıfı üzerinde, işaretçiden bağımsız (12 ayrı işaretçi: 8 eğitim / 2 doğrulama / 2 test, toplam `5.400` sekans, `seed=42`) **Aşama-1 Kinematik Doğrulama Veri Seti** ile **Google Colab (NVIDIA L4 GPU)** üzerinde 4 hafif mimari karşılaştırılmıştır:

| Model Mimarisi | Modalite | Parametre | Test Doğruluğu | Macro-F1 | Top-3 | NMM-Duyarlı (15 Sınıf) | FP32 / INT8 ONNX | CPU Gecikme (Ort.) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `BiLSTM-HandOnly` | Sadece El (134B) | 146.782 | %66,00 | %63,90 | %97,11 | %48,00 | 581 / 164 KB | 0,331 ms |
| `BiLSTM-Attn-Full` | El + NMM (158B) | 151.119 | %77,56 | %77,30 | %98,44 | %67,33 | 598 / 170 KB | 0,346 ms |
| `CNN-BiGRU-Full` | El + NMM (158B) | 171.087 | %78,33 | %77,92 | %95,33 | %64,44 | 675 / 488 KB | 0,424 ms |
| **`TID-TinyFormer-Full`** | **Çift-Akış + Din. NMM** | **113.375** | **%87,89** | **%87,92** | **%98,44** | **%85,56** | **476 / 189 KB** | **0,403 ms** |

- **Yüz Mimikleri (NMM) Ablasyon Etkisi:** Aynı mimaride (`BiLSTM-HandOnly` → `BiLSTM-Attn-Full`) NMM eklenmesi genel doğruluğu **+11,56 puan**, NMM sınıflarını **+19,33 puan** artırdı. Önerilen `TID-TinyFormer-Full` ile NMM-duyarlı sınıflarda artış **+37,56 puana** ulaştı (`EVET` +%66,7, `NEREDE?` +%66,7, `TEHLİKE` +%60,0, `İĞNE` +%56,7, `YOK` +%46,7).
- **INT8 Nicemleme:** Model boyutu `476 KB`’den `189 KB`’ye (**%60,3 küçülme**) düşerken test doğruluğu `%87,89`’dan `%87,78`’e yalnızca `0,11 puan` değişti.

![Model Karşılaştırması ve Boyut-Gecikme Pareto Analizi](./ml/figures/fig1_model_comparison.png)

![Yüz Mimikleri (NMM) Ablasyon Analizi](./ml/figures/fig2_nmm_ablation.png)

---

## Kurulum ve Çalıştırma

### Seçenek 1: Tek Tıkla Windows Kurulumu (Önerilen)
1. [Releases v1.0.0](https://github.com/Deniz1357911/tid-kopru-2204a/releases/tag/v1.0.0) sayfasından **`TID-Kopru-Setup.exe`** dosyasını indirin ve çalıştırın.
2. **Hızlı Çevrimdışı Tam Kurulum** (Node.js gerektirmez) veya **Geliştirici Kaynak Kurulumu** (Git + Node.js otomatik kurar) modunu seçin.
3. Kurulum tamamlandığında masaüstündeki **TİD-Köprü** kısayolu dahili çevrimdışı yerel sunucu (`TID-Kopru-Launcher.exe`) ile uygulamayı internet olmadan anında açar.

### Seçenek 2: Kaynaktan Manuel Kurulum (Geliştirici)
```powershell
git clone https://github.com/Deniz1357911/tid-kopru-2204a.git
cd tid-kopru-2204a/webapp
$env:NODE_OPTIONS="--use-system-ca"
npm install
npm run build
npm run preview
```
> `npm install` aşamasında `scripts/sync-offline-assets.mjs` otomatik çalışarak MediaPipe WASM, ONNX Runtime Web WASM ve `.task` modellerini `webapp/public/` altına indirip senkronize eder.

---

## Proje Klasör Yapısı

```text
tid-kopru-2204a/
├── docs/
│   ├── TID_Kopru_Sistem_ve_Kullanim_Kilavuzu.pdf   # 9 sayfalık kapsamlı teknik & kullanım kılavuzu PDF
│   └── TUBITAK_2204A_Proje_Raporu.pdf              # Resmî TÜBİTAK 2204-A proje raporu PDF
├── installer/
│   ├── TIDKopruSetup.cs                            # Derlenebilir Windows GUI kurulum sihirbazı (C#)
│   └── TIDKopruLauncher.cs                         # Dahili COOP/COEP çevrimdışı HTTP sunucu başlatıcı (C#)
├── ml/
│   ├── schema.json                                 # 30 Kamu/Acil TİD sınıfı (AUTSL) + 158B öznitelik sözleşmesi
│   ├── train_tid_pipeline.py                       # Google Colab eğitim/ablasyon/ONNX dışa aktarım betiği
│   ├── artifacts/                                  # tid_model.onnx, tid_model_int8.onnx, model_meta.json, experiment_results.json
│   └── figures/                                    # 4 adet 250–300 DPI Türkçe bilimsel grafik
├── scripts/
│   └── build_pdfs.py                               # PDF üretici betik
├── tubitak-2204a/
│   ├── proje_raporu.md                             # Markdown proje raporu
│   └── ekler/                                      # EK-1 (KVKK Onam), EK-2 (Protokol), EK-3 (Poster & Jüri Rehberi)
└── webapp/                                         # %100 Çevrimdışı PWA (React + TypeScript + MediaPipe + ONNX Runtime Web)
```

---

## Google Colab ile Aşama-2 Gerçek Veri İnce Ayarı

1. Uygulamanın **Veri Stüdyosu** sekmesinden EK-1 etik onam formu eşliğinde gönüllü katılımcılardan anonim iskelet kaydı alın ve **Colab JSON İndir** (`tid_custom_dataset.json`) ile dışa aktarın (veya Ankara Üniversitesi CVML’den resmî AUTSL veri setini Google Drive’a yerleştirin).
2. [`ml/train_tid_pipeline.py`](./ml/train_tid_pipeline.py) betiğini Google Colab’da `DATA_MODE = "custom_json"` (veya `"autsl"`) ile çalıştırın.
3. Yeni üretilen `tid_model.onnx` ve `model_meta.json` dosyalarını `webapp/public/models/` klasörüne yerleştirip yeniden derleyin.
