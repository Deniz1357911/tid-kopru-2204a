# EK-2: VERİ TOPLAMA PROTOKOLÜ, ÖZNİTELİK MÜHENDİSLİĞİ VE AUTSL EŞLEŞTİRME TABLOSU

## 1. Standartlaştırılmış 158 Boyutlu Öznitelik Sözleşmesi (Colab ↔ Tarayıcı Birebir Uyumlu)

Her bir TİD işareti, sabit uzunluklu $T = 30$ zaman karesi (yaklaşık 2 saniye @ 15 FPS) ve kare başına $D = 158$ kayan noktalı (`float32`) öznitelikten oluşan bir tensör olarak temsil edilir:

$$\mathbf{X} \in \mathbb{R}^{30 \times 158}$$

| İndeks Aralığı | Boyut | Bileşen | Normalizasyon Yöntemi |
|---|---:|---|---|
| `0 – 62` | 63 | Sol El (21 eklem × $(x,y,z)$) | Bilek (`lm[0]`) merkezli öteleme ve orta parmak MCP (`lm[9]`) mesafesine göre ölçekleme |
| `63 – 125` | 63 | Sağ El (21 eklem × $(x,y,z)$) | Bilek (`lm[0]`) merkezli öteleme ve orta parmak MCP (`lm[9]`) mesafesine göre ölçekleme |
| `126 – 133` | 8 | El Varlığı ve Göreli Konum | `[sol_var, sag_var, sol_bilek_rel(x,y,z), sag_bilek_rel(x,y,z)]` — burun ucuna göre gözler arası mesafe ile ölçekli |
| `134 – 139` | 6 | Yüz Mimik Sinyalleri (NMM) | `[kas_kalk_sol, kas_kalk_sag, kas_cat, agiz_acik, agiz_gergin, goz_kisik]` (MediaPipe Blendshapes / geometrik yedek) |
| `140 – 142` | 3 | Baş Duruşu (Head Pose) | `[pitch (öne/arkaya), yaw (sağa/sola), roll (yana eğim)]` |
| `143 – 157` | 15 | 5 Anahtar Yüz Noktası × $(x,y,z)$ | Kaş ortası (`9`), üst dudak (`13`), alt dudak (`14`), çene (`152`), burun (`1`) — göz açıklığı ölçekli |

### Normalizasyonun Matematiksel Formülü

El eklemi $p_i = (x_i, y_i, z_i)$ için ölçek ve kamera mesafesinden bağımsız temsil:

$$\tilde{p}_i = \operatorname{clip}\!\left(\frac{p_i - p_0}{\max(\|p_9 - p_0\|_2,\; 0.02)},\; -4,\; 4\right), \quad i \in \{0,\dots,20\}$$

Bu normalizasyon sayesinde farklı boydaki kullanıcılar ve kameraya farklı uzaklıklardaki çekimler aynı uzayda hizalanır (**Signer-Independent Generalization**).

---

## 2. Resmi AUTSL (Ankara Üniversitesi TİD) Sınıf Eşleştirme Tablosu (30 Kamu & Acil Sınıfı)

Projede seçilen 30 yüksek öncelikli işaret, uluslararası kıyaslama standardı olan **AUTSL (Sincan & Keles, 2020)** veri setindeki `SignList_ClassId_TR_EN.csv` sınıf numaraları ile birebir eşleştirilmiştir:

| Model ID | AUTSL ClassId | TİD Gloss | Türkçe Karşılık | Kategori | Baskın El-Dışı İşaret (NMM) |
|---:|---:|---|---|---|---|
| 0 | 211 | `YARDIM` | Yardım | Acil | Acil / Kaş çatılması |
| 1 | 1 | `ACELE` | Acil / Acele | Acil | Acil / Yüksek tempo |
| 2 | 52 | `DOKTOR` | Doktor | Acil | Nötr |
| 3 | 83 | `HASTANE` | Hastane | Acil | Nötr |
| 4 | 82 | `HASTA` | Hasta | Acil | Ağrı / Kaş çatılması |
| 5 | 96 | `ILAC` | İlaç | Acil | Nötr |
| 6 | 58 | `ECZANE` | Eczane | Acil | Nötr |
| 7 | 108 | `KAZA` | Kaza | Acil | Acil / Gergin ağız |
| 8 | 162 | `POLIS` | Polis | Acil | Acil |
| 9 | 192 | `TEHLIKE` | Tehlike | Acil | Acil / Uyarı mimiği |
| 10 | 95 | `IGNE` | İğne / Enjeksiyon | Acil | Ağrı / Göz kısma |
| 11 | 210 | `YARABANDI` | Yara Bandı / Pansuman | Acil | Nötr |
| 12 | 112 | `KIMLIK` | Kimlik | Kamu | Nötr |
| 13 | 29 | `BEKLEMEK` | Beklemek | Kamu | Nötr |
| 14 | 33 | `BILGI_VERMEK` | Bilgi Vermek / Danışma | Kamu | Nötr |
| 15 | 51 | `DEVLET` | Devlet / Kamu | Kamu | Nötr |
| 16 | 134 | `MUDUR` | Müdür / Yetkili | Kamu | Nötr |
| 17 | 154 | `PARA` | Para / Ödeme | Kamu | Nötr |
| 18 | 193 | `TELEFON` | Telefon | Kamu | Nötr |
| 19 | 200 | `TUVALET` | Tuvalet | Kamu | Soru / Kaş kalkması |
| 20 | 173 | `SELAM` | Merhaba / Selam | İletişim | Nötr / Gülümseme |
| 21 | 196 | `TESEKKUR` | Teşekkür Ederim | İletişim | Nötr / Baş eğimi |
| 22 | 65 | `EVET` | Evet | İletişim | Onay / Baş pitch |
| 23 | 86 | `HAYIR` | Hayır | İletişim | Olumsuz / Baş yaw |
| 24 | 138 | `NEREDE` | Nerede? | İletişim | Soru / Kaş kalkması |
| 25 | 136 | `NASIL` | Nasıl? | İletişim | Soru / Kaş kalkması |
| 26 | 30 | `BEN` | Ben | İletişim | Nötr |
| 27 | 186 | `TAMAM` | Tamam / Anladım | İletişim | Onay / Baş pitch |
| 28 | 204 | `VAR` | Var | İletişim | Onay |
| 29 | 220 | `YOK` | Yok | İletişim | Olumsuz / Kaş çatılması |

---

## 3. Saha Veri Toplama Adımları (Uygulama İçi Veri Stüdyosu ile)

1. **Etik Onam:** Katılımcıya EK-1 formu imzalatılır ve anonim kod (`katilimci_01`, `katilimci_02`, ...) verilir.
2. **Çekim Ortamı:** Kamera göz hizasında, katılımcının omuz üstü ve iki eli rahatça kadraja girecek biçimde 70–100 cm mesafeye yerleştirilir. Farklı ışık koşulları (gün ışığı, sınıf/hastane florasanı) bilinçli olarak çeşitlendirilir.
3. **Kayıt Döngüsü:** `TİD-Köprü` uygulamasında **Veri Stüdyosu** sekmesi açılır, her işaret için farklı katılımcılardan en az 5–10 tekrar alınır.
4. **Kişi-Bağımsız (Signer-Independent) Bölümleme:** Veri sızıntısını (data leakage) önlemek için aynı katılımcının kayıtları kesinlikle hem eğitim hem test kümesine bölünmez; örneğin 10 katılımcının 7'si eğitim, 1'i doğrulama, 2'si test kümesine atanır.
5. **Colab İnce Ayar (Fine-Tuning):** Uygulamadan indirilen `tid_custom_dataset.json` dosyası Google Colab notebookundaki `DATA_MODE = "custom_json"` seçeneğine yüklenerek model dakikalar içinde yeniden eğitilir ve güncellenmiş `tid_model.onnx` dosyası uygulamaya yerleştirilir.
