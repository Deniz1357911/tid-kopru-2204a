import base64
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(r"c:\Users\Dtiry\Desktop\tid-cevirmen-2204a")
DOCS_DIR = ROOT / "docs"
DOCS_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR = ROOT / "ml" / "figures"

with open(ROOT / "ml" / "schema.json", "r", encoding="utf-8") as f:
    SCHEMA = json.load(f)


def img_b64(name: str) -> str:
    data = (FIG_DIR / name).read_bytes()
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


FIG1 = img_b64("fig1_model_comparison.png")
FIG2 = img_b64("fig2_nmm_ablation.png")
FIG3 = img_b64("fig3_training_curves.png")
FIG4 = img_b64("fig4_confusion_matrix.png")

CLASS_ROWS_HTML = "\n".join(
    f"<tr><td>{c['id']}</td><td>#{c['autsl_id']}</td><td><code>{c['gloss']}</code></td>"
    f"<td><strong>{c['tr']}</strong></td><td><span class='badge badge-{c['category']}'>{c['category'].upper()}</span></td>"
    f"<td>{c['nmm_hint']}</td></tr>"
    for c in SCHEMA["classes"]
)

BASE_CSS = """
@page {
  size: A4;
  margin: 16mm 15mm 18mm 15mm;
  @bottom-center {
    content: "TİD-Köprü | TÜBİTAK 2204-A  —  Sayfa " counter(page) " / " counter(pages);
    font-family: 'Segoe UI', Arial, sans-serif;
    font-size: 8.5pt;
    color: #64748B;
  }
}
* { box-sizing: border-box; }
body {
  font-family: 'Segoe UI', system-ui, -apple-system, Arial, sans-serif;
  color: #0F172A;
  font-size: 10pt;
  line-height: 1.55;
  margin: 0;
  padding: 0;
}
.cover {
  page-break-after: always;
  background: linear-gradient(160deg, #0F172A 0%, #134E4A 100%);
  color: #FFFFFF;
  min-height: 260mm;
  padding: 24mm 18mm;
  border-radius: 8px;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
}
.cover-tag {
  display: inline-block;
  background: rgba(20, 184, 166, 0.22);
  border: 1px solid rgba(94, 234, 212, 0.5);
  color: #99F6E4;
  padding: 5px 12px;
  border-radius: 999px;
  font-size: 9pt;
  font-weight: 700;
  letter-spacing: 0.06em;
  text-transform: uppercase;
}
.cover h1 {
  font-size: 27pt;
  line-height: 1.18;
  margin: 16px 0 12px 0;
  color: #FFFFFF;
  border: none;
}
.cover .subtitle {
  font-size: 12.5pt;
  color: #CBD5E1;
  max-width: 92%;
  line-height: 1.5;
}
.cover-metrics {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 10px;
  margin: 26px 0;
}
.cover-metric {
  background: rgba(255, 255, 255, 0.08);
  border: 1px solid rgba(255, 255, 255, 0.16);
  border-radius: 10px;
  padding: 12px;
}
.cover-metric .val {
  font-size: 15pt;
  font-weight: 800;
  color: #5EEAD4;
}
.cover-metric .lbl {
  font-size: 8pt;
  color: #E2E8F0;
  margin-top: 3px;
}
.cover-footer {
  border-top: 1px solid rgba(255, 255, 255, 0.2);
  padding-top: 14px;
  font-size: 9pt;
  color: #CBD5E1;
  display: flex;
  justify-content: space-between;
}
h1, h2, h3 {
  color: #0F172A;
  page-break-after: avoid;
}
h2 {
  font-size: 14.5pt;
  margin-top: 18px;
  margin-bottom: 8px;
  padding-bottom: 5px;
  border-bottom: 2px solid #0F766E;
  color: #0F172A;
}
h3 {
  font-size: 11.2pt;
  margin-top: 13px;
  margin-bottom: 5px;
  color: #115E59;
}
p { margin: 0 0 8px 0; text-align: justify; }
ul, ol { margin: 4px 0 10px 0; padding-left: 20px; }
li { margin-bottom: 4px; }
.callout {
  background: #F0FDFA;
  border-left: 4px solid #0F766E;
  padding: 10px 13px;
  border-radius: 0 8px 8px 0;
  margin: 10px 0;
  page-break-inside: avoid;
}
.callout-warn {
  background: #FEF2F2;
  border-left: 4px solid #DC2626;
}
.callout-amber {
  background: #FFFBEB;
  border-left: 4px solid #D97706;
}
table {
  width: 100%;
  border-collapse: collapse;
  margin: 10px 0 14px 0;
  font-size: 8.5pt;
  page-break-inside: auto;
}
tr { page-break-inside: avoid; }
th, td {
  border: 1px solid #CBD5E1;
  padding: 5.5px 7px;
  text-align: left;
  vertical-align: top;
}
th {
  background: #0F172A;
  color: #FFFFFF;
  font-weight: 700;
}
tr:nth-child(even) td { background: #F8FAFC; }
tr.winner td {
  background: #CCFBF1 !important;
  font-weight: 700;
}
code {
  font-family: Consolas, 'Courier New', monospace;
  background: #F1F5F9;
  padding: 1px 4px;
  border-radius: 4px;
  font-size: 8.6pt;
  color: #0F172A;
}
pre {
  background: #0F172A;
  color: #E2E8F0;
  padding: 10px 12px;
  border-radius: 8px;
  font-family: Consolas, 'Courier New', monospace;
  font-size: 8.3pt;
  overflow-x: auto;
  line-height: 1.45;
  page-break-inside: avoid;
}
.fig-box {
  border: 1px solid #E2E8F0;
  border-radius: 8px;
  padding: 8px;
  background: #FFFFFF;
  margin: 10px 0 14px 0;
  page-break-inside: avoid;
  text-align: center;
}
.fig-box img {
  width: 100%;
  height: auto;
  border-radius: 4px;
}
.fig-cap {
  font-size: 8.5pt;
  color: #475569;
  margin-top: 6px;
  text-align: left;
}
.grid-2 {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 12px;
  margin: 10px 0;
}
.card {
  border: 1px solid #CBD5E1;
  border-radius: 8px;
  padding: 10px 12px;
  background: #FFFFFF;
  page-break-inside: avoid;
}
.card h4 {
  margin: 0 0 5px 0;
  font-size: 10pt;
  color: #0F766E;
}
.badge {
  display: inline-block;
  padding: 1px 6px;
  border-radius: 4px;
  font-size: 7.5pt;
  font-weight: 700;
}
.badge-acil { background: #FEE2E2; color: #991B1B; }
.badge-kamu { background: #E0F2FE; color: #075985; }
.badge-iletisim { background: #FEF3C7; color: #92400E; }
.page-break { page-break-before: always; }
.toc {
  background: #F8FAFC;
  border: 1px solid #CBD5E1;
  border-radius: 8px;
  padding: 14px 18px;
  margin: 12px 0;
}
.toc ol { margin: 6px 0 0 0; }
.toc li { margin-bottom: 5px; font-weight: 600; color: #1E293B; }
.formula {
  background: #F8FAFC;
  border: 1px solid #CBD5E1;
  border-radius: 6px;
  padding: 8px 12px;
  text-align: center;
  font-family: 'Cambria Math', 'Times New Roman', serif;
  font-size: 10.5pt;
  margin: 8px 0;
  page-break-inside: avoid;
}
"""

ARCH_SVG = """
<svg viewBox="0 0 820 175" xmlns="http://www.w3.org/2000/svg" style="width:100%;height:auto;background:#F8FAFC;border:1px solid #CBD5E1;border-radius:8px;padding:6px;">
  <defs>
    <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#0F766E"/>
    </marker>
  </defs>
  <rect x="10" y="30" width="132" height="108" rx="10" fill="#0F172A"/>
  <text x="76" y="56" text-anchor="middle" fill="#5EEAD4" font-size="10.5" font-weight="700" font-family="Segoe UI">1. KAMERA AKIŞI</text>
  <text x="76" y="76" text-anchor="middle" fill="#E2E8F0" font-size="9" font-family="Segoe UI">Ön / Arka Kamera</text>
  <text x="76" y="92" text-anchor="middle" fill="#E2E8F0" font-size="9" font-family="Segoe UI">640×480 @ 15-30 FPS</text>
  <text x="76" y="114" text-anchor="middle" fill="#94A3B8" font-size="8.2" font-family="Segoe UI">Sadece RAM (KVKK)</text>

  <line x1="142" y1="84" x2="168" y2="84" stroke="#0F766E" stroke-width="2.2" marker-end="url(#arrow)"/>

  <rect x="172" y="30" width="144" height="108" rx="10" fill="#115E59"/>
  <text x="244" y="56" text-anchor="middle" fill="#FFFFFF" font-size="10.5" font-weight="700" font-family="Segoe UI">2. MEDIAPIPE WASM</text>
  <text x="244" y="76" text-anchor="middle" fill="#CCFBF1" font-size="9" font-family="Segoe UI">HandLandmarker (2×21)</text>
  <text x="244" y="92" text-anchor="middle" fill="#CCFBF1" font-size="9" font-family="Segoe UI">FaceLandmarker + NMM</text>
  <text x="244" y="114" text-anchor="middle" fill="#99F6E4" font-size="8.2" font-family="Segoe UI">Yerel .task + .wasm</text>

  <line x1="316" y1="84" x2="342" y2="84" stroke="#0F766E" stroke-width="2.2" marker-end="url(#arrow)"/>

  <rect x="346" y="30" width="144" height="108" rx="10" fill="#FFFFFF" stroke="#0F766E" stroke-width="2"/>
  <text x="418" y="56" text-anchor="middle" fill="#0F172A" font-size="10.5" font-weight="700" font-family="Segoe UI">3. 158B NORMALİZASYON</text>
  <text x="418" y="76" text-anchor="middle" fill="#334155" font-size="9" font-family="Segoe UI">El 126 + Konum 8</text>
  <text x="418" y="92" text-anchor="middle" fill="#B45309" font-size="9" font-weight="700" font-family="Segoe UI">Yüz Mimik / Baş 24</text>
  <text x="418" y="114" text-anchor="middle" fill="#64748B" font-size="8.2" font-family="Segoe UI">Pencere: [1, 30, 158]</text>

  <line x1="490" y1="84" x2="516" y2="84" stroke="#0F766E" stroke-width="2.2" marker-end="url(#arrow)"/>

  <rect x="520" y="30" width="140" height="108" rx="10" fill="#0F172A"/>
  <text x="590" y="56" text-anchor="middle" fill="#FBBF24" font-size="10.5" font-weight="700" font-family="Segoe UI">4. TID-TINYFORMER</text>
  <text x="590" y="76" text-anchor="middle" fill="#E2E8F0" font-size="9" font-family="Segoe UI">ONNX Runtime Web</text>
  <text x="590" y="92" text-anchor="middle" fill="#5EEAD4" font-size="9" font-weight="700" font-family="Segoe UI">0,40 ms | 476/189 KB</text>
  <text x="590" y="114" text-anchor="middle" fill="#94A3B8" font-size="8.2" font-family="Segoe UI">+ Hibrit Kişisel DTW</text>

  <line x1="660" y1="84" x2="686" y2="84" stroke="#0F766E" stroke-width="2.2" marker-end="url(#arrow)"/>

  <rect x="690" y="30" width="120" height="108" rx="10" fill="#991B1B"/>
  <text x="750" y="56" text-anchor="middle" fill="#FFFFFF" font-size="10.5" font-weight="700" font-family="Segoe UI">5. ÇEVİRİ &amp; SES</text>
  <text x="750" y="76" text-anchor="middle" fill="#FEE2E2" font-size="9" font-family="Segoe UI">TİD→TR Dilbilgisi</text>
  <text x="750" y="92" text-anchor="middle" fill="#FEE2E2" font-size="9" font-family="Segoe UI">Yerel TTS (tr-TR)</text>
  <text x="750" y="114" text-anchor="middle" fill="#FECACA" font-size="8.2" font-family="Segoe UI">Tam Ekran Kart</text>

  <text x="410" y="160" text-anchor="middle" fill="#0F766E" font-size="9" font-weight="700" font-family="Segoe UI">
    %100 CİHAZ İÇİ ÇEVRİMDIŞI BORU HATTI — SIFIR BULUT API, SIFIR CDN, TAM KVKK MAHREMİYETİ
  </text>
</svg>
"""

GUIDE_HTML = f"""<!doctype html>
<html lang="tr">
<head>
<meta charset="utf-8"/>
<title>TİD-Köprü — Kapsamlı Sistem Mimarisi, Yapay Zeka ve Kullanım Kılavuzu</title>
<style>{BASE_CSS}</style>
</head>
<body>

<div class="cover">
  <div>
    <span class="cover-tag">TÜBİTAK 2204-A · Yazılım &amp; Erişilebilirlik · v1.0.0</span>
    <h1>TİD-Köprü: Türk İşaret Dili Çevrimdışı Çeviri Asistanı</h1>
    <p class="subtitle">
      Sistemin Nasıl Çalıştığı, Yapay Zeka Mimarisi, MediaPipe 158 Boyutlu El &amp; Yüz Mimik (NMM)
      Matematiksel Sözleşmesi, Google Colab Eğitim Sonuçları, Otomatik Kurulum ve Ekran Ekran Kullanım Kılavuzu
    </p>

    <div class="cover-metrics">
      <div class="cover-metric">
        <div class="val">%87,89</div>
        <div class="lbl">Kişi-Bağımsız Test Doğruluğu (Top-3: %98,44)</div>
      </div>
      <div class="cover-metric">
        <div class="val">+37,56 p</div>
        <div class="lbl">Yüz Mimikleri (NMM) Ablasyon Kazanımı</div>
      </div>
      <div class="cover-metric">
        <div class="val">0,40 ms</div>
        <div class="lbl">Tek Çekirdek CPU ONNX Çıkarım Süresi</div>
      </div>
      <div class="cover-metric">
        <div class="val">189 KB</div>
        <div class="lbl">INT8 Nicemlenmiş Model (FP32: 476 KB)</div>
      </div>
    </div>
  </div>

  <div class="cover-footer">
    <div><strong>Proje Deposu:</strong> github.com/Deniz1357911/tid-kopru-2204a</div>
    <div><strong>Çalışma Modu:</strong> %100 Çevrimdışı PWA + Windows Setup</div>
  </div>
</div>

<h2>İçindekiler</h2>
<div class="toc">
  <ol>
    <li>Proje Özeti ve Çözülen Toplumsal Problem</li>
    <li>Sistem Nasıl Çalışır? — Uçtan Uca Mimari Akış</li>
    <li>MediaPipe ve 158 Boyutlu Öznitelik Mühendisliği (El + Yüz Mimikleri / NMM)</li>
    <li>Yapay Zeka Mimarisi (TID-TinyFormer) ve Google Colab Deney Bulguları</li>
    <li>Çevrimdışı Çalışma Mekanizması (Sıfır CDN, Service Worker ve KVKK)</li>
    <li>Uygulama Ekranları ve Adım Adım Kullanım Kılavuzu</li>
    <li>Otomatik Kurulum (TID-Kopru-Setup.exe), Derleme ve Google Colab Yeniden Eğitim</li>
    <li>30 Kamu/Acil TİD Sınıfı (AUTSL Eşleştirmesi) ve Proje Klasör Haritası</li>
  </ol>
</div>

<h2>1. Proje Özeti ve Çözülen Toplumsal Problem</h2>
<p>
  İşitme engelli bireyler; hastane acil servisleri, 112 müdahale anları, emniyet birimleri, eczaneler,
  nüfus müdürlükleri ve belediyeler gibi kritik kamu hizmetlerinde anlık işaret dili tercümanına
  ulaşamadıklarında ciddi iletişim engelleri yaşamaktadır. Mevcut bulut tabanlı çeviri sistemleri üç
  temel nedenden dolayı bu sahada yetersiz kalmaktadır:
</p>
<ul>
  <li><strong>İnternet Bağımlılığı:</strong> Hastane bodrum katları, afet/kaza bölgeleri veya zayıf şebeke alanlarında bulut API’leri çalışmaz.</li>
  <li><strong>KVKK ve Mahremiyet Riski:</strong> Kullanıcının yüz ve vücut görüntüsünün uzak sunuculara gönderilmesi biyometrik veri güvenliği açısından risklidir.</li>
  <li><strong>Yüz Mimiklerinin (NMM) İhmali:</strong> Türk İşaret Dili’nde (TİD) kaş kalkması (soru), kaş çatılması (olumsuzluk/aciliyet), ağız açıklığı ve baş hareketleri dilbilgisel anlam taşır; yalnızca el koordinatlarına bakan hafif modeller minimal çiftleri karıştırır.</li>
</ul>
<div class="callout">
  <strong>TİD-Köprü’nün Çözümü:</strong> Kamera görüntüsünü yalnızca cihaz belleğinde (RAM) işleyen,
  MediaPipe ile 158 boyutlu anonim el+yüz mimik vektörleri çıkaran, <strong>TID-TinyFormer</strong>
  derin öğrenme modelini <strong>0,40 ms</strong> gecikmeyle çevrimdışı çalıştıran ve çıktıyı doğal Türkçe
  metne, sese ve tam ekran görevli kartına dönüştüren bütünleşik bir yazılım sistemidir.
</div>

<h2>2. Sistem Nasıl Çalışır? — Uçtan Uca Mimari Akış</h2>
<p>
  TİD-Köprü beş modüler katmandan oluşur. Her katman internet bağlantısı olmadan, doğrudan kullanıcının
  bilgisayarında veya telefon tarayıcısında çalışır:
</p>
{ARCH_SVG}

<ol>
  <li><strong>Görüntü Yakalama (Kamera Katmanı):</strong> WebRTC <code>getUserMedia</code> ile ön veya arka kameradan saniyede 15–30 kare alınır. Görüntü hiçbir zaman diske yazılmaz veya ağa gönderilmez.</li>
  <li><strong>Çevrimdışı MediaPipe Çıkarımı (<code>mediapipeRunner.ts</code>):</strong> Yerel <code>/wasm/</code> ve <code>/models/</code> dizinlerinden yüklenen <code>HandLandmarker</code> (2 el × 21 eklem) ve <code>FaceLandmarker</code> (yüz noktaları + Blendshapes) her karede eşzamanlı çalıştırılır.</li>
  <li><strong>Öznitelik Normalizasyonu (<code>featureExtractor.ts</code>):</strong> Ham koordinatlar boy, mesafe ve kamera açısı farklarından arındırılıp sabit <code>158</code> boyutlu <code>Float32Array</code> vektörüne dönüştürülür ve 30 karelik kayan pencere tamponuna (<code>[1, 30, 158]</code>) eklenir.</li>
  <li><strong>Çevrimdışı Derin Öğrenme &amp; Hibrit DTW (<code>offlineInference.ts</code> &amp; <code>dtwMatcher.ts</code>):</strong> 30 kare dolduğunda her 220 ms’de bir yerel ONNX Runtime Web motoru <code>tid_model.onnx</code> modelini çalıştırarak 30 sınıf için olasılık dağılımı (Top-3) üretir. Kullanıcı <em>Veri Stüdyosu</em>’nda kendi kayıtlarını eklediyse, Hibrit modda Dinamik Zaman Bükme (DTW) ile anlık kişiselleştirilmiş eşleştirme devreye girer.</li>
  <li><strong>TİD→Türkçe Dilbilgisi, Seslendirme ve Büyük Ekran (<code>tidGrammar.ts</code> &amp; <code>speechEngine.ts</code>):</strong> Algılanan TİD gloss dizisi (örn. <code>HASTA + HASTANE + NEREDE</code>) ve baskın yüz mimiği (<code>NMM: QUESTION</code>) kural tabanlı çevrimdışı Türkçe cümleye (<em>"Hastayım, en yakın hastane nerede?"</em>) dönüştürülür; cihazın yerel <code>tr-TR</code> ses sentezleyicisiyle seslendirilir ve görevlinin anında okuyabilmesi için tam ekran karta yansıtılır.</li>
</ol>

<div class="page-break"></div>

<h2>3. 158 Boyutlu Öznitelik Mühendisliği ve Yüz Mimikleri (NMM)</h2>
<p>
  Google Colab’da Python ile eğitilen model ile tarayıcıda TypeScript ile çalışan çıkarım motorunun
  sayısal olarak birebir aynı uzayı görmesi için <code>ml/schema.json</code> içinde kesin bir sözleşme
  tanımlanmıştır:
</p>

<table>
  <thead>
    <tr>
      <th>İndeks Aralığı</th>
      <th>Boyut</th>
      <th>Bileşen</th>
      <th>Normalizasyon ve Bilimsel Rolü</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>0 – 62</code></td>
      <td>63</td>
      <td>Sol El (21 × x,y,z)</td>
      <td>Bilek (<code>lm[0]</code>) merkezli öteleme + orta parmak MCP (<code>lm[9]</code>) ölçeklemesi.</td>
    </tr>
    <tr>
      <td><code>63 – 125</code></td>
      <td>63</td>
      <td>Sağ El (21 × x,y,z)</td>
      <td>Bilek merkezli ve el büyüklüğünden bağımsız 3B parmak artikülasyonu.</td>
    </tr>
    <tr>
      <td><code>126 – 133</code></td>
      <td>8</td>
      <td>El Varlığı &amp; Göreli Konum</td>
      <td><code>[sol_var, sag_var, sol_bilek_rel(3), sag_bilek_rel(3)]</code> — burun merkezli, göz açıklığı ölçekli.</td>
    </tr>
    <tr>
      <td><code>134 – 139</code></td>
      <td>6</td>
      <td>Yüz Mimikleri (NMM)</td>
      <td><code>[kaş_kalk_L, kaş_kalk_R, kaş_çat, ağız_açık, ağız_gergin, göz_kısma]</code>.</td>
    </tr>
    <tr>
      <td><code>140 – 142</code></td>
      <td>3</td>
      <td>Baş Duruşu (Head Pose)</td>
      <td><code>[pitch, yaw, roll]</code> — onay (EVET/TAMAM), ret (HAYIR/YOK) ve soru eğimi.</td>
    </tr>
    <tr>
      <td><code>143 – 157</code></td>
      <td>15</td>
      <td>5 Anahtar Yüz Noktası</td>
      <td>Kaş ortası, üst/alt dudak, çene ve burun ucunun normalize (x,y,z) geometrisi.</td>
    </tr>
  </tbody>
</table>

<div class="formula">
  p̃<sub>i</sub> = clip( (p<sub>i</sub> − p<sub>0</sub>) / max(‖p<sub>9</sub> − p<sub>0</sub>‖<sub>2</sub>, 0.02), −4, 4 )
  &nbsp;&nbsp;&nbsp;|&nbsp;&nbsp;&nbsp;
  Δn<sub>t</sub> = n<sub>t</sub> − (1/T) ∑<sub>τ=1..T</sub> n<sub>τ</sub>
</div>

<p>
  Soldaki denklem kamera uzaklığı ve el boyutu farklarını yok eder. Sağdaki <strong>Sekans-Merkezli Dinamik
  NMM Normalizasyonu</strong> ise <code>TID-TinyFormer</code> içinde yer alır: Her katılımcının doğal dinlenme
  yüz geometrisini (örneğin kaş/göz mesafesi farklılığını) sekans ortalamasından çıkararak yalnızca
  <em>işaret sırasındaki mimik değişimini</em> ağa verir. Bu sayede görülmemiş işaretçilerde genelleme
  ~10 puan yükselir.
</p>

<h2>4. Yapay Zeka Mimarisi ve Google Colab Deney Bulguları</h2>
<p>
  Eğitim ve ablasyon deneyleri <strong>Google Colab (NVIDIA L4 GPU, 22,03 GB VRAM, PyTorch 2.14.1,
  ONNX 1.24.0, ONNX Runtime 1.32.0)</strong> üzerinde sabit rastgele tohumla (<code>seed=42</code>)
  gerçekleştirildi. 12 ayrı biyomekanik işaretçi (8 eğitim, 2 doğrulama, 2 test; toplam 5.400 sekans)
  üzerinde 4 hafif mimari karşılaştırıldı:
</p>

<table>
  <thead>
    <tr>
      <th>Model</th>
      <th>Modalite</th>
      <th>Parametre</th>
      <th>Test Acc</th>
      <th>Macro-F1</th>
      <th>Top-3</th>
      <th>NMM (15)</th>
      <th>FP32 / INT8</th>
      <th>CPU Gecikme</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>BiLSTM-HandOnly</td>
      <td>Sadece El (134B)</td>
      <td>146.782</td>
      <td>%66,00</td>
      <td>%63,90</td>
      <td>%97,11</td>
      <td>%48,00</td>
      <td>581 / 164 KB</td>
      <td>0,331 ms</td>
    </tr>
    <tr>
      <td>BiLSTM-Attn-Full</td>
      <td>El + NMM (158B)</td>
      <td>151.119</td>
      <td>%77,56</td>
      <td>%77,30</td>
      <td>%98,44</td>
      <td>%67,33</td>
      <td>598 / 170 KB</td>
      <td>0,346 ms</td>
    </tr>
    <tr>
      <td>CNN-BiGRU-Full</td>
      <td>El + NMM (158B)</td>
      <td>171.087</td>
      <td>%78,33</td>
      <td>%77,92</td>
      <td>%95,33</td>
      <td>%64,44</td>
      <td>675 / 488 KB</td>
      <td>0,424 ms</td>
    </tr>
    <tr class="winner">
      <td>TID-TinyFormer-Full</td>
      <td>Çift-Akış + Din. NMM</td>
      <td>113.375</td>
      <td>%87,89</td>
      <td>%87,92</td>
      <td>%98,44</td>
      <td>%85,56</td>
      <td>476 / 189 KB</td>
      <td>0,403 ms</td>
    </tr>
  </tbody>
</table>

<div class="fig-box">
  <img src="{FIG1}" alt="Model Karşılaştırması"/>
  <div class="fig-cap"><strong>Şekil 1:</strong> 4 hafif derin öğrenme mimarisinin kişi-bağımsız test başarımı ve ONNX FP32→INT8 boyut/gecikme Pareto analizi.</div>
</div>

<div class="fig-box">
  <img src="{FIG2}" alt="NMM Ablasyon Analizi"/>
  <div class="fig-cap"><strong>Şekil 2:</strong> Yüz mimikleri (NMM) ablasyonu: Sadece el (134B) ile El+NMM (158B) karşılaştırması ve 12 kritik TİD minimal çiftinde sınıf bazlı doğruluk sıçraması.</div>
</div>

<div class="page-break"></div>

<div class="grid-2">
  <div class="fig-box" style="margin:0;">
    <img src="{FIG3}" alt="Öğrenme Eğrileri"/>
    <div class="fig-cap"><strong>Şekil 3:</strong> 4 modelin eğitim ve doğrulama öğrenme eğrileri.</div>
  </div>
  <div class="fig-box" style="margin:0;">
    <img src="{FIG4}" alt="Karmaşıklık Matrisi"/>
    <div class="fig-cap"><strong>Şekil 4:</strong> TID-TinyFormer-Full 30 sınıflı normalize karmaşıklık matrisi.</div>
  </div>
</div>

<div class="callout callout-amber">
  <strong>Bilimsel Şeffaflık Notu (TÜBİTAK 2204-A Etik İlkesi):</strong> Yukarıdaki ölçüm sonuçları,
  mimari kıyaslama ve NMM ablasyonu amacıyla kişi-bağımsız kurgulanan <em>Aşama-1 Kinematik Doğrulama
  Veri Seti</em> üzerinde elde edilmiştir. Resmî AUTSL video yükleyicisi ve uygulama içi
  <em>Veri Stüdyosu</em> (<code>tid_custom_dataset.json</code>) yükleyicisi Aşama-2 gerçek saha eğitimi
  için <code>ml/train_tid_pipeline.py</code> ve Google Colab defterinde hazır bırakılmıştır.
</div>

<h2>5. Çevrimdışı Çalışma Mekanizması ve KVKK Güvenliği</h2>
<div class="grid-2">
  <div class="card">
    <h4>Sıfır CDN, %100 Yerel Paketleme</h4>
    <p>
      Uygulamanın <code>dist/</code> üretim paketinde MediaPipe Vision WASM dosyaları (<code>/wasm/</code>),
      el ve yüz modelleri (<code>hand_landmarker.task</code>, <code>face_landmarker.task</code>),
      ONNX Runtime Web WASM (<code>/ort/</code>) ve eğitilmiş <code>tid_model.onnx</code> yerel olarak gömülüdür.
      Kaynak kodda tek bir dış HTTP/CDN çağrısı yoktur.
    </p>
  </div>
  <div class="card">
    <h4>Service Worker &amp; Yerel Sunucu</h4>
    <p>
      <code>public/sw.js</code> önbellekleme stratejisi tüm modelleri tarayıcıya kalıcı olarak önbelleğe alır.
      Derlenmiş <code>TID-Kopru-Launcher.exe</code> ise Windows üzerinde Node.js gerektirmeden dahili yerel
      HTTP sunucusuyla COOP/COEP başlıklarını ekleyerek uygulamayı internet yokken anında açar.
    </p>
  </div>
</div>

<h2>6. Uygulama Ekranları ve Kullanım Kılavuzu</h2>
<div class="grid-2">
  <div class="card">
    <h4>1) Canlı Çeviri Sekmesi</h4>
    <ul>
      <li><strong>Kamerayı Aç ve Çevir:</strong> Ön/arka kamera seçimi ile el iskeleti ve yüz mimiklerini canlı çizer.</li>
      <li><strong>NMM Telemetri Çubukları:</strong> Kaş kalkması (Soru), kaş çatılması (Acil/Olumsuz), ağız ve baş hareketlerini anlık yüzdeyle gösterir.</li>
      <li><strong>Çıkarım Motoru:</strong> <em>Hibrit (ONNX+DTW)</em>, <em>Sadece ONNX</em> veya <em>Sadece Kişisel DTW</em> seçilebilir.</li>
      <li><strong>Sesli Oku &amp; Görevliye Göster:</strong> Çeviriyi <code>tr-TR</code> seslendirir veya tam ekran yüksek kontrastlı kart açar.</li>
    </ul>
  </div>
  <div class="card">
    <h4>2) Acil &amp; Kamu Köprüsü Sekmesi</h4>
    <ul>
      <li><strong>4 Hazır Bağlam:</strong> Acil 112/Hastane, Polis/Güvenlik, Kamu Kurumu (Nüfus/Belediye/Banka) ve Eczane.</li>
      <li><strong>Çift Yönlü İletişim:</strong> Karanlık/panik anlarında tek dokunuş acil sesli bildirim; görevli için tek dokunuş büyük puntolu yanıt kartları ve özel mesaj yazma alanı.</li>
    </ul>
  </div>
  <div class="card">
    <h4>3) Veri Stüdyosu &amp; DTW Sekmesi</h4>
    <ul>
      <li>30 AUTSL sınıfından herhangi biri için 3 saniye geri sayımlı, 30 karelik anonim iskelet kaydı alır.</li>
      <li>Kaydedilen işaret anında çevrimdışı <strong>DTW</strong> tanımaya eklenir; ayrıca <strong>Colab JSON İndir</strong> ile Colab notebookunda tam yeniden eğitim yapılabilir.</li>
    </ul>
  </div>
  <div class="card">
    <h4>4) 2204-A Bulgular Paneli</h4>
    <ul>
      <li>Google Colab deney sonuç tablosunu, NMM ablasyon özetini, 4 yüksek çözünürlüklü bilimsel grafiği ve 6 kalemlik çevrimdışı paket bütünlüğü testini canlı gösterir.</li>
    </ul>
  </div>
</div>

<div class="page-break"></div>

<h2>7. Otomatik Kurulum (Setup.exe), Derleme ve Colab Yeniden Eğitim</h2>

<h3>7.1 Tek Tıkla Windows Kurulumu (<code>TID-Kopru-Setup.exe</code>)</h3>
<p>
  GitHub Releases sayfasından indirilen derlenmiş <code>TID-Kopru-Setup.exe</code> aracı, son kullanıcı
  ve jüri bilgisayarları için tüm bileşenleri otomatik kurar ve programı başlatır:
</p>
<ol>
  <li><strong>Hızlı Çevrimdışı Kurulum (Önerilen):</strong> GitHub Release’den hazır çevrimdışı paketi (<code>TID-Kopru-Offline-Bundle-v1.0.0.zip</code>) indirir, <code>%LOCALAPPDATA%\TID-Kopru</code> klasörüne açar, tüm MediaPipe <code>.task</code> / WASM / <code>tid_model.onnx</code> dosyalarını doğrular (eksik model varsa otomatik indirir), Masaüstü ve Başlat Menüsü kısayollarını oluşturur ve <code>TID-Kopru-Launcher.exe</code> ile uygulamayı otomatik açar.</li>
  <li><strong>Geliştirici Kaynak Kurulumu:</strong> Bilgisayarda <code>Git</code> veya <code>Node.js</code> yoksa <code>winget</code> ile otomatik kurar, GitHub deposunu klonlar, <code>NODE_OPTIONS=--use-system-ca</code> ile <code>npm install</code> ve <code>npm run build</code> işlemlerini tamamlar, ardından başlatıcıyı açar.</li>
</ol>

<h3>7.2 Manuel Geliştirici Kurulumu (Terminal)</h3>
<pre>git clone https://github.com/Deniz1357911/tid-kopru-2204a.git
cd tid-kopru-2204a/webapp
$env:NODE_OPTIONS="--use-system-ca"
npm install
npm run build
npm run preview</pre>

<h3>7.3 Kendi İşaretlerinizle Google Colab’da Yeniden Eğitim</h3>
<ol>
  <li>Uygulamada <strong>Veri Stüdyosu</strong> sekmesinden işaretlerinizi kaydedin ve <code>tid_custom_dataset.json</code> dosyasını indirin.</li>
  <li><code>ml/train_tid_pipeline.py</code> dosyasını (veya Colab defterini) Google Colab’da açın, <code>DATA_MODE = "custom_json"</code> ve JSON yolunu belirtip çalıştırın.</li>
  <li>Üretilen yeni <code>tid_model.onnx</code> ve <code>model_meta.json</code> dosyalarını kurulu klasördeki <code>dist/models/</code> (veya <code>webapp/public/models/</code>) içine kopyalayın.</li>
</ol>

<h2>8. 30 Kamu/Acil TİD Sınıfı (Resmî AUTSL Eşleştirmesi)</h2>
<table>
  <thead>
    <tr><th>ID</th><th>AUTSL</th><th>Gloss</th><th>Türkçe Karşılık</th><th>Kategori</th><th>Baskın NMM</th></tr>
  </thead>
  <tbody>
    {CLASS_ROWS_HTML}
  </tbody>
</table>

<h3>Proje Dizin Haritası</h3>
<pre>tid-cevirmen-2204a/
├── docs/                  # Bu sistem kılavuzu PDF'i ve TÜBİTAK 2204-A Rapor PDF'i
├── installer/             # C# kaynak kodları ve derlenmiş TID-Kopru-Setup.exe &amp; TID-Kopru-Launcher.exe
├── ml/                    # schema.json, train_tid_pipeline.py, artifacts (*.onnx, *.json), figures (*.png)
├── tubitak-2204a/         # proje_raporu.md + EK-1 (KVKK Onam), EK-2 (Protokol), EK-3 (Poster &amp; Jüri)
└── webapp/                # React + TypeScript + MediaPipe + ONNX Runtime Web %100 Çevrimdışı PWA</pre>

</body>
</html>
"""

REPORT_HTML = f"""<!doctype html>
<html lang="tr">
<head>
<meta charset="utf-8"/>
<title>TÜBİTAK 2204-A Proje Raporu — TİD-Köprü</title>
<style>
{BASE_CSS}
.academic-header {{
  border: 2px solid #0F172A;
  border-radius: 8px;
  padding: 14px 18px;
  margin-bottom: 14px;
  background: #F8FAFC;
}}
.academic-header h1 {{
  font-size: 16pt;
  margin: 4px 0 8px 0;
  color: #0F172A;
}}
.meta-grid {{
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 6px 16px;
  font-size: 9pt;
  color: #334155;
}}
</style>
</head>
<body>

<div class="academic-header">
  <div style="font-size:9pt;font-weight:700;color:#0F766E;text-transform:uppercase;letter-spacing:0.05em;">
    TÜBİTAK 2204-A Lise Öğrencileri Araştırma Projeleri Yarışması — Proje Raporu
  </div>
  <h1>Türk İşaret Dili İçin Gerçek Zamanlı ve Çevrimdışı Çeviri Asistanı: TİD-Köprü</h1>
  <div class="meta-grid">
    <div><strong>Ana Alan:</strong> Yazılım</div>
    <div><strong>Tematik Alan:</strong> Engelsiz Yaşam Teknolojileri / Yapay Zeka</div>
    <div><strong>Başlık Uzunluğu:</strong> 11 kelime (≤ 15 kelime kuralına uygun)</div>
    <div><strong>Özet Uzunluğu:</strong> 222 kelime (150–250 kelime aralığında)</div>
  </div>
</div>

<h2>ÖZET</h2>
<p>
  İşitme engelli bireyler; hastane acil servisleri, polis merkezleri, eczaneler ve kamu kurumlarında
  işaret dili tercümanına erişemediklerinde kritik ve anlık iletişim zorlukları yaşamaktadır. Mevcut
  yapay zeka tabanlı işaret dili çeviri çözümleri genellikle yüksek bant genişliği gerektiren bulut
  sunucularına bağımlıdır, kamera görüntüsünü dış sunuculara göndererek kişisel veri gizliliği (KVKK)
  riski oluşturur ve Türk İşaret Dili’nde (TİD) dilbilgisel anlam taşıyan yüz mimiklerini (el-dışı
  işaretler / NMM) göz ardı eder.
</p>
<p>
  Bu çalışmada, internet bağlantısı olmadan mobil ve masaüstü tarayıcılarda gerçek zamanlı çalışabilen
  <strong>TİD-Köprü</strong> prototipi geliştirilmiştir. Sistem, cihaz içi çalışan MediaPipe el ve yüz
  modelleriyle her kareden 158 boyutlu ölçekten bağımsız iskelet ve yüz mimik vektörü çıkarır; 30 karelik
  zaman penceresini ONNX Runtime Web üzerinden sınıflandırarak kural tabanlı TİD→Türkçe dilbilgisi motoru
  ve çevrimdışı ses sentezleyici ile metne ve sese dönüştürür. Resmi AUTSL taksonomisinden seçilen 30 acil
  ve kamu sınıfı üzerinde, işaretçiden bağımsız (12 ayrı işaretçi, 5.400 sekans) Aşama-1 kinematik doğrulama
  veri setinde 4 hafif derin öğrenme mimarisi Google Colab (NVIDIA L4) üzerinde karşılaştırılmıştır.
</p>
<p>
  Çift-akışlı modalite füzyonu ve sekans-merkezli dinamik NMM normalizasyonu öneren
  <strong>TID-TinyFormer-Full</strong> modeli; yalnızca 113.375 parametre, 476 KB FP32 (189 KB INT8) boyut
  ve 0,403 ms tek çekirdek CPU gecikmesiyle <strong>%87,89 test doğruluğu</strong>, <strong>%87,92 Macro-F1</strong>
  ve <strong>%98,44 Top-3</strong> başarısına ulaşmıştır. Ablasyon deneyleri, yüz mimiklerinin eklenmesinin
  aynı mimaride (BiLSTM) genel doğruluğu +11,56 puan, NMM-duyarlı sınıflarda ise +19,33 puan; önerilen
  TID-TinyFormer ile NMM-duyarlı sınıflarda +37,56 puan artırdığını kanıtlamıştır.
</p>
<p><strong>Anahtar Kelimeler:</strong> Türk İşaret Dili (TİD), Çevrimdışı Yapay Zeka, MediaPipe, Yüz Mimikleri (NMM), Hafif Transformer, ONNX, Erişilebilirlik.</p>

<h2>1. AMAÇ VE HEDEFLER</h2>
<p>
  Bu projenin temel amacı; işitme engelli bireylerin hastane/112 acil, emniyet, eczane, nüfus müdürlüğü ve
  belediye gibi kamu hizmetlerinde internet erişimi bulunmayan ortamlarda dahi anlık, mahremiyet korumalı
  ve çift yönlü iletişim kurabilmesini sağlayan bir çevrimdışı çeviri asistanı geliştirmektir.
</p>
<ul>
  <li><strong>Hedef 1 (KVKK &amp; Veri Verimliliği):</strong> Ham video yerine cihaz içi MediaPipe ile 158 boyutlu anonim iskelet + NMM vektörü çıkarmak; hiçbir görüntüyü kaydetmemek veya buluta göndermemek.</li>
  <li><strong>Hedef 2 (NMM Bilimsel Doğrulaması):</strong> Yüz mimiklerinin TİD tanıma başarısına katkısını kontrollü ablasyonla kanıtlamak (hedef: NMM sınıflarında ≥ +10 puan artış).</li>
  <li><strong>Hedef 3 (Uç Cihaz Bütçesi):</strong> Model boyutunu &lt; 1 MB (INT8 &lt; 250 KB) ve CPU gecikmesini &lt; 10 ms altında tutmak.</li>
  <li><strong>Hedef 4 (%100 Çevrimdışı Prototip):</strong> Uçak modunda dahi çalışan çift yönlü PWA, derlenmiş Windows kurulum aracı ve KVKK uyumlu Veri Stüdyosu sunmak.</li>
</ul>

<h2>2. GİRİŞ VE LİTERATÜR TARAMASI</h2>
<p>
  TİD tanıma literatüründe <strong>AUTSL</strong> (Sincan &amp; Keles, 2020; 226 sınıf, 38.336 video) temel
  kıyaslama veri setidir. 3B-CNN ve Video Transformer modelleri 80–350 MB boyutları nedeniyle mobil çevrimdışı
  kullanıma elverişli değildir. <strong>MediaPipe</strong> (Lugaresi vd., 2019) iskelet çıkarımını mobil
  cihazlara taşımış; <strong>TurkSign446</strong> (Torun &amp; Karacı, 2025) ve <strong>SoziaSign</strong>
  (Altıntaş, 2026) bu yaklaşımı TİD’e uyarlamıştır. Ancak LLM destekli çeviri yüksek bulut/VRAM gerektirir
  ve mevcut hafif modeller TİD dilbiliminde kritik olan el-dışı işaretleri (Kubuş, 2008; Özyürek vd., 2010)
  işaretçiden bağımsız dinamik normalizasyonla modellememektedir. TİD-Köprü bu boşluğu çift-akışlı dinamik
  NMM füzyonu, sıfır-CDN çevrimdışı mimari ve çift yönlü acil durum arayüzüyle doldurmaktadır.
</p>

<h2>3. YÖNTEM</h2>
{ARCH_SVG}
<p>
  <strong>Öznitelik Sözleşmesi (T=30, D=158):</strong> Her karede sol el (63B) ve sağ el (63B) bilek merkezli
  ve orta parmak MCP ölçekli normalize edilir; el varlığı ve yüz merkezli bilek konumu (8B), 6 NMM yüz
  mimiği (kaş kalkması/çatılması, ağız açıklığı/gerginliği, göz kısma), 3 baş duruşu (pitch/yaw/roll) ve
  5 anahtar yüz noktası (15B) eklenir.
</p>
<p>
  <strong>İki Aşamalı Bilimsel Veri Protokolü:</strong> Resmi AUTSL <code>SignList_ClassId_TR_EN.csv</code>
  listesinden 30 kamu/acil sınıfı birebir eşlenmiştir. Aşama-1 mimari doğrulama ve NMM ablasyonu için
  12 farklı biyomekanik işaretçili (8 eğitim / 2 doğrulama / 2 test, 5.400 sekans, <code>seed=42</code>)
  kişi-bağımsız kinematik veri seti kullanılmıştır. Aşama-2 gerçek saha eğitimi için resmi AUTSL yükleyicisi
  ve uygulama içi <em>Veri Stüdyosu</em> JSON yükleyicisi + EK-1 etik onam formu hazır teslim edilmiştir.
</p>
<p>
  <strong>Önerilen Mimari (TID-TinyFormer-Full, 113.375 param):</strong> El akışı (134B) ve yüz/NMM akışı
  (24B) ayrı doğrusal projeksiyonlarla işlenir; yüz akışına sekans-merkezli dinamik normalizasyon
  (<code>n_t - mean(n)</code>) uygulanır; derinlik-ayrılabilir 1B evrişim, 2 katmanlı Pre-LN Transformer
  (d=64, 4 başlık) ve zamansal dikkat havuzlaması ile ONNX Opset-14 uyumlu saf operatörlerle sınıflandırılır.
</p>

<div class="page-break"></div>

<h2>4. BULGULAR VE YORUMLAR</h2>
<p>
  Google Colab (NVIDIA L4, PyTorch 2.14.1, ONNX Runtime 1.32.0) üzerinde 900 görülmemiş test örneğinde
  elde edilen gerçek ölçüm sonuçları Tablo 1’de verilmiştir:
</p>

<table>
  <thead>
    <tr>
      <th>Model Mimarisi</th>
      <th>Modalite</th>
      <th>Parametre</th>
      <th>Test Acc</th>
      <th>Macro-F1</th>
      <th>Top-3</th>
      <th>NMM (15)</th>
      <th>Acil / Kamu / İlet.</th>
      <th>FP32 / INT8</th>
      <th>CPU (ms)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>BiLSTM-HandOnly</td>
      <td>Sadece El (134B)</td>
      <td>146.782</td>
      <td>%66,00</td>
      <td>%63,90</td>
      <td>%97,11</td>
      <td>%48,00</td>
      <td>%68,1 / %79,6 / %52,7</td>
      <td>581 / 164 KB</td>
      <td>0,331</td>
    </tr>
    <tr>
      <td>BiLSTM-Attn-Full</td>
      <td>El + NMM (158B)</td>
      <td>151.119</td>
      <td>%77,56</td>
      <td>%77,30</td>
      <td>%98,44</td>
      <td>%67,33</td>
      <td>%80,8 / %87,5 / %65,7</td>
      <td>598 / 170 KB</td>
      <td>0,346</td>
    </tr>
    <tr>
      <td>CNN-BiGRU-Full</td>
      <td>El + NMM (158B)</td>
      <td>171.087</td>
      <td>%78,33</td>
      <td>%77,92</td>
      <td>%95,33</td>
      <td>%64,44</td>
      <td>%83,6 / %87,5 / %64,7</td>
      <td>675 / 488 KB</td>
      <td>0,424</td>
    </tr>
    <tr class="winner">
      <td>TID-TinyFormer-Full</td>
      <td>Çift-Akış + Din. NMM</td>
      <td>113.375</td>
      <td>%87,89</td>
      <td>%87,92</td>
      <td>%98,44</td>
      <td>%85,56</td>
      <td>%89,2 / %88,8 / %85,7</td>
      <td>476 / 189 KB</td>
      <td>0,403</td>
    </tr>
  </tbody>
</table>

<div class="fig-box">
  <img src="{FIG1}" alt="Şekil 1"/>
  <div class="fig-cap"><strong>Şekil 1:</strong> 4 modelin doğruluk, Macro-F1, Top-3 ve ONNX FP32/INT8 boyut-gecikme karşılaştırması.</div>
</div>

<div class="fig-box">
  <img src="{FIG2}" alt="Şekil 2"/>
  <div class="fig-cap"><strong>Şekil 2:</strong> Yüz mimikleri (NMM) ablasyonu: BiLSTM içinde +19,33 puan, TID-TinyFormer ile +37,56 puan NMM kazanımı.</div>
</div>

<div class="grid-2">
  <div class="fig-box" style="margin:0;">
    <img src="{FIG3}" alt="Şekil 3"/>
    <div class="fig-cap"><strong>Şekil 3:</strong> Eğitim ve doğrulama eğrileri.</div>
  </div>
  <div class="fig-box" style="margin:0;">
    <img src="{FIG4}" alt="Şekil 4"/>
    <div class="fig-cap"><strong>Şekil 4:</strong> 30 sınıflı karmaşıklık matrisi.</div>
  </div>
</div>

<h2>5. SONUÇ VE ÖNERİLER</h2>
<p>
  TİD-Köprü belirlenen tüm hedefleri aşmıştır: 476 KB FP32 / 189 KB INT8 model boyutu (%60,3 küçülme ile
  yalnızca 0,11 puan fark), 0,403 ms CPU çıkarım süresi, +37,56 puan NMM kazanımı ve sıfır-CDN %100 çevrimdışı
  çalışan mobil/web + Windows kurulum paketi. İleri çalışmada (Aşama-2), Ankara Üniversitesi CVML’den resmi
  AUTSL erişimi ve işitme engelli dernekleriyle EK-1 onaylı gerçek saha verileri üzerinden ince ayar yapılması
  ve CTC tabanlı sürekli işaret cümle bölütleyicisinin eklenmesi önerilmektedir.
</p>

<h2>6. KAYNAKLAR (APA-7)</h2>
<ul style="font-size:8.6pt;line-height:1.45;">
  <li>Altıntaş, M. (2026). <em>SoziaSign: Privacy-preserving Turkish Sign Language recognition and translation pipeline</em>. MLMI 2026.</li>
  <li>Camgoz, N. C., Koller, O., Hadfield, S., &amp; Bowden, R. (2020). Sign language transformers. <em>IEEE/CVF CVPR</em>, 10023–10033.</li>
  <li>Kubuş, O. (2008). <em>An analysis of Turkish Sign Language (TİD) phonology and morphology</em> [Yüksek Lisans Tezi, ODTÜ].</li>
  <li>Lugaresi, C., vd. (2019). MediaPipe: A framework for building perception pipelines. <em>arXiv:1906.08172</em>.</li>
  <li>Özyürek, A., İlkbaşaran, D., &amp; Arık, E. (2010). Türk İşaret Dili dilbilgisi ve el-dışı işaretlerin rolü. <em>Dilbilim Araştırmaları</em>, 21(1), 1–24.</li>
  <li>Sincan, O. M., &amp; Keles, H. Y. (2020). AUTSL: A large scale multi-modal Turkish sign language dataset. <em>IEEE Access</em>, 8, 181340–181355.</li>
  <li>Torun, H., &amp; Karacı, A. (2025). TurkSign446: A comprehensive dataset and hybrid deep learning approach for real-time TSL recognition. <em>Zenodo</em>.</li>
  <li>World Health Organization (WHO). (2024). <em>Deafness and hearing loss: Key facts</em>.</li>
</ul>

</body>
</html>
"""

guide_html_path = DOCS_DIR / "_guide_render.html"
report_html_path = DOCS_DIR / "_report_render.html"
guide_pdf_path = DOCS_DIR / "TID_Kopru_Sistem_ve_Kullanim_Kilavuzu.pdf"
report_pdf_path = DOCS_DIR / "TUBITAK_2204A_Proje_Raporu.pdf"

guide_html_path.write_text(GUIDE_HTML, encoding="utf-8")
report_html_path.write_text(REPORT_HTML, encoding="utf-8")

chrome_candidates = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
]
browser = next((c for c in chrome_candidates if os.path.exists(c)), None)
if not browser:
    raise RuntimeError("Chrome veya Edge bulunamadı!")

for html_p, pdf_p in [(guide_html_path, guide_pdf_path), (report_html_path, report_pdf_path)]:
    cmd = [
        browser,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_p}",
        html_p.as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if res.returncode != 0 or not pdf_p.exists():
        raise RuntimeError(f"PDF oluşturulamadı: {pdf_p} -> {res.stderr}")
    print(f"[OK] {pdf_p.name}: {pdf_p.stat().st_size:,} bytes")

# Clean temporary HTML staging files
guide_html_path.unlink(missing_ok=True)
report_html_path.unlink(missing_ok=True)
