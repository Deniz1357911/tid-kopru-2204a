export type SignCategory = 'acil' | 'kamu' | 'iletisim';
export type NmmHint = 'urgent' | 'pain' | 'question' | 'affirmative' | 'negative' | 'neutral';

export interface TidClassItem {
  id: number;
  autslId: number;
  gloss: string;
  tr: string;
  en: string;
  category: SignCategory;
  nmmHint: NmmHint;
  tip: string;
}

export const SEQUENCE_LENGTH = 30;
export const FEATURE_DIM = 158;

export const TID_CLASSES: TidClassItem[] = [
  { id: 0, autslId: 211, gloss: 'YARDIM', tr: 'Yardım', en: 'help', category: 'acil', nmmHint: 'urgent', tip: 'Bir yumruk diğer avuç üstünde yukarı kaldırılır, kaşlar hafif çatık' },
  { id: 1, autslId: 1, gloss: 'ACELE', tr: 'Acil / Acele', en: 'hurry', category: 'acil', nmmHint: 'urgent', tip: 'İki el göğüs önünde hızlıca dairesel/ileri hareket eder' },
  { id: 2, autslId: 52, gloss: 'DOKTOR', tr: 'Doktor', en: 'doctor', category: 'acil', nmmHint: 'neutral', tip: 'Bilekte nabız tutma işareti' },
  { id: 3, autslId: 83, gloss: 'HASTANE', tr: 'Hastane', en: 'hospital', category: 'acil', nmmHint: 'neutral', tip: 'Omuz/kol üzerinde artı (+) sağlık sembolü çizimi' },
  { id: 4, autslId: 82, gloss: 'HASTA', tr: 'Hasta', en: 'ill', category: 'acil', nmmHint: 'pain', tip: 'Alın veya göğüs bölgesinde bitkin/ağrı mimikli dokunuş' },
  { id: 5, autslId: 96, gloss: 'ILAC', tr: 'İlaç', en: 'medicine', category: 'acil', nmmHint: 'neutral', tip: 'Ağıza hap/ilaç alma hareketi' },
  { id: 6, autslId: 58, gloss: 'ECZANE', tr: 'Eczane', en: 'pharmacy', category: 'acil', nmmHint: 'neutral', tip: 'Avuç içinde ezme + mekan işareti' },
  { id: 7, autslId: 108, gloss: 'KAZA', tr: 'Kaza', en: 'accident', category: 'acil', nmmHint: 'urgent', tip: 'İki yumruğun ortada çarpışma hareketi, gergin mimik' },
  { id: 8, autslId: 162, gloss: 'POLIS', tr: 'Polis', en: 'police', category: 'acil', nmmHint: 'urgent', tip: 'Göğüs rozeti veya omuz apoleti işareti' },
  { id: 9, autslId: 192, gloss: 'TEHLIKE', tr: 'Tehlike', en: 'danger', category: 'acil', nmmHint: 'urgent', tip: 'Çift el uyarılı ileri itiş, kaş çatılması' },
  { id: 10, autslId: 95, gloss: 'IGNE', tr: 'İğne / Enjeksiyon', en: 'needle', category: 'acil', nmmHint: 'pain', tip: 'Üst kola enjeksiyon yapma hareketi' },
  { id: 11, autslId: 210, gloss: 'YARABANDI', tr: 'Yara Bandı / Pansuman', en: 'band-aid', category: 'acil', nmmHint: 'neutral', tip: 'El sırtına çapraz bant yapıştırma hareketi' },
  { id: 12, autslId: 112, gloss: 'KIMLIK', tr: 'Kimlik', en: 'identity', category: 'kamu', nmmHint: 'neutral', tip: 'Başparmak-işaret parmağı ile kart dikdörtgeni gösterimi' },
  { id: 13, autslId: 29, gloss: 'BEKLEMEK', tr: 'Beklemek', en: 'wait', category: 'kamu', nmmHint: 'neutral', tip: 'Açık avuçlar öne/yukarı sabit duruş' },
  { id: 14, autslId: 33, gloss: 'BILGI_VERMEK', tr: 'Bilgi Vermek / Danışma', en: 'inform', category: 'kamu', nmmHint: 'neutral', tip: 'Alından karşıya doğru açılan el hareketi' },
  { id: 15, autslId: 51, gloss: 'DEVLET', tr: 'Devlet / Kamu', en: 'government', category: 'kamu', nmmHint: 'neutral', tip: 'Alın hizasından öne kurumsal işaret' },
  { id: 16, autslId: 134, gloss: 'MUDUR', tr: 'Müdür / Yetkili', en: 'manager', category: 'kamu', nmmHint: 'neutral', tip: 'Üst kademe / yaka işareti' },
  { id: 17, autslId: 154, gloss: 'PARA', tr: 'Para / Ödeme', en: 'money', category: 'kamu', nmmHint: 'neutral', tip: 'Başparmak ve işaret parmağı sürtme hareketi' },
  { id: 18, autslId: 193, gloss: 'TELEFON', tr: 'Telefon', en: 'telephone', category: 'kamu', nmmHint: 'neutral', tip: 'Kulak-ağız hizasında ahize (Y) el şekli' },
  { id: 19, autslId: 200, gloss: 'TUVALET', tr: 'Tuvalet', en: 'toilet', category: 'kamu', nmmHint: 'question', tip: 'T el şekli hafif sallama + soru kaşı' },
  { id: 20, autslId: 173, gloss: 'SELAM', tr: 'Merhaba / Selam', en: 'hi', category: 'iletisim', nmmHint: 'neutral', tip: 'Alından dışa doğru el sallama / selamlama' },
  { id: 21, autslId: 196, gloss: 'TESEKKUR', tr: 'Teşekkür Ederim', en: 'thanks', category: 'iletisim', nmmHint: 'neutral', tip: 'Çeneden öne doğru açık avuç hareketi' },
  { id: 22, autslId: 65, gloss: 'EVET', tr: 'Evet', en: 'yes', category: 'iletisim', nmmHint: 'affirmative', tip: 'Baş öne onay sallaması ile el onayı' },
  { id: 23, autslId: 86, gloss: 'HAYIR', tr: 'Hayır', en: 'no', category: 'iletisim', nmmHint: 'negative', tip: 'Baş hafif yukarı/yana + işaret parmağı ret' },
  { id: 24, autslId: 138, gloss: 'NEREDE', tr: 'Nerede?', en: 'where', category: 'iletisim', nmmHint: 'question', tip: 'Avuçlar yukarı hafif sallanır, kaşlar kalkık (soru mimiği)' },
  { id: 25, autslId: 136, gloss: 'NASIL', tr: 'Nasıl?', en: 'how', category: 'iletisim', nmmHint: 'question', tip: 'İki el bilekten dışa döner, kaşlar soru pozisyonunda' },
  { id: 26, autslId: 30, gloss: 'BEN', tr: 'Ben', en: 'I', category: 'iletisim', nmmHint: 'neutral', tip: 'İşaret parmağı göğüs ortasını gösterir' },
  { id: 27, autslId: 186, gloss: 'TAMAM', tr: 'Tamam / Anladım', en: 'okay', category: 'iletisim', nmmHint: 'affirmative', tip: 'Onay baş hareketi ile açık el/O-K işareti' },
  { id: 28, autslId: 204, gloss: 'VAR', tr: 'Var', en: 'existing', category: 'iletisim', nmmHint: 'affirmative', tip: 'Başparmak yukarı / öne onay hareketi' },
  { id: 29, autslId: 220, gloss: 'YOK', tr: 'Yok', en: 'absent', category: 'iletisim', nmmHint: 'negative', tip: 'Eller dışa açılır, kaş çatık ve baş olumsuz' },
];

export interface PublicScenario {
  id: 'acil112' | 'polis' | 'kamu' | 'eczane';
  title: string;
  subtitle: string;
  badge: string;
  deafQuickPhrases: string[];
  officerReplies: { label: string; detail: string }[];
}

export const PUBLIC_SCENARIOS: PublicScenario[] = [
  {
    id: 'acil112',
    title: 'Acil 112 / Hastane',
    subtitle: 'Tıbbi müdahale, triyaj ve acil yardım iletişimi',
    badge: '112 ACİL',
    deafQuickPhrases: [
      'İşitme engelliyim. Acil doktora ihtiyacım var.',
      'Kaza oldu, lütfen 112 ambulans çağırın!',
      'Çok ağrım var, nefes almakta zorlanıyorum.',
      'Düzenli kullandığım ilaçlarım ve alerjim var.',
    ],
    officerReplies: [
      { label: 'Nereniz ağrıyor? Lütfen gösterin.', detail: 'El ile ağrıyan bölgeyi işaret edebilirsiniz.' },
      { label: 'Alerjiniz veya kronik hastalığınız var mı?', detail: 'Evet / Hayır veya telefonunuzdaki notu gösterin.' },
      { label: 'Doktor hemen geliyor, burada bekleyin.', detail: 'Triyaj kaydınız alındı, sıra sizde.' },
      { label: 'Kimliğinizi (T.C. Kimlik Kartı) görebilir miyim?', detail: 'Kayıt işlemi için gereklidir.' },
    ],
  },
  {
    id: 'polis',
    title: 'Polis / Güvenlik',
    subtitle: 'Acil güvenlik ihbarı, kayıp eşya ve tutanak',
    badge: '112 GÜVENLİK',
    deafQuickPhrases: [
      'İşitme engelliyim, yazılı veya bu uygulama ile iletişim kuralım.',
      'Tehlike altındayım, acil polis yardımı istiyorum!',
      'Kimliğim veya çantam kayboldu, tutanak tutmak istiyorum.',
      'Trafik kazası oldu, destek gerekiyor.',
    ],
    officerReplies: [
      { label: 'Güvendesiniz. Sakin olun, yazarak anlaşabiliriz.', detail: 'Sorununuzu telefon ekranından gösterebilirsiniz.' },
      { label: 'Olay nerede ve ne zaman oldu?', detail: 'Konum veya adres gösterebilirsiniz.' },
      { label: 'Kimliğinizi kontrol etmem gerekiyor.', detail: 'Lütfen kimlik kartınızı uzatın.' },
      { label: 'İşaret dili tercümanı desteği talep edildi.', detail: 'Gerekirse görüntülü tercüman bağlanacaktır.' },
    ],
  },
  {
    id: 'kamu',
    title: 'Kamu Kurumu (Nüfus / Belediye / Banka)',
    subtitle: 'Gişe işlemleri, sıra takibi ve danışma',
    badge: 'KAMU GİŞE',
    deafQuickPhrases: [
      'Merhaba, işitme engelliyim. Danışma ve işlem için geldim.',
      'Kimlik / ikametgah belgesi almak istiyorum.',
      'Sıra numaramı takip etmekte zorlanıyorum, sıram gelince haber verir misiniz?',
      'Yetkili / müdür ile görüşmek istiyorum.',
    ],
    officerReplies: [
      { label: 'Hoş geldiniz. Kimlik kartınızı alabilir miyim?', detail: 'İşleminizi hemen başlatıyorum.' },
      { label: 'Lütfen bu formu inceleyip imzalayın.', detail: 'Anlamadığınız yeri işaret edebilirsiniz.' },
      { label: 'İşleminiz tamamlandı, belgeniz hazır.', detail: 'Başka bir isteğiniz var mı?' },
      { label: 'Lütfen 5 dakika bekleyin, sıranız gelince el işareti vereceğim.', detail: 'Ekranı takip edebilirsiniz.' },
    ],
  },
  {
    id: 'eczane',
    title: 'Eczane',
    subtitle: 'Reçete teslimi, ilaç kullanım dozu ve ödeme',
    badge: 'ECZANE',
    deafQuickPhrases: [
      'Merhaba, işitme engelliyim. Reçetemi / ilaçlarımı almak istiyorum.',
      'Bu ilacı günde kaç kez, aç mı tok mu kullanmalıyım? Lütfen yazın.',
      'Ağrı kesici / yara bandı / pansuman malzemesi arıyorum.',
      'Toplam ödeme tutarı ne kadar?',
    ],
    officerReplies: [
      { label: 'Sabah - Akşam TOK karnına günde 2 kez.', detail: 'Kutunun üzerine de yazıyorum.' },
      { label: 'Günde 1 kez AÇ karnına (kahvaltıdan önce).', detail: 'Bol su ile içiniz.' },
      { label: 'T.C. Kimlik numaranızı veya reçete kodunu gösterir misiniz?', detail: 'Sistemden sorguluyorum.' },
      { label: 'İlaçlarınız hazır, geçmiş olsun.', detail: 'Kullanım talimatları kutu üzerinde yazılı.' },
    ],
  },
];
