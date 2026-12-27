import { TID_CLASSES } from '../data/tidSchema';
import type { NmmMood } from './featureExtractor';

export interface TranslatedUtterance {
  sentence: string;
  isUrgent: boolean;
  isQuestion: boolean;
  glossList: string[];
  nmmApplied: NmmMood;
}

const PHRASE_RULES: Array<{
  requires: string[];
  sentence: string;
  urgent?: boolean;
  question?: boolean;
}> = [
  { requires: ['YARDIM', 'KAZA'], sentence: 'Kaza oldu! Acil yardım gerekiyor!', urgent: true },
  { requires: ['KAZA', 'POLIS'], sentence: 'Kaza oldu, lütfen acil polis çağırın!', urgent: true },
  { requires: ['KAZA', 'DOKTOR'], sentence: 'Kaza oldu, acil doktor ve ambulans gerekiyor!', urgent: true },
  { requires: ['YARDIM', 'ACELE'], sentence: 'Acil yardıma ihtiyacım var, lütfen hemen destek olun!', urgent: true },
  { requires: ['TEHLIKE', 'POLIS'], sentence: 'Tehlike var! Lütfen acil polis çağırın!', urgent: true },
  { requires: ['YARDIM', 'POLIS'], sentence: 'Acil polis yardımına ihtiyacım var!', urgent: true },
  { requires: ['HASTA', 'DOKTOR'], sentence: 'Hastayım, acil doktor ile görüşmem gerekiyor.', urgent: true },
  { requires: ['HASTA', 'HASTANE', 'NEREDE'], sentence: 'Hastayım, en yakın hastane nerede?', urgent: true, question: true },
  { requires: ['HASTANE', 'NEREDE'], sentence: 'En yakın hastane nerede?', question: true },
  { requires: ['ECZANE', 'NEREDE'], sentence: 'En yakın eczane nerede?', question: true },
  { requires: ['ECZANE', 'ILAC'], sentence: 'Eczaneden ilaç almam gerekiyor.' },
  { requires: ['TUVALET', 'NEREDE'], sentence: 'Tuvalet nerede, tarif eder misiniz?', question: true },
  { requires: ['KIMLIK', 'YOK'], sentence: 'Kimliğim şu an yanımda yok.' },
  { requires: ['KIMLIK', 'VAR'], sentence: 'Kimliğim yanımda, gösterebilirim.' },
  { requires: ['BILGI_VERMEK', 'MUDUR'], sentence: 'Danışma ve yetkili/müdür ile görüşmek istiyorum.' },
  { requires: ['PARA', 'NASIL'], sentence: 'Ödeme işlemini nasıl yapabilirim?', question: true },
  { requires: ['BEKLEMEK', 'NEREDE'], sentence: 'Nerede beklemem gerekiyor?', question: true },
  { requires: ['SELAM', 'YARDIM'], sentence: 'Merhaba, işitme engelliyim. Bana yardımcı olur musunuz?', question: true },
  { requires: ['ILAC', 'NASIL'], sentence: 'Bu ilacı nasıl kullanmalıyım? Lütfen yazar mısınız?', question: true },
];

const SINGLE_SIGN_TEMPLATES: Record<string, { text: string; urgent?: boolean; question?: boolean }> = {
  YARDIM: { text: 'Yardıma ihtiyacım var!', urgent: true },
  ACELE: { text: 'Acil bir durumum var!', urgent: true },
  KAZA: { text: 'Kaza oldu, acil destek gerekiyor!', urgent: true },
  TEHLIKE: { text: 'Tehlike var, lütfen yardım edin!', urgent: true },
  POLIS: { text: 'Polis çağırmam gerekiyor!', urgent: true },
  DOKTOR: { text: 'Doktora ihtiyacım var.', urgent: true },
  HASTANE: { text: 'Hastaneye gitmem gerekiyor.' },
  HASTA: { text: 'Kendimi hasta hissediyorum.', urgent: true },
  ILAC: { text: 'İlaca ihtiyacım var.' },
  ECZANE: { text: 'Eczane arıyorum.' },
  IGNE: { text: 'İğne / enjeksiyon işlemim var.' },
  YARABANDI: { text: 'Yara bandı / pansuman gerekiyor.' },
  KIMLIK: { text: 'Kimlik işlemim var.' },
  BEKLEMEK: { text: 'Sıramı bekliyorum.' },
  BILGI_VERMEK: { text: 'Bilgi almak istiyorum.' },
  DEVLET: { text: 'Kamu kurumu işlemi için geldim.' },
  MUDUR: { text: 'Yetkili / müdür ile görüşmek istiyorum.' },
  PARA: { text: 'Ödeme / ücret hakkında bilgi almak istiyorum.' },
  TELEFON: { text: 'Telefon ile iletişim kurmam gerekiyor.' },
  TUVALET: { text: 'Tuvalet nerede?', question: true },
  SELAM: { text: 'Merhaba, işitme engelliyim.' },
  TESEKKUR: { text: 'Teşekkür ederim.' },
  EVET: { text: 'Evet.' },
  HAYIR: { text: 'Hayır.' },
  NEREDE: { text: 'Bu yer nerede?', question: true },
  NASIL: { text: 'Nasıl yapmalıyım?', question: true },
  BEN: { text: 'Ben...' },
  TAMAM: { text: 'Tamam, anladım.' },
  VAR: { text: 'Var.' },
  YOK: { text: 'Yok.' },
};

/**
 * Offline rule-based TİD Gloss + Non-Manual Marker (NMM) -> Natural Turkish composer.
 * Zero cloud API needed; handles SOV gloss ordering and facial grammar markers.
 */
export function translateGlossSequence(glosses: string[], dominantNmm: NmmMood): TranslatedUtterance {
  const cleaned = glosses.filter(Boolean);
  if (cleaned.length === 0) {
    return {
      sentence: '',
      isUrgent: false,
      isQuestion: false,
      glossList: [],
      nmmApplied: dominantNmm,
    };
  }

  const set = new Set(cleaned);

  // 1. Check multi-gloss semantic rules first (longest match priority)
  const sortedRules = [...PHRASE_RULES].sort((a, b) => b.requires.length - a.requires.length);
  for (const rule of sortedRules) {
    if (rule.requires.every((g) => set.has(g))) {
      let sentence = rule.sentence;
      const isUrgent = Boolean(rule.urgent || dominantNmm === 'urgent');
      const isQuestion = Boolean(rule.question || dominantNmm === 'question');
      if (dominantNmm === 'urgent' && !sentence.endsWith('!')) {
        sentence = `ACİL: ${sentence}`;
      }
      return { sentence, isUrgent, isQuestion, glossList: cleaned, nmmApplied: dominantNmm };
    }
  }

  // 2. Single-gloss smart template with NMM grammar modulation
  if (cleaned.length === 1) {
    const g = cleaned[0];
    const tpl = SINGLE_SIGN_TEMPLATES[g];
    if (tpl) {
      let text = tpl.text;
      let isQuestion = Boolean(tpl.question);
      const isUrgent = Boolean(tpl.urgent || dominantNmm === 'urgent');

      if (dominantNmm === 'question' && !isQuestion && !['EVET', 'HAYIR', 'TESEKKUR', 'SELAM'].includes(g)) {
        const item = TID_CLASSES.find((c) => c.gloss === g);
        text = `${item ? item.tr : g} nerede veya nasıl ulaşabilirim?`;
        isQuestion = true;
      } else if (dominantNmm === 'negative' && !['HAYIR', 'YOK'].includes(g)) {
        const item = TID_CLASSES.find((c) => c.gloss === g);
        text = `${item ? item.tr : g} yok / istemiyorum.`;
      } else if (dominantNmm === 'urgent' && !text.endsWith('!')) {
        text = `Acil! ${text}`;
      }

      return { sentence: text, isUrgent, isQuestion, glossList: cleaned, nmmApplied: dominantNmm };
    }
  }

  // 3. Compositional fallback for arbitrary TİD gloss chains
  const words = cleaned.map((g) => {
    const found = TID_CLASSES.find((c) => c.gloss === g);
    return found ? found.tr : g;
  });

  const isUrgent =
    dominantNmm === 'urgent' ||
    cleaned.some((g) => ['YARDIM', 'ACELE', 'KAZA', 'TEHLIKE', 'POLIS', 'HASTA'].includes(g));
  const isQuestion =
    dominantNmm === 'question' || cleaned.some((g) => ['NEREDE', 'NASIL'].includes(g));

  let joined = words.join(' — ');
  if (isQuestion && !joined.endsWith('?')) joined += '?';
  else if (isUrgent && !joined.endsWith('!')) joined = `ACİL: ${joined}!`;
  else if (!joined.endsWith('.')) joined += '.';

  return {
    sentence: joined,
    isUrgent,
    isQuestion,
    glossList: cleaned,
    nmmApplied: dominantNmm,
  };
}
