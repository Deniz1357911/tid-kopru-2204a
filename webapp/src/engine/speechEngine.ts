export function speakTurkish(text: string, options?: { urgent?: boolean; rate?: number }): boolean {
  if (typeof window === 'undefined' || !('speechSynthesis' in window) || !text.trim()) {
    return false;
  }
  try {
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(text);
    utter.lang = 'tr-TR';
    utter.rate = options?.rate ?? (options?.urgent ? 1.05 : 0.96);
    utter.pitch = options?.urgent ? 1.08 : 1.0;
    utter.volume = 1.0;

    const voices = window.speechSynthesis.getVoices();
    const trVoice =
      voices.find((v) => v.lang.toLowerCase().startsWith('tr') && v.localService) ||
      voices.find((v) => v.lang.toLowerCase().startsWith('tr'));
    if (trVoice) {
      utter.voice = trVoice;
    }

    window.speechSynthesis.speak(utter);
    return true;
  } catch {
    return false;
  }
}

export function playUrgentTone(): void {
  try {
    const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    const ctx = new AudioCtx();
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(880, ctx.currentTime);
    osc.frequency.setValueAtTime(660, ctx.currentTime + 0.14);
    gain.gain.setValueAtTime(0.12, ctx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.3);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start();
    osc.stop(ctx.currentTime + 0.32);
  } catch {
    // Ignore audio context restriction
  }
}
