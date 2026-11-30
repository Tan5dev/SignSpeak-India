export interface SpeechSpeakOptions {
  voiceURI?: string;
  rate?: number;
  pitch?: number;
  onStart?: () => void;
  onEnd?: () => void;
  onError?: (errorMessage: string) => void;
}

/**
 * Decoupled browser Text-to-Speech (TTS) service for English audio output.
 * Intentionally separated from hand tracking and ML recognition modules.
 */
class BrowserSpeechService {
  public isSupported(): boolean {
    return typeof window !== 'undefined' && 'speechSynthesis' in window && 'SpeechSynthesisUtterance' in window;
  }

  public getEnglishVoices(): SpeechSynthesisVoice[] {
    if (!this.isSupported()) return [];
    const allVoices = window.speechSynthesis.getVoices();
    const english = allVoices.filter((voice) => voice.lang.toLowerCase().startsWith('en'));

    // Prioritize Indian English (en-IN) voices first for SignSpeak India
    return english.sort((a, b) => {
      const aIsIn = a.lang.toLowerCase() === 'en-in' ? 0 : 1;
      const bIsIn = b.lang.toLowerCase() === 'en-in' ? 0 : 1;
      if (aIsIn !== bIsIn) return aIsIn - bIsIn;
      return a.name.localeCompare(b.name);
    });
  }

  public speak(text: string, options: SpeechSpeakOptions = {}): boolean {
    const trimmed = text.trim();
    if (!trimmed) {
      options.onError?.('There is no text to speak.');
      return false;
    }

    if (!this.isSupported()) {
      options.onError?.('Text-to-Speech is not supported in this browser.');
      return false;
    }

    try {
      window.speechSynthesis.cancel();
      const utterance = new SpeechSynthesisUtterance(trimmed);
      utterance.lang = 'en-IN';
      utterance.rate = options.rate ?? 1;
      utterance.pitch = options.pitch ?? 1;

      const voices = this.getEnglishVoices();
      if (options.voiceURI) {
        const selected = voices.find((v) => v.voiceURI === options.voiceURI);
        if (selected) {
          utterance.voice = selected;
          utterance.lang = selected.lang;
        }
      } else if (voices.length > 0) {
        utterance.voice = voices[0];
        utterance.lang = voices[0].lang;
      }

      utterance.onstart = () => options.onStart?.();
      utterance.onend = () => options.onEnd?.();
      utterance.onerror = (event) => {
        if (event.error === 'interrupted' || event.error === 'canceled') {
          options.onEnd?.();
          return;
        }
        options.onError?.(`Speech synthesis failed (${event.error}).`);
      };

      window.speechSynthesis.speak(utterance);
      return true;
    } catch (error) {
      const msg = error instanceof Error ? error.message : 'Unable to start speech synthesis.';
      options.onError?.(msg);
      return false;
    }
  }

  public stop(): void {
    if (!this.isSupported()) return;
    window.speechSynthesis.cancel();
  }
}

export const speechService = new BrowserSpeechService();
