import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  Camera,
  CameraOff,
  CheckCircle2,
  Code2,
  Eye,
  EyeOff,
  FlipHorizontal2,
  Hand,
  History,
  Info,
  Loader2,
  RotateCcw,
  Trash2,
  Volume2,
  VolumeX,
} from 'lucide-react';
import { useHandTrackingCamera } from '../hooks/useHandTrackingCamera';
import { islRecognitionEngine } from '../services/recognition/ISLGestureRecognizer';
import { speechService } from '../services/speech/SpeechService';
import type {
  DetectedHand,
  RecognitionStatus,
  TranslationHistoryItem,
} from '../types/isl';

const SPEECH_TEST_PHRASES = [
  'Hello, welcome to SignSpeak India.',
  'Thank you for your help.',
  'Please repeat that slowly.',
  'I need water, please.',
];

export const LiveTranslatorPage: React.FC = () => {
  const [recognitionStatus, setRecognitionStatus] = useState<RecognitionStatus>('camera_off');
  const [statusDetail, setStatusDetail] = useState<string>(
    'Camera inactive. Click Start Camera to begin browser hand landmark tracking.'
  );

  const [recognizedText, setRecognizedText] = useState<string>('');
  const [confidence, setConfidence] = useState<number | null>(null);
  const [manualSpeechText, setManualSpeechText] = useState<string>('');
  const [showModelContract, setShowModelContract] = useState<boolean>(false);

  // Speech state (decoupled from recognition)
  const [voices, setVoices] = useState<SpeechSynthesisVoice[]>([]);
  const [selectedVoiceURI, setSelectedVoiceURI] = useState<string>('');
  const [speechRate, setSpeechRate] = useState<number>(1.0);
  const [isSpeaking, setIsSpeaking] = useState<boolean>(false);
  const [speechError, setSpeechError] = useState<string | null>(null);

  // Translation history
  const [history, setHistory] = useState<TranslationHistoryItem[]>([]);

  const lastEvalTimeRef = useRef<number>(0);

  const hasConnectedModel = islRecognitionEngine.hasConnectedModel();
  const modelMeta = islRecognitionEngine.getModelMetadata();

  // Load English TTS voices
  useEffect(() => {
    if (!speechService.isSupported()) return;

    const loadVoices = () => {
      const englishVoices = speechService.getEnglishVoices();
      setVoices(englishVoices);
      if (englishVoices.length > 0) {
        setSelectedVoiceURI((prev) =>
          prev && englishVoices.some((v) => v.voiceURI === prev)
            ? prev
            : englishVoices[0].voiceURI
        );
      }
    };

    loadVoices();
    window.speechSynthesis.addEventListener('voiceschanged', loadVoices);
    return () => {
      window.speechSynthesis.removeEventListener('voiceschanged', loadVoices);
      speechService.stop();
    };
  }, []);

  const appendHistory = useCallback(
    (text: string, conf: number | null, source: 'isl-model' | 'speech-test', handCount: number) => {
      const clean = text.trim();
      if (!clean) return;
      setHistory((prev) => {
        const entry: TranslationHistoryItem = {
          id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
          text: clean,
          confidence: conf,
          source,
          timestamp: Date.now(),
          handCount,
        };
        return [entry, ...prev].slice(0, 30);
      });
    },
    []
  );

  const handleHandsFrame = useCallback(
    (hands: DetectedHand[]) => {
      const now = performance.now();
      if (now - lastEvalTimeRef.current < 90) return;
      lastEvalTimeRef.current = now;

      if (hands.length === 0) {
        setRecognitionStatus('no_hand');
        setStatusDetail('No hand detected. Position one or both hands clearly in view.');
        setConfidence(null);
        return;
      }

      void islRecognitionEngine.evaluate(hands).then((evalResult) => {
        if (evalResult.status === 'model_not_connected') {
          setRecognitionStatus('landmarks_no_model');
          setStatusDetail('Landmarks detected – recognition model not connected');
          setConfidence(null);
        } else if (evalResult.status === 'recognized' && evalResult.recognizedText) {
          setRecognitionStatus('recognized');
          setStatusDetail(evalResult.message);
          setConfidence(evalResult.confidence);
          setRecognizedText((prev) => {
            if (prev === evalResult.recognizedText) return prev;
            appendHistory(
              evalResult.recognizedText ?? '',
              evalResult.confidence,
              'isl-model',
              hands.length
            );
            return evalResult.recognizedText ?? '';
          });
        } else {
          setRecognitionStatus('landmarks_no_model');
          setStatusDetail(evalResult.message);
        }
      });
    },
    [appendHistory]
  );

  const handleCameraStopped = useCallback(() => {
    islRecognitionEngine.clearBuffer();
    setConfidence(null);
    setRecognitionStatus('camera_off');
    setStatusDetail(
      'Camera inactive. Click Start Camera to begin browser hand landmark tracking.'
    );
  }, []);

  const {
    videoRef,
    canvasRef,
    cameraState,
    cameraError,
    mirrored,
    setMirrored,
    showLandmarks,
    setShowLandmarks,
    detectedHands,
    startCamera,
    stopCamera,
  } = useHandTrackingCamera({
    onHandsFrame: handleHandsFrame,
    onCameraStopped: handleCameraStopped,
  });

  useEffect(() => {
    if (cameraState === 'requesting_permission') {
      setRecognitionStatus('initializing');
      setStatusDetail('Requesting webcam permission...');
    } else if (cameraState === 'loading_tracker') {
      setRecognitionStatus('initializing');
      setStatusDetail('Loading MediaPipe Hand Landmarker (up to 2 hands)...');
    } else if (cameraState === 'active' && detectedHands.length === 0 && recognitionStatus === 'initializing') {
      setRecognitionStatus('no_hand');
      setStatusDetail('No hand detected. Position one or both hands clearly in view.');
    } else if (cameraState === 'error' && cameraError) {
      setRecognitionStatus('error');
      setStatusDetail(cameraError);
    }
  }, [cameraState, cameraError, detectedHands.length, recognitionStatus]);

  const activeOutputText = recognizedText.trim() || manualSpeechText.trim();

  const handleClearText = () => {
    setRecognizedText('');
    setManualSpeechText('');
    setConfidence(null);
    setSpeechError(null);
  };

  const handleSpeak = (textOverride?: string, recordToHistory = true) => {
    const targetText = (textOverride ?? activeOutputText).trim();
    if (!targetText) {
      setSpeechError('No text available to speak. Enter a test phrase or connect an ISL model.');
      return;
    }

    setSpeechError(null);
    const started = speechService.speak(targetText, {
      voiceURI: selectedVoiceURI,
      rate: speechRate,
      onStart: () => setIsSpeaking(true),
      onEnd: () => setIsSpeaking(false),
      onError: (msg) => {
        setIsSpeaking(false);
        setSpeechError(msg);
      },
    });

    if (started && recordToHistory && !textOverride) {
      appendHistory(
        targetText,
        recognizedText.trim() ? confidence : null,
        recognizedText.trim() ? 'isl-model' : 'speech-test',
        detectedHands.length
      );
    }
  };

  const handleStopSpeech = () => {
    speechService.stop();
    setIsSpeaking(false);
  };

  const landmarkCount = detectedHands.reduce((sum, hand) => sum + hand.landmarks.length, 0);

  const renderStatusIndicator = () => {
    switch (recognitionStatus) {
      case 'initializing':
        return {
          icon: <Loader2 className="w-4 h-4 text-cyan-300 animate-spin shrink-0" />,
          label: 'Initializing',
          toneClass: 'text-cyan-300 border-cyan-400/25 bg-cyan-400/10',
        };
      case 'landmarks_no_model':
        return {
          icon: <Hand className="w-4 h-4 text-amber-300 shrink-0" />,
          label: 'Landmarks Detected',
          toneClass: 'text-amber-200 border-amber-400/30 bg-amber-400/10',
        };
      case 'recognized':
        return {
          icon: <CheckCircle2 className="w-4 h-4 text-emerald-300 shrink-0" />,
          label: 'Recognized',
          toneClass: 'text-emerald-200 border-emerald-400/30 bg-emerald-400/10',
        };
      case 'no_hand':
        return {
          icon: <Hand className="w-4 h-4 text-slate-300 shrink-0" />,
          label: 'No Hand Detected',
          toneClass: 'text-slate-200 border-slate-600/50 bg-slate-800/60',
        };
      case 'error':
        return {
          icon: <AlertTriangle className="w-4 h-4 text-rose-300 shrink-0" />,
          label: 'Camera Error',
          toneClass: 'text-rose-200 border-rose-400/30 bg-rose-500/10',
        };
      default:
        return {
          icon: <CameraOff className="w-4 h-4 text-slate-400 shrink-0" />,
          label: 'Camera Off',
          toneClass: 'text-slate-300 border-slate-700/60 bg-slate-900/70',
        };
    }
  };

  const statusVisual = renderStatusIndicator();

  return (
    <section className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8 lg:py-10 space-y-6">
      {/* Page Header */}
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4">
        <div className="space-y-1.5">
          <p className="text-xs font-medium text-cyan-300 tracking-wide">
            Real-Time Browser Hand Tracking
          </p>
          <h1 className="font-display text-2xl sm:text-3xl font-semibold text-slate-50 tracking-tight">
            Live ISL Translator Workspace
          </h1>
          <p className="text-sm text-slate-300 max-w-2xl">
            Captures up to two hands locally in your browser using MediaPipe Hand Landmarker and
            routes landmark coordinates to a modular recognition interface.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3 shrink-0">
          <div className="text-xs text-slate-300 px-3 py-2 rounded-lg glass-panel-subtle flex items-center gap-2">
            <span className="text-slate-400">Model Slot:</span>
            <span className={hasConnectedModel ? 'text-emerald-300 font-medium' : 'text-amber-300 font-medium'}>
              {hasConnectedModel ? modelMeta.name : 'Not Connected'}
            </span>
          </div>
          <button
            type="button"
            onClick={() => setShowModelContract((prev) => !prev)}
            className="inline-flex items-center gap-2 px-3.5 py-2 rounded-lg text-xs font-medium border border-cyan-400/25 bg-cyan-400/10 text-cyan-200 hover:bg-cyan-400/20 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Code2 className="w-4 h-4" />
            <span>{showModelContract ? 'Hide Model Contract' : 'Model Interface'}</span>
          </button>
        </div>
      </div>

      {/* Optional Collapsible Model Contract Spec */}
      {showModelContract && (
        <div className="glass-panel rounded-xl p-5 space-y-3">
          <div className="flex items-start justify-between gap-4">
            <div>
              <h2 className="font-display text-base font-semibold text-slate-100">
                Modular Custom ISL Recognition Contract
              </h2>
              <p className="text-sm text-slate-300 mt-1">
                SignSpeak India separates hand landmark extraction from classification. Implement{' '}
                <code className="font-mono text-cyan-300 text-xs">ISLRecognitionModel</code> in{' '}
                <code className="font-mono text-cyan-300 text-xs">
                  src/services/recognition/ISLGestureRecognizer.ts
                </code>{' '}
                and call <code className="font-mono text-cyan-300 text-xs">islRecognitionEngine.registerModel(yourModel)</code>.
              </p>
            </div>
            <button
              type="button"
              onClick={() => setShowModelContract(false)}
              className="text-xs text-slate-400 hover:text-slate-100 px-2 py-1 cursor-pointer"
            >
              Close
            </button>
          </div>
          <pre className="p-4 rounded-lg bg-[#050B16] border border-slate-800 text-xs font-mono text-slate-200 overflow-x-auto leading-relaxed">
{`export interface ISLRecognitionModel {
  readonly metadata: ISLModelMetadata;
  isReady(): boolean;
  load?(): Promise<void>;
  predict(
    hands: DetectedHand[],              // Up to 2 hands x 21 (x,y,z) landmarks
    sequenceWindow?: DetectedHand[][]   // Temporal frame buffer for dynamic signs
  ): Promise<ISLModelPrediction | null> | ISLModelPrediction | null;
  dispose?(): void;
}`}
          </pre>
        </div>
      )}

      {/* Main 2-Column Workspace */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left Column: Webcam Preview & Hand Landmark Canvas (7 cols) */}
        <div className="lg:col-span-7 glass-panel rounded-2xl p-4 sm:p-5 space-y-4">
          {/* Camera Controls Bar */}
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2.5">
              {cameraState === 'active' ||
              cameraState === 'requesting_permission' ||
              cameraState === 'loading_tracker' ? (
                <button
                  type="button"
                  onClick={stopCamera}
                  className="inline-flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-semibold bg-rose-500/20 text-rose-200 border border-rose-400/30 hover:bg-rose-500/30 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <CameraOff className="w-4 h-4" />
                  <span>Stop Camera</span>
                </button>
              ) : (
                <button
                  type="button"
                  onClick={startCamera}
                  className="inline-flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-semibold bg-cyan-400 text-slate-950 hover:bg-cyan-300 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <Camera className="w-4 h-4" />
                  <span>{cameraState === 'error' ? 'Retry Camera' : 'Start Camera'}</span>
                </button>
              )}

              <button
                type="button"
                onClick={() => setMirrored((prev) => !prev)}
                aria-pressed={mirrored}
                className={`inline-flex items-center gap-1.5 px-3 py-2 rounded-lg text-xs font-medium border transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  mirrored
                    ? 'border-cyan-400/30 bg-cyan-400/10 text-cyan-200'
                    : 'border-slate-700 bg-slate-900/60 text-slate-300 hover:text-slate-100'
                }`}
              >
                <FlipHorizontal2 className="w-3.5 h-3.5" />
                <span>Mirror</span>
              </button>

              <button
                type="button"
                onClick={() => setShowLandmarks((prev) => !prev)}
                aria-pressed={showLandmarks}
                className={`inline-flex items-center gap-1.5 px-3 py-2 rounded-lg text-xs font-medium border transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  showLandmarks
                    ? 'border-cyan-400/30 bg-cyan-400/10 text-cyan-200'
                    : 'border-slate-700 bg-slate-900/60 text-slate-300 hover:text-slate-100'
                }`}
              >
                {showLandmarks ? (
                  <Eye className="w-3.5 h-3.5" />
                ) : (
                  <EyeOff className="w-3.5 h-3.5" />
                )}
                <span>Landmarks</span>
              </button>
            </div>

            {/* Live Landmark & Hand Count Readout (unboxed tabular metadata) */}
            <div className="flex items-center gap-2 text-xs text-slate-300 font-mono tabular-nums">
              <span>Hands: {detectedHands.length}/2</span>
              <span aria-hidden="true" className="text-slate-600">·</span>
              <span>Points: {landmarkCount}</span>
            </div>
          </div>

          {/* Webcam Viewport + Canvas Overlay */}
          <div className="relative w-full aspect-video rounded-xl overflow-hidden bg-[#040914] border border-cyan-400/20">
            <video
              ref={videoRef}
              playsInline
              muted
              className={`w-full h-full object-cover ${mirrored ? '-scale-x-100' : ''} ${
                cameraState === 'active' ? 'opacity-100' : 'opacity-0'
              } transition-opacity duration-200`}
            />

            <canvas
              ref={canvasRef}
              aria-label="Hand landmark overlay visualization"
              className="absolute inset-0 w-full h-full object-cover pointer-events-none"
            />

            {/* Idle / Loading / Error Overlay States */}
            {cameraState !== 'active' && (
              <div className="absolute inset-0 flex flex-col items-center justify-center p-6 text-center bg-[#060E1F]/90">
                {cameraState === 'requesting_permission' || cameraState === 'loading_tracker' ? (
                  <div className="space-y-3 max-w-sm">
                    <Loader2 className="w-10 h-10 text-cyan-300 animate-spin mx-auto" />
                    <p className="font-display text-base font-semibold text-slate-100">
                      {cameraState === 'requesting_permission'
                        ? 'Waiting for Camera Permission'
                        : 'Preparing Hand Landmark Tracker'}
                    </p>
                    <p className="text-sm text-slate-300">{statusDetail}</p>
                  </div>
                ) : cameraState === 'error' ? (
                  <div className="space-y-3 max-w-md">
                    <div className="w-12 h-12 rounded-xl bg-rose-500/15 border border-rose-400/30 flex items-center justify-center mx-auto">
                      <AlertTriangle className="w-6 h-6 text-rose-300" />
                    </div>
                    <p className="font-display text-base font-semibold text-rose-200">
                      Camera Access Issue
                    </p>
                    <p className="text-sm text-slate-300 leading-relaxed">{cameraError}</p>
                    <button
                      type="button"
                      onClick={startCamera}
                      className="inline-flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-semibold bg-cyan-400 text-slate-950 hover:bg-cyan-300 transition-colors cursor-pointer"
                    >
                      <RotateCcw className="w-4 h-4" />
                      <span>Retry Camera</span>
                    </button>
                  </div>
                ) : (
                  <div className="space-y-3 max-w-md">
                    <div className="w-12 h-12 rounded-xl bg-cyan-400/10 border border-cyan-400/25 flex items-center justify-center mx-auto">
                      <Camera className="w-6 h-6 text-cyan-300" />
                    </div>
                    <p className="font-display text-lg font-semibold text-slate-100">
                      Ready to Track Hand Landmarks
                    </p>
                    <p className="text-sm text-slate-300 leading-relaxed">
                      Click <strong className="text-cyan-300 font-medium">Start Camera</strong> to
                      activate local MediaPipe tracking for up to two hands. No video leaves your
                      device.
                    </p>
                  </div>
                )}
              </div>
            )}

            {/* Clear "No Hand Detected" Overlay Banner when Camera is Active */}
            {cameraState === 'active' && detectedHands.length === 0 && (
              <div className="absolute bottom-4 left-4 right-4 flex justify-center pointer-events-none">
                <div className="px-4 py-2 rounded-lg bg-[#050B18]/85 backdrop-blur-md border border-slate-600/50 text-sm text-slate-100 flex items-center gap-2">
                  <Hand className="w-4 h-4 text-cyan-300 shrink-0" />
                  <span>No hand detected — hold one or both hands within the camera frame</span>
                </div>
              </div>
            )}
          </div>

          {/* Recognition Status Indicator & Handedness Readout */}
          <div className="rounded-xl bg-[#071022]/85 border border-slate-800 p-4 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
            <div className="flex items-start sm:items-center gap-3">
              <span
                className={`inline-flex items-center gap-2 px-2.5 py-1 rounded-md border text-xs font-semibold shrink-0 ${statusVisual.toneClass}`}
              >
                {statusVisual.icon}
                <span>{statusVisual.label}</span>
              </span>
              <p className="text-sm text-slate-200">{statusDetail}</p>
            </div>

            {detectedHands.length > 0 && (
              <div className="flex items-center gap-2 text-xs text-cyan-200 font-mono tabular-nums shrink-0">
                {detectedHands.map((hand, idx) => (
                  <span key={`${hand.handedness}-${idx}`}>
                    {idx > 0 ? ' · ' : ''}
                    H{idx + 1}: {hand.handedness}
                  </span>
                ))}
              </div>
            )}
          </div>
        </div>

        {/* Right Column: Recognized Text, Confidence, Speech & History (5 cols) */}
        <div className="lg:col-span-5 space-y-6">
          {/* Recognized Text & Confidence Card */}
          <div className="glass-panel rounded-2xl p-5 space-y-4">
            <div className="flex items-center justify-between gap-3">
              <h2 className="font-display text-lg font-semibold text-slate-100">
                Recognized Output
              </h2>
              <button
                type="button"
                onClick={handleClearText}
                disabled={!recognizedText && !manualSpeechText}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium border border-slate-700 text-slate-200 hover:bg-slate-800/80 disabled:opacity-40 disabled:cursor-not-allowed transition-colors cursor-pointer"
              >
                <Trash2 className="w-3.5 h-3.5" />
                <span>Clear Text</span>
              </button>
            </div>

            {/* Recognized Sign Display Area */}
            <div
              aria-live="polite"
              className="min-h-28 rounded-xl bg-[#050C1B] border border-cyan-400/15 p-4 flex flex-col justify-between gap-3"
            >
              {recognizedText ? (
                <p className="font-display text-2xl font-semibold text-cyan-200 leading-snug">
                  {recognizedText}
                </p>
              ) : (
                <div className="space-y-1.5">
                  <p className="text-sm font-medium text-slate-200">
                    {detectedHands.length > 0 && !hasConnectedModel
                      ? 'Landmarks detected – recognition model not connected'
                      : 'No recognized ISL text yet'}
                  </p>
                  <p className="text-xs text-slate-400 leading-relaxed">
                    SignSpeak India does not guess gesture meanings without a trained ISL model.
                    Connect a custom classifier in{' '}
                    <code className="font-mono text-cyan-300">ISLGestureRecognizer.ts</code> to
                    populate live predictions here.
                  </p>
                </div>
              )}
            </div>

            {/* Confidence Indicator */}
            <div className="space-y-2">
              <div className="flex items-center justify-between text-xs">
                <span className="text-slate-300 font-medium">Model Confidence</span>
                <span className="font-mono tabular-nums text-slate-200">
                  {confidence !== null
                    ? `${(confidence * 100).toFixed(1)}%`
                    : 'N/A (No model connected)'}
                </span>
              </div>
              <div
                role="progressbar"
                aria-valuenow={confidence !== null ? Math.round(confidence * 100) : 0}
                aria-valuemin={0}
                aria-valuemax={100}
                aria-label="Recognition confidence"
                className="h-2 rounded-full bg-slate-800 overflow-hidden"
              >
                <div
                  className="h-full bg-cyan-400 transition-all duration-200"
                  style={{
                    width: `${confidence !== null ? Math.round(confidence * 100) : 0}%`,
                  }}
                />
              </div>
            </div>

            {/* Decoupled Text-to-Speech Section */}
            <div className="pt-4 border-t border-slate-800/90 space-y-3">
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-medium text-cyan-300">
                  English Text-to-Speech Output
                </span>
                <span className="text-xs text-slate-400">Browser SpeechSynthesis</span>
              </div>

              {/* Manual Speech Test Input (explicitly separate from ML recognition) */}
              <div className="space-y-2">
                <label htmlFor="manual-tts-input" className="sr-only">
                  Enter English phrase to test speech output
                </label>
                <input
                  id="manual-tts-input"
                  type="text"
                  value={manualSpeechText}
                  onChange={(e) => setManualSpeechText(e.target.value)}
                  placeholder="Optional: type English phrase to test Text-to-Speech..."
                  className="w-full px-3 py-2 rounded-lg bg-[#050C1B] border border-slate-700/80 text-sm text-slate-100 placeholder:text-slate-500 focus:border-cyan-400 focus:outline-none"
                />
                <div className="flex flex-wrap gap-1.5">
                  {SPEECH_TEST_PHRASES.map((phrase) => (
                    <button
                      key={phrase}
                      type="button"
                      onClick={() => setManualSpeechText(phrase)}
                      className="text-xs px-2.5 py-1 rounded-md bg-slate-800/70 hover:bg-slate-700/80 text-slate-300 hover:text-cyan-200 transition-colors cursor-pointer"
                    >
                      {phrase}
                    </button>
                  ))}
                </div>
              </div>

              {/* Voice & Speed Controls + Speak Button */}
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                <div>
                  <label htmlFor="tts-voice" className="block text-xs text-slate-400 mb-1">
                    English Voice
                  </label>
                  <select
                    id="tts-voice"
                    value={selectedVoiceURI}
                    onChange={(e) => setSelectedVoiceURI(e.target.value)}
                    className="w-full px-2.5 py-2 rounded-lg bg-[#050C1B] border border-slate-700/80 text-xs text-slate-100 focus:border-cyan-400 focus:outline-none"
                  >
                    {voices.length === 0 ? (
                      <option value="">Default Browser English</option>
                    ) : (
                      voices.map((voice) => (
                        <option key={voice.voiceURI} value={voice.voiceURI}>
                          {voice.name} ({voice.lang})
                        </option>
                      ))
                    )}
                  </select>
                </div>

                <div>
                  <label htmlFor="tts-rate" className="block text-xs text-slate-400 mb-1">
                    Speech Rate
                  </label>
                  <select
                    id="tts-rate"
                    value={speechRate}
                    onChange={(e) => setSpeechRate(Number(e.target.value))}
                    className="w-full px-2.5 py-2 rounded-lg bg-[#050C1B] border border-slate-700/80 text-xs text-slate-100 font-mono tabular-nums focus:border-cyan-400 focus:outline-none"
                  >
                    <option value={0.85}>0.85x (Slower)</option>
                    <option value={1}>1.00x (Normal)</option>
                    <option value={1.15}>1.15x (Faster)</option>
                  </select>
                </div>
              </div>

              <div className="flex items-center gap-2.5">
                {isSpeaking ? (
                  <button
                    type="button"
                    onClick={handleStopSpeech}
                    className="flex-1 inline-flex items-center justify-center gap-2 px-4 py-2.5 rounded-lg text-sm font-semibold bg-amber-400 text-slate-950 hover:bg-amber-300 transition-colors cursor-pointer"
                  >
                    <VolumeX className="w-4 h-4" />
                    <span>Stop Speech</span>
                  </button>
                ) : (
                  <button
                    type="button"
                    onClick={() => handleSpeak()}
                    disabled={!activeOutputText}
                    className="flex-1 inline-flex items-center justify-center gap-2 px-4 py-2.5 rounded-lg text-sm font-semibold bg-cyan-400 text-slate-950 hover:bg-cyan-300 disabled:opacity-40 disabled:cursor-not-allowed transition-colors cursor-pointer"
                  >
                    <Volume2 className="w-4 h-4" />
                    <span>Text-to-Speech</span>
                  </button>
                )}
              </div>

              {speechError && (
                <p className="text-xs text-rose-300 flex items-center gap-1.5">
                  <Info className="w-3.5 h-3.5 shrink-0" />
                  <span>{speechError}</span>
                </p>
              )}
            </div>
          </div>

          {/* Translation History Card */}
          <div className="glass-panel rounded-2xl p-5 space-y-4">
            <div className="flex items-center justify-between gap-3">
              <div className="flex items-center gap-2">
                <History className="w-4 h-4 text-cyan-300" />
                <h2 className="font-display text-lg font-semibold text-slate-100">
                  Translation History
                </h2>
              </div>
              <button
                type="button"
                onClick={() => setHistory([])}
                disabled={history.length === 0}
                className="text-xs text-slate-300 hover:text-rose-300 disabled:opacity-40 disabled:cursor-not-allowed transition-colors cursor-pointer"
              >
                Clear History
              </button>
            </div>

            {history.length === 0 ? (
              <div className="rounded-xl bg-[#050C1B]/80 border border-slate-800 p-5 text-center space-y-1.5">
                <p className="text-sm font-medium text-slate-300">No entries recorded yet</p>
                <p className="text-xs text-slate-400">
                  Recognized signs from a connected ISL model or phrases played via Text-to-Speech
                  will appear here with timestamps.
                </p>
              </div>
            ) : (
              <ul className="space-y-2.5 max-h-72 overflow-y-auto pr-1">
                {history.map((item) => (
                  <li
                    key={item.id}
                    className="rounded-xl bg-[#050C1B] border border-slate-800/90 px-3.5 py-3 flex items-start justify-between gap-3"
                  >
                    <div className="space-y-1 min-w-0">
                      <p className="text-sm font-medium text-slate-100 break-words">{item.text}</p>
                      <div className="flex flex-wrap items-center gap-2 text-xs text-slate-400 font-mono tabular-nums">
                        <span>
                          {new Date(item.timestamp).toLocaleTimeString([], {
                            hour: '2-digit',
                            minute: '2-digit',
                            second: '2-digit',
                          })}
                        </span>
                        <span aria-hidden="true">·</span>
                        <span>
                          {item.source === 'isl-model' ? 'ISL Model' : 'Speech Output'}
                        </span>
                        {item.confidence !== null && (
                          <>
                            <span aria-hidden="true">·</span>
                            <span>{(item.confidence * 100).toFixed(0)}%</span>
                          </>
                        )}
                      </div>
                    </div>

                    <button
                      type="button"
                      onClick={() => handleSpeak(item.text, false)}
                      aria-label={`Speak "${item.text}" again`}
                      className="p-2 rounded-lg border border-slate-700/80 text-cyan-300 hover:bg-cyan-400/15 transition-colors shrink-0 cursor-pointer"
                    >
                      <Volume2 className="w-3.5 h-3.5" />
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </div>
        </div>
      </div>
    </section>
  );
};
