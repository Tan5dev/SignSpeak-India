import React, { useState } from 'react';
import { ArrowRight, Cpu, Layers, Lock, Volume2 } from 'lucide-react';
import type { PageId } from '../types/isl';

interface AboutPageProps {
  onNavigate: (page: PageId) => void;
}

export const AboutPage: React.FC<AboutPageProps> = ({ onNavigate }) => {
  const [imgFailed, setImgFailed] = useState(false);

  return (
    <section className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-10 space-y-12">
      {/* Intro Split */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-stretch">
        <div className="lg:col-span-6 flex flex-col justify-center space-y-5">
          <p className="text-xs font-medium text-cyan-300 tracking-wide">
            Project Architecture & Accessibility Mission
          </p>
          <h1 className="font-display text-3xl sm:text-4xl font-semibold text-slate-50 tracking-tight [text-wrap:balance]">
            Built for Indian Sign Language Integrity
          </h1>
          <p className="text-sm sm:text-base text-slate-300 leading-relaxed">
            Indian Sign Language (ISL) relies heavily on two-handed articulation, spatial grammar,
            and distinct regional finger-spelling conventions that differ significantly from ASL.
            SignSpeak India is engineered from the ground up to track both hands accurately at 21
            3D landmarks per hand directly inside a standard web browser.
          </p>
          <p className="text-sm sm:text-base text-slate-300 leading-relaxed">
            Rather than guessing or hallucinating sign meanings using general-purpose language
            models, SignSpeak India preserves strict scientific honesty: hand landmarks are streamed
            into a dedicated, typed ML interface awaiting a purpose-trained ISL classifier.
          </p>
        </div>

        <div className="lg:col-span-6">
          <div className="relative h-full min-h-72 rounded-2xl overflow-hidden glass-panel">
            {!imgFailed ? (
              <img
                src="/src/assets/images/about_landmark_system_1796043896371.jpg"
                alt="Technical anatomical geometry diagram showing 21 hand landmark coordinates"
                referrerPolicy="no-referrer"
                onError={() => setImgFailed(true)}
                className="w-full h-full object-cover"
              />
            ) : (
              <div className="w-full h-full flex flex-col items-center justify-center p-8 bg-[#071124]">
                <Layers className="w-12 h-12 text-cyan-300 mb-3" />
                <p className="text-sm text-slate-300">21-Point Hand Landmark Geometry</p>
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Core Architectural Pillars */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
        <div className="glass-panel rounded-2xl p-6 space-y-3">
          <Lock className="w-5 h-5 text-cyan-300" />
          <h2 className="font-display text-lg font-semibold text-slate-100">
            Local Browser Processing
          </h2>
          <p className="text-sm text-slate-300 leading-relaxed">
            Webcam frames are processed locally via WebAssembly and WebGL using{' '}
            <code className="font-mono text-xs text-cyan-300">@mediapipe/tasks-vision</code>. No
            camera video or biometric hand landmarks leave the user&apos;s browser.
          </p>
        </div>

        <div className="glass-panel rounded-2xl p-6 space-y-3">
          <Cpu className="w-5 h-5 text-cyan-300" />
          <h2 className="font-display text-lg font-semibold text-slate-100">
            Pluggable ML Recognition
          </h2>
          <p className="text-sm text-slate-300 leading-relaxed">
            <code className="font-mono text-xs text-cyan-300">ISLRecognitionEngine</code> buffers
            up to 30 temporal frames of dual-hand landmarks, ready for TensorFlow.js, ONNX Runtime
            Web, or a custom trained MediaPipe GestureRecognizer bundle.
          </p>
        </div>

        <div className="glass-panel rounded-2xl p-6 space-y-3">
          <Volume2 className="w-5 h-5 text-cyan-300" />
          <h2 className="font-display text-lg font-semibold text-slate-100">
            Decoupled Speech Output
          </h2>
          <p className="text-sm text-slate-300 leading-relaxed">
            <code className="font-mono text-xs text-cyan-300">BrowserSpeechService</code> operates
            independently from computer vision, converting English text output into clear audio
            with voice and rate customization.
          </p>
        </div>
      </div>

      {/* Developer Integration Guide */}
      <div className="glass-panel rounded-2xl p-6 sm:p-8 space-y-5">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div>
            <h2 className="font-display text-xl sm:text-2xl font-semibold text-slate-50">
              Integrating Your Custom ISL Machine Learning Model
            </h2>
            <p className="text-sm text-slate-300 mt-1">
              Connect a trained classifier in three steps without altering the webcam or speech UI.
            </p>
          </div>
          <button
            type="button"
            onClick={() => {
              onNavigate('translator');
              window.scrollTo({ top: 0, behavior: 'smooth' });
            }}
            className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl text-sm font-semibold bg-cyan-400 text-slate-950 hover:bg-cyan-300 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <span>Test Live Tracking</span>
            <ArrowRight className="w-4 h-4" />
          </button>
        </div>

        <ol className="space-y-3 text-sm text-slate-300 list-decimal list-inside">
          <li>
            Create a model class implementing{' '}
            <code className="font-mono text-xs text-cyan-300">ISLRecognitionModel</code> from{' '}
            <code className="font-mono text-xs text-cyan-300">
              src/services/recognition/ISLGestureRecognizer.ts
            </code>
            .
          </li>
          <li>
            Normalize the incoming 21-point (or 42-point two-hand) landmarks relative to the wrist
            coordinate inside <code className="font-mono text-xs text-cyan-300">predict()</code>{' '}
            and return <code className="font-mono text-xs text-cyan-300">{`{ label, confidence }`}</code>.
          </li>
          <li>
            Register your model on startup via{' '}
            <code className="font-mono text-xs text-cyan-300">
              await islRecognitionEngine.registerModel(myCustomModel)
            </code>
            . The Live Translator automatically updates status, recognized text, confidence meter,
            and history.
          </li>
        </ol>
      </div>
    </section>
  );
};
