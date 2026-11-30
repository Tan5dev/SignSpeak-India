import React, { useState } from 'react';
import { ArrowRight, BookOpen, Camera, Hand, ShieldCheck, Volume2 } from 'lucide-react';
import type { PageId } from '../types/isl';

interface HomePageProps {
  onNavigate: (page: PageId) => void;
}

export const HomePage: React.FC<HomePageProps> = ({ onNavigate }) => {
  const [heroImgFailed, setHeroImgFailed] = useState(false);

  const navigateTo = (page: PageId) => {
    onNavigate(page);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  return (
    <div className="space-y-20 pb-8">
      {/* Hero Split Section */}
      <section className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 pt-10 lg:pt-14">
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 lg:gap-10 items-stretch">
          {/* Left Content Column */}
          <div className="lg:col-span-6 flex flex-col justify-center space-y-6">
            <div className="space-y-4">
              <p className="text-sm font-medium text-cyan-300 tracking-wide">
                Indian Sign Language Accessibility Assistant
              </p>
              <h1 className="font-display text-4xl sm:text-5xl font-semibold text-slate-50 leading-[1.1] tracking-tight [text-wrap:balance]">
                Bridging Sign and Speech in Real Time
              </h1>
              <p className="text-base sm:text-lg text-slate-300 leading-relaxed max-w-xl">
                SignSpeak India tracks up to two hands directly in your browser using MediaPipe
                landmarks, routes coordinates to a modular ISL model interface, and speaks English
                output clearly via browser speech synthesis.
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-4 pt-1">
              <button
                type="button"
                onClick={() => navigateTo('translator')}
                className="inline-flex items-center gap-2.5 px-6 py-3 rounded-xl text-sm font-semibold bg-cyan-400 text-slate-950 hover:bg-cyan-300 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                <Camera className="w-4 h-4" />
                <span>Open Live Translator</span>
                <ArrowRight className="w-4 h-4" />
              </button>

              <button
                type="button"
                onClick={() => navigateTo('library')}
                className="inline-flex items-center gap-2 px-5 py-3 rounded-xl text-sm font-medium border border-cyan-400/25 bg-slate-900/60 text-slate-100 hover:bg-slate-800/80 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                <BookOpen className="w-4 h-4 text-cyan-300" />
                <span>Explore ISL Library</span>
              </button>
            </div>

            <div className="pt-2 flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-slate-400">
              <span>Browser-local webcam processing</span>
              <span aria-hidden="true">·</span>
              <span>Dual-hand 42-point tracking</span>
              <span aria-hidden="true">·</span>
              <span>Custom ML model ready</span>
            </div>
          </div>

          {/* Right Media Column */}
          <div className="lg:col-span-6">
            <div className="relative h-full min-h-72 lg:min-h-[420px] rounded-2xl overflow-hidden glass-panel">
              {!heroImgFailed ? (
                <img
                  src="/src/assets/images/hero_isl_studio_1796043896072.jpg"
                  alt="Expressive hands demonstrating an Indian Sign Language greeting against a dark navy backdrop"
                  referrerPolicy="no-referrer"
                  onError={() => setHeroImgFailed(true)}
                  className="w-full h-full object-cover"
                />
              ) : (
                <div className="w-full h-full flex flex-col items-center justify-center p-8 bg-gradient-to-br from-[#0A162C] to-[#050B16] text-center space-y-3">
                  <Hand className="w-12 h-12 text-cyan-300" />
                  <p className="font-display text-lg font-medium text-slate-200">
                    SignSpeak India Live Landmark Tracking
                  </p>
                </div>
              )}
              <div
                aria-hidden="true"
                className="absolute inset-0 bg-gradient-to-t from-[#060D1A]/90 via-[#060D1A]/20 to-transparent"
              />
              <div className="absolute bottom-0 left-0 right-0 p-6 flex items-end justify-between gap-4">
                <div className="space-y-1">
                  <p className="text-xs font-medium text-cyan-300">Privacy-First Computer Vision</p>
                  <p className="text-sm text-slate-100 max-w-md">
                    Every webcam frame stays on your device. No video is uploaded to external servers.
                  </p>
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Three-Stage Pipeline Architecture Strip */}
      <section className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="space-y-2 mb-8">
          <h2 className="font-display text-2xl sm:text-3xl font-semibold text-slate-50">
            How SignSpeak India Works
          </h2>
          <p className="text-sm text-slate-300 max-w-2xl">
            Each stage of the communication pipeline is cleanly decoupled so vision tracking,
            custom machine learning models, and speech output evolve independently.
          </p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
          <article className="glass-panel rounded-2xl p-6 space-y-3">
            <div className="flex items-center justify-between">
              <span className="font-mono text-xs text-cyan-300">01. Browser Vision</span>
              <Camera className="w-5 h-5 text-cyan-300" />
            </div>
            <h3 className="font-display text-lg font-semibold text-slate-100">
              Dual-Hand Landmark Detection
            </h3>
            <p className="text-sm text-slate-300 leading-relaxed">
              Uses MediaPipe Tasks Vision in the browser to extract 21 3D landmarks per hand across
              up to two hands simultaneously—essential for two-handed ISL signs and alphabets.
            </p>
          </article>

          <article className="glass-panel rounded-2xl p-6 space-y-3">
            <div className="flex items-center justify-between">
              <span className="font-mono text-xs text-cyan-300">02. Modular ML Contract</span>
              <ShieldCheck className="w-5 h-5 text-cyan-300" />
            </div>
            <h3 className="font-display text-lg font-semibold text-slate-100">
              Honest Model Integration
            </h3>
            <p className="text-sm text-slate-300 leading-relaxed">
              Exposes a typed recognition interface with temporal sequence buffering for custom
              ISL models. When no trained model is attached, it never fabricates gesture labels.
            </p>
          </article>

          <article className="glass-panel rounded-2xl p-6 space-y-3">
            <div className="flex items-center justify-between">
              <span className="font-mono text-xs text-cyan-300">03. Speech Output</span>
              <Volume2 className="w-5 h-5 text-cyan-300" />
            </div>
            <h3 className="font-display text-lg font-semibold text-slate-100">
              Decoupled English Voice
            </h3>
            <p className="text-sm text-slate-300 leading-relaxed">
              Translates text output into spoken English using the native browser SpeechSynthesis
              API, prioritizing Indian English voices with adjustable playback speed.
            </p>
          </article>
        </div>
      </section>

      {/* Secondary Action Callout */}
      <section className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="glass-panel rounded-2xl p-6 sm:p-8 flex flex-col md:flex-row md:items-center justify-between gap-6">
          <div className="space-y-2 max-w-2xl">
            <h2 className="font-display text-xl sm:text-2xl font-semibold text-slate-50">
              Learn Foundational Indian Sign Language Signs
            </h2>
            <p className="text-sm text-slate-300 leading-relaxed">
              Explore everyday greetings, emergency phrases, and two-handed ISL alphabet shapes in
              the interactive learning library with spoken English audio previews.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-3 shrink-0">
            <button
              type="button"
              onClick={() => navigateTo('library')}
              className="px-5 py-2.5 rounded-xl text-sm font-semibold bg-cyan-400/15 border border-cyan-400/30 text-cyan-200 hover:bg-cyan-400/25 transition-colors whitespace-nowrap cursor-pointer"
            >
              Open Learning Library
            </button>
            <button
              type="button"
              onClick={() => navigateTo('about')}
              className="px-5 py-2.5 rounded-xl text-sm font-medium text-slate-200 hover:text-cyan-300 transition-colors whitespace-nowrap cursor-pointer"
            >
              Architecture Guide
            </button>
          </div>
        </div>
      </section>
    </div>
  );
};
