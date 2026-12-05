import React from 'react';
import type { PageId } from '../types/isl';
import { BrandMark } from './BrandMark';

interface FooterProps {
  onNavigate: (page: PageId) => void;
}

export const Footer: React.FC<FooterProps> = ({ onNavigate }) => {
  const handleLink = (page: PageId) => {
    onNavigate(page);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  return (
    <footer className="border-t border-cyan-400/15 bg-[#050A14]/90 mt-20">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-10">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-8">
          <div className="space-y-2 max-w-md">
            <div className="flex items-center gap-2.5">
              <BrandMark className="w-7 h-7" />
              <span className="font-display text-base font-semibold text-slate-100">
                SignSpeak India
              </span>
            </div>
            <p className="text-sm text-slate-400 leading-relaxed">
              Accessible Indian Sign Language communication interface powered by local browser
              webcam processing, MediaPipe hand landmarks, and English speech output.
            </p>
          </div>

          <nav aria-label="Footer navigation" className="flex flex-wrap gap-x-6 gap-y-2 text-sm">
            <button
              type="button"
              onClick={() => handleLink('home')}
              className="text-slate-300 hover:text-cyan-300 transition-colors cursor-pointer"
            >
              Home
            </button>
            <button
              type="button"
              onClick={() => handleLink('translator')}
              className="text-slate-300 hover:text-cyan-300 transition-colors cursor-pointer"
            >
              Live Translator
            </button>
            <button
              type="button"
              onClick={() => handleLink('dataset')}
              className="text-slate-300 hover:text-cyan-300 transition-colors cursor-pointer"
            >
              Dataset Collection
            </button>
            <button
              type="button"
              onClick={() => handleLink('research')}
              className="text-slate-300 hover:text-cyan-300 transition-colors cursor-pointer"
            >
              Research Dashboard
            </button>
            <button
              type="button"
              onClick={() => handleLink('library')}
              className="text-slate-300 hover:text-cyan-300 transition-colors cursor-pointer"
            >
              ISL Learning Library
            </button>
            <button
              type="button"
              onClick={() => handleLink('about')}
              className="text-slate-300 hover:text-cyan-300 transition-colors cursor-pointer"
            >
              About the Project
            </button>
            <button
              type="button"
              onClick={() => handleLink('team')}
              className="text-slate-300 hover:text-cyan-300 transition-colors cursor-pointer"
            >
              Team
            </button>
          </nav>
        </div>

        <div className="mt-8 pt-6 border-t border-slate-800/80 flex flex-col sm:flex-row sm:items-center justify-between gap-3 text-xs text-slate-400">
          <p>© {new Date().getFullYear()} SignSpeak India. Built for inclusive accessibility.</p>
          <p>Camera video and hand landmarks remain strictly inside your browser.</p>
        </div>
      </div>
    </footer>
  );
};
