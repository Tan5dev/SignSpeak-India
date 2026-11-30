import React, { useMemo, useState } from 'react';
import { Search, Volume2, VolumeX } from 'lucide-react';
import { SignPostureGraphic } from '../components/SignPostureGraphic';
import { ISL_LIBRARY_ENTRIES } from '../data/islLibraryData';
import { speechService } from '../services/speech/SpeechService';
import type { HandUsageType, ISLCategory } from '../types/isl';

const CATEGORIES: Array<'All' | ISLCategory> = [
  'All',
  'Greetings',
  'Essential',
  'Alphabet & Numbers',
];

const HAND_FILTERS: Array<'All' | HandUsageType> = ['All', 'One-Handed', 'Two-Handed'];

export const LearningLibraryPage: React.FC = () => {
  const [searchQuery, setSearchQuery] = useState('');
  const [selectedCategory, setSelectedCategory] = useState<'All' | ISLCategory>('All');
  const [handFilter, setHandFilter] = useState<'All' | HandUsageType>('All');
  const [speakingId, setSpeakingId] = useState<string | null>(null);

  const filteredEntries = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return ISL_LIBRARY_ENTRIES.filter((entry) => {
      const matchesCategory =
        selectedCategory === 'All' || entry.category === selectedCategory;
      const matchesHand = handFilter === 'All' || entry.handUsage === handFilter;
      const matchesQuery =
        !q ||
        entry.term.toLowerCase().includes(q) ||
        entry.summary.toLowerCase().includes(q) ||
        entry.examplePhrase.toLowerCase().includes(q);
      return matchesCategory && matchesHand && matchesQuery;
    });
  }, [searchQuery, selectedCategory, handFilter]);

  const handleToggleSpeech = (id: string, textToSpeak: string) => {
    if (speakingId === id) {
      speechService.stop();
      setSpeakingId(null);
      return;
    }

    speechService.speak(textToSpeak, {
      onStart: () => setSpeakingId(id),
      onEnd: () => setSpeakingId(null),
      onError: () => setSpeakingId(null),
    });
  };

  return (
    <section className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-10 space-y-8">
      <div className="space-y-2 max-w-3xl">
        <p className="text-xs font-medium text-cyan-300 tracking-wide">
          Educational Reference Guide
        </p>
        <h1 className="font-display text-3xl sm:text-4xl font-semibold text-slate-50 tracking-tight">
          ISL Learning Library
        </h1>
        <p className="text-sm sm:text-base text-slate-300 leading-relaxed">
          Browse foundational Indian Sign Language vocabulary, two-handed alphabet configurations,
          and everyday phrases. Use the audio preview to hear clear English pronunciation.
        </p>
      </div>

      {/* Filter & Search Bar */}
      <div className="glass-panel rounded-2xl p-4 sm:p-5 space-y-4">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
          {/* Search Input */}
          <div className="relative flex-1 max-w-md">
            <Search className="w-4 h-4 text-slate-400 absolute left-3.5 top-1/2 -translate-y-1/2 pointer-events-none" />
            <label htmlFor="isl-search" className="sr-only">
              Search ISL signs
            </label>
            <input
              id="isl-search"
              type="text"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Search signs, letters, or phrases..."
              className="w-full pl-10 pr-4 py-2.5 rounded-xl bg-[#050C1B] border border-slate-700/80 text-sm text-slate-100 placeholder:text-slate-500 focus:border-cyan-400 focus:outline-none"
            />
          </div>

          {/* Interactive Category Filter Buttons */}
          <div className="flex flex-wrap items-center gap-2">
            <div
              role="group"
              aria-label="Filter by category"
              className="flex flex-wrap items-center gap-1 p-1 rounded-xl bg-[#050C1B] border border-slate-800"
            >
              {CATEGORIES.map((category) => (
                <button
                  key={category}
                  type="button"
                  onClick={() => setSelectedCategory(category)}
                  className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-colors whitespace-nowrap cursor-pointer ${
                    selectedCategory === category
                      ? 'bg-cyan-400 text-slate-950 font-semibold'
                      : 'text-slate-300 hover:text-slate-100'
                  }`}
                >
                  {category}
                </button>
              ))}
            </div>

            <div
              role="group"
              aria-label="Filter by hand usage"
              className="flex items-center gap-1 p-1 rounded-xl bg-[#050C1B] border border-slate-800"
            >
              {HAND_FILTERS.map((hf) => (
                <button
                  key={hf}
                  type="button"
                  onClick={() => setHandFilter(hf)}
                  className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-colors whitespace-nowrap cursor-pointer ${
                    handFilter === hf
                      ? 'bg-cyan-400/20 text-cyan-200 border border-cyan-400/30'
                      : 'text-slate-300 hover:text-slate-100'
                  }`}
                >
                  {hf === 'All' ? 'All Hands' : hf}
                </button>
              ))}
            </div>
          </div>
        </div>

        <p className="text-xs text-slate-400 font-mono tabular-nums">
          Showing {filteredEntries.length} of {ISL_LIBRARY_ENTRIES.length} ISL entries
        </p>
      </div>

      {/* Results Grid */}
      {filteredEntries.length === 0 ? (
        <div className="glass-panel rounded-2xl p-10 text-center space-y-3">
          <p className="font-display text-lg font-semibold text-slate-100">
            No matching ISL entries found
          </p>
          <p className="text-sm text-slate-400">
            Try clearing your search query or switching back to all categories.
          </p>
          <button
            type="button"
            onClick={() => {
              setSearchQuery('');
              setSelectedCategory('All');
              setHandFilter('All');
            }}
            className="px-4 py-2 rounded-lg text-xs font-semibold bg-cyan-400 text-slate-950 hover:bg-cyan-300 transition-colors cursor-pointer"
          >
            Reset Filters
          </button>
        </div>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
          {filteredEntries.map((entry) => {
            const isSpeakingThis = speakingId === entry.id;
            return (
              <article
                key={entry.id}
                className="glass-panel rounded-2xl p-5 flex flex-col justify-between gap-4"
              >
                <div className="space-y-4">
                  {/* Lead directly with title + quiet unboxed metadata */}
                  <div className="space-y-1">
                    <h2 className="font-display text-xl font-semibold text-slate-50">
                      {entry.term}
                    </h2>
                    <div className="flex flex-wrap items-center gap-2 text-xs text-slate-400">
                      <span className="text-cyan-300 font-medium">{entry.category}</span>
                      <span aria-hidden="true">·</span>
                      <span>{entry.handUsage}</span>
                      <span aria-hidden="true">·</span>
                      <span>{entry.difficulty}</span>
                    </div>
                  </div>

                  <SignPostureGraphic
                    postureType={entry.postureType}
                    handUsage={entry.handUsage}
                  />

                  <p className="text-sm text-slate-300 leading-relaxed">{entry.summary}</p>

                  <div className="space-y-1.5">
                    <p className="text-xs font-semibold text-slate-200">How to sign</p>
                    <ol className="space-y-1 text-xs text-slate-300 list-decimal list-inside leading-relaxed">
                      {entry.steps.map((step, index) => (
                        <li key={index}>{step}</li>
                      ))}
                    </ol>
                  </div>

                  <p className="text-xs text-slate-400">
                    <strong className="text-slate-200 font-medium">Hand shape:</strong>{' '}
                    {entry.handShapeNote}
                  </p>
                </div>

                <div className="pt-3 border-t border-slate-800/80 flex items-center justify-between gap-3">
                  <span className="text-xs text-slate-400 truncate" title={entry.examplePhrase}>
                    &ldquo;{entry.examplePhrase}&rdquo;
                  </span>
                  <button
                    type="button"
                    onClick={() => handleToggleSpeech(entry.id, entry.examplePhrase)}
                    className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                      isSpeakingThis
                        ? 'bg-amber-400 text-slate-950 font-semibold'
                        : 'bg-cyan-400/15 border border-cyan-400/30 text-cyan-200 hover:bg-cyan-400/25'
                    }`}
                  >
                    {isSpeakingThis ? (
                      <>
                        <VolumeX className="w-3.5 h-3.5" />
                        <span>Stop</span>
                      </>
                    ) : (
                      <>
                        <Volume2 className="w-3.5 h-3.5" />
                        <span>Listen</span>
                      </>
                    )}
                  </button>
                </div>
              </article>
            );
          })}
        </div>
      )}
    </section>
  );
};
