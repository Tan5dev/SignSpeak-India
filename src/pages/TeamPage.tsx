import React, { useState } from 'react';
import { TEAM_MEMBERS } from '../data/islLibraryData';

export const TeamPage: React.FC = () => {
  const [failedImages, setFailedImages] = useState<Record<string, boolean>>({});

  const markFailed = (id: string) => {
    setFailedImages((prev) => ({ ...prev, [id]: true }));
  };

  return (
    <section className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-10 space-y-10">
      <div className="space-y-2 max-w-2xl">
        <p className="text-xs font-medium text-cyan-300 tracking-wide">
          Engineering & Accessibility Research
        </p>
        <h1 className="font-display text-3xl sm:text-4xl font-semibold text-slate-50 tracking-tight">
          Meet the SignSpeak India Team
        </h1>
        <p className="text-sm sm:text-base text-slate-300 leading-relaxed">
          A multidisciplinary team focused on assistive computer vision, Indian Sign Language
          curriculum design, and accessible browser interfaces.
        </p>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-6">
        {TEAM_MEMBERS.map((member) => {
          const isBroken = Boolean(failedImages[member.id]);
          return (
            <article
              key={member.id}
              className="glass-panel rounded-2xl overflow-hidden flex flex-col"
            >
              <div className="aspect-square w-full bg-[#071124] overflow-hidden">
                {!isBroken ? (
                  <img
                    src={member.imagePath}
                    alt={`Portrait of ${member.name}, ${member.role}`}
                    referrerPolicy="no-referrer"
                    onError={() => markFailed(member.id)}
                    className="w-full h-full object-cover"
                  />
                ) : (
                  <div className="w-full h-full flex items-center justify-center bg-gradient-to-br from-[#0E1E3B] to-[#060D1A]">
                    <span className="font-display text-3xl font-semibold text-cyan-300">
                      {member.initials}
                    </span>
                  </div>
                )}
              </div>

              <div className="p-5 space-y-2.5 flex-1 flex flex-col">
                <div>
                  <h2 className="font-display text-lg font-semibold text-slate-50">
                    {member.name}
                  </h2>
                  <p className="text-xs font-medium text-cyan-300 mt-0.5">{member.role}</p>
                </div>

                <p className="text-xs text-slate-400">{member.specialty}</p>

                <p className="text-sm text-slate-300 leading-relaxed pt-1">{member.bio}</p>
              </div>
            </article>
          );
        })}
      </div>
    </section>
  );
};
