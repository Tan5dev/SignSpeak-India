import React from 'react';
import type { ISLSignEntry } from '../types/isl';

interface SignPostureGraphicProps {
  postureType: ISLSignEntry['postureType'];
  handUsage: ISLSignEntry['handUsage'];
}

/**
 * Clean geometric landmark-style vector illustrations for each ISL Learning Library card.
 * Helps learners understand single-hand vs two-hand spatial orientation and motion cues.
 */
export const SignPostureGraphic: React.FC<SignPostureGraphicProps> = ({
  postureType,
  handUsage,
}) => {
  const isTwoHanded = handUsage === 'Two-Handed';

  const renderPosture = () => {
    switch (postureType) {
      case 'namaste':
        return (
          <g strokeLinecap="round" strokeLinejoin="round">
            {/* Left & Right Palms Pressed */}
            <path d="M46 68 L46 30 C46 25 50 25 50 30 L50 68 Z" fill="rgba(34,211,238,0.16)" stroke="#22D3EE" strokeWidth="1.8" />
            <path d="M54 68 L54 30 C54 25 58 25 58 30 L58 68 Z" fill="rgba(94,234,212,0.16)" stroke="#5EEAD4" strokeWidth="1.8" />
            <line x1="52" y1="22" x2="52" y2="72" stroke="#E0F2FE" strokeWidth="1.2" strokeDasharray="3 3" />
            <circle cx="50" cy="30" r="2.2" fill="#22D3EE" />
            <circle cx="54" cy="30" r="2.2" fill="#5EEAD4" />
          </g>
        );
      case 'thank_you':
      case 'welcome':
        return (
          <g strokeLinecap="round" strokeLinejoin="round">
            {/* Open Palm + Directional Motion Arc */}
            <rect x="34" y="34" width="22" height="30" rx="6" fill="rgba(34,211,238,0.14)" stroke="#22D3EE" strokeWidth="1.8" />
            <path d="M62 42 C72 42 78 48 80 56" stroke="#67E8F9" strokeWidth="1.8" strokeDasharray="3 3" />
            <path d="M76 53 L80 57 L83 52" stroke="#67E8F9" strokeWidth="1.8" />
            {isTwoHanded && (
              <rect x="64" y="28" width="18" height="24" rx="5" fill="rgba(94,234,212,0.12)" stroke="#5EEAD4" strokeWidth="1.6" />
            )}
          </g>
        );
      case 'please':
      case 'sorry':
        return (
          <g strokeLinecap="round" strokeLinejoin="round">
            {/* Circular motion on chest */}
            <circle cx="52" cy="48" r="18" stroke="#67E8F9" strokeWidth="1.6" strokeDasharray="4 3" fill="none" />
            <path d="M66 36 L70 40 L64 42" stroke="#67E8F9" strokeWidth="1.6" />
            {postureType === 'sorry' ? (
              <rect x="44" y="40" width="16" height="16" rx="5" fill="rgba(34,211,238,0.22)" stroke="#22D3EE" strokeWidth="1.8" />
            ) : (
              <path d="M44 58 L44 40 M49 58 L49 36 M54 58 L54 37 M59 58 L59 41" stroke="#22D3EE" strokeWidth="2.2" />
            )}
          </g>
        );
      case 'help':
        return (
          <g strokeLinecap="round" strokeLinejoin="round">
            {/* Base open palm + Fist thumbs-up rising */}
            <path d="M28 60 L76 60" stroke="#5EEAD4" strokeWidth="3.2" />
            <rect x="42" y="38" width="18" height="18" rx="4" fill="rgba(34,211,238,0.2)" stroke="#22D3EE" strokeWidth="1.8" />
            <line x1="47" y1="38" x2="47" y2="27" stroke="#E0F2FE" strokeWidth="2.4" />
            <path d="M68 48 L68 32 M64 36 L68 31 L72 36" stroke="#67E8F9" strokeWidth="1.6" />
          </g>
        );
      case 'letter_a':
      case 'letter_b':
      case 'hospital':
        return (
          <g strokeLinecap="round" strokeLinejoin="round">
            {/* Two-handed interaction nodes */}
            <circle cx="40" cy="48" r="12" fill="rgba(34,211,238,0.14)" stroke="#22D3EE" strokeWidth="1.8" />
            <circle cx="64" cy="48" r="12" fill="rgba(94,234,212,0.14)" stroke="#5EEAD4" strokeWidth="1.8" />
            <circle cx="52" cy="48" r="3.5" fill="#E0F2FE" />
            <line x1="40" y1="48" x2="64" y2="48" stroke="#E0F2FE" strokeWidth="1.4" strokeDasharray="2 2" />
          </g>
        );
      case 'letter_c':
        return (
          <g strokeLinecap="round" strokeLinejoin="round">
            <path
              d="M64 30 C44 28 34 38 34 48 C34 58 44 68 64 66"
              stroke="#22D3EE"
              strokeWidth="4"
              fill="none"
            />
            <circle cx="64" cy="30" r="3" fill="#E0F2FE" />
            <circle cx="64" cy="66" r="3" fill="#E0F2FE" />
          </g>
        );
      case 'number_one':
      case 'understand':
        return (
          <g strokeLinecap="round" strokeLinejoin="round">
            <rect x="42" y="48" width="20" height="18" rx="5" fill="rgba(34,211,238,0.18)" stroke="#22D3EE" strokeWidth="1.8" />
            <line x1="48" y1="48" x2="48" y2="24" stroke="#E0F2FE" strokeWidth="3.2" />
            <circle cx="48" cy="24" r="3" fill="#22D3EE" />
          </g>
        );
      case 'number_five':
        return (
          <g strokeLinecap="round" strokeLinejoin="round">
            <rect x="40" y="50" width="24" height="18" rx="6" fill="rgba(34,211,238,0.16)" stroke="#22D3EE" strokeWidth="1.8" />
            <line x1="34" y1="48" x2="40" y2="56" stroke="#22D3EE" strokeWidth="2.4" />
            <line x1="44" y1="50" x2="44" y2="27" stroke="#22D3EE" strokeWidth="2.4" />
            <line x1="51" y1="50" x2="51" y2="23" stroke="#E0F2FE" strokeWidth="2.4" />
            <line x1="58" y1="50" x2="58" y2="27" stroke="#22D3EE" strokeWidth="2.4" />
            <line x1="65" y1="52" x2="70" y2="33" stroke="#22D3EE" strokeWidth="2.4" />
          </g>
        );
      default:
        return (
          <g strokeLinecap="round" strokeLinejoin="round">
            <circle cx="52" cy="48" r="16" fill="rgba(34,211,238,0.14)" stroke="#22D3EE" strokeWidth="1.8" />
            <circle cx="45" cy="44" r="2.5" fill="#E0F2FE" />
            <circle cx="52" cy="39" r="2.5" fill="#22D3EE" />
            <circle cx="59" cy="44" r="2.5" fill="#E0F2FE" />
            <path d="M44 56 L60 56" stroke="#67E8F9" strokeWidth="2" />
          </g>
        );
    }
  };

  return (
    <svg
      viewBox="0 0 104 92"
      className="w-full h-24 rounded-lg bg-[#071021]/90 border border-cyan-400/15"
      aria-hidden="true"
    >
      {/* Subtle coordinate grid */}
      <line x1="0" y1="46" x2="104" y2="46" stroke="rgba(148,163,184,0.08)" strokeWidth="1" />
      <line x1="52" y1="0" x2="52" y2="92" stroke="rgba(148,163,184,0.08)" strokeWidth="1" />
      {renderPosture()}
    </svg>
  );
};
