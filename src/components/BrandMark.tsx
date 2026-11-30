import React from 'react';

interface BrandMarkProps {
  className?: string;
}

export const BrandMark: React.FC<BrandMarkProps> = ({ className = 'w-8 h-8' }) => {
  return (
    <svg
      viewBox="0 0 36 36"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={className}
      aria-hidden="true"
    >
      <rect
        x="1.5"
        y="1.5"
        width="33"
        height="33"
        rx="9"
        fill="rgba(15, 29, 54, 0.9)"
        stroke="rgba(34, 211, 238, 0.4)"
        strokeWidth="1.5"
      />
      {/* Stylized open hand gesture */}
      <path
        d="M12.5 23.5V15.5C12.5 14.67 13.17 14 14 14C14.83 14 15.5 14.67 15.5 15.5V19"
        stroke="#22D3EE"
        strokeWidth="1.75"
        strokeLinecap="round"
      />
      <path
        d="M15.5 18.5V11.5C15.5 10.67 16.17 10 17 10C17.83 10 18.5 10.67 18.5 11.5V18.5"
        stroke="#E0F2FE"
        strokeWidth="1.75"
        strokeLinecap="round"
      />
      <path
        d="M18.5 18.5V12.5C18.5 11.67 19.17 11 20 11C20.83 11 21.5 11.67 21.5 12.5V21C21.5 24.31 18.81 27 15.5 27H14.5C11.74 27 9.5 24.76 9.5 22V18.5C9.5 17.67 10.17 17 11 17C11.83 17 12.5 17.67 12.5 18.5"
        stroke="#22D3EE"
        strokeWidth="1.75"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      {/* Acoustic speech waves */}
      <path
        d="M24.2 14.2C25.5 15.6 25.5 18.4 24.2 19.8"
        stroke="#67E8F9"
        strokeWidth="1.6"
        strokeLinecap="round"
      />
      <path
        d="M26.8 11.8C29 14.4 29 19.6 26.8 22.2"
        stroke="#22D3EE"
        strokeOpacity="0.65"
        strokeWidth="1.6"
        strokeLinecap="round"
      />
    </svg>
  );
};
