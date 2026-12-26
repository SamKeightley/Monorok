import { useId } from 'react';

interface BrandMarkProps {
  className?: string;
}

/**
 * Geometric Basalt Monolith & Optical Prism emblem representing Monorok:
 * - Hexagonal carved basalt silhouette (single zero-dependency workspace)
 * - Corporate sapphire-to-cerulean gradient structural edge & optical prism facets
 * - Precision machined 'M' core
 */
export function BrandMark({ className = 'h-7 w-7' }: BrandMarkProps) {
  const gradId = useId();
  const outerGrad = `${gradId}-outer`;
  const innerGrad = `${gradId}-inner`;

  return (
    <svg
      viewBox="0 0 64 64"
      fill="none"
      aria-hidden="true"
      className={className}
    >
      <defs>
        <linearGradient id={outerGrad} x1="11" y1="7" x2="53" y2="57" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#4AA8DE" />
          <stop offset="48%" stopColor="#1888B8" />
          <stop offset="100%" stopColor="#094D8E" />
        </linearGradient>
        <linearGradient id={innerGrad} x1="32" y1="7" x2="32" y2="57" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#162338" />
          <stop offset="100%" stopColor="#0B1322" />
        </linearGradient>
      </defs>
      <rect width="64" height="64" rx="14" fill="#090D16" />
      <path
        d="M32 7L53 19V45L32 57L11 45V19L32 7Z"
        fill={`url(#${innerGrad})`}
        stroke={`url(#${outerGrad})`}
        strokeWidth="2.6"
      />
      <path
        d="M32 7V32L53 19"
        stroke="#4AA8DE"
        strokeWidth="1.8"
        strokeOpacity="0.82"
      />
      <path
        d="M32 32L11 19"
        stroke="#2DD4BF"
        strokeWidth="1.8"
        strokeOpacity="0.72"
      />
      <path
        d="M21 43V23L32 33L43 23V43"
        stroke="#F5F7FA"
        strokeWidth="4"
        strokeLinecap="square"
        strokeLinejoin="miter"
      />
    </svg>
  );
}
