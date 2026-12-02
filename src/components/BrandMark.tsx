interface BrandMarkProps {
  className?: string;
}

/**
 * Geometric Basalt Monolith & Optical Prism emblem representing Monorok:
 * - Hexagonal carved basalt silhouette (single zero-dependency workspace)
 * - Terracotta structural edge, tungsten-gold & verdigris prism facets (spectral BSDF & SI physics)
 * - Precision machined 'M' core
 */
export function BrandMark({ className = 'h-7 w-7' }: BrandMarkProps) {
  return (
    <svg
      viewBox="0 0 64 64"
      fill="none"
      aria-hidden="true"
      className={className}
    >
      <rect width="64" height="64" rx="14" fill="#0B0D13" />
      <path
        d="M32 7L53 19V45L32 57L11 45V19L32 7Z"
        fill="#131722"
        stroke="#E85D2A"
        strokeWidth="2.5"
      />
      <path
        d="M32 7V32L53 19"
        stroke="#D6A74F"
        strokeWidth="1.8"
        strokeOpacity="0.8"
      />
      <path
        d="M32 32L11 19"
        stroke="#2DD4BF"
        strokeWidth="1.8"
        strokeOpacity="0.8"
      />
      <path
        d="M21 43V23L32 33L43 23V43"
        stroke="#F3F4F6"
        strokeWidth="4"
        strokeLinecap="square"
        strokeLinejoin="miter"
      />
    </svg>
  );
}
