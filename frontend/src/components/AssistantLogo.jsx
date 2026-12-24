export default function AssistantLogo({ size = 26, className = '' }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 36 36"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={className}
      aria-hidden="true"
    >
      <defs>
        <linearGradient id="qeBadgeBg" x1="4" y1="2" x2="32" y2="34" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#162235" />
          <stop offset="100%" stopColor="#0B111C" />
        </linearGradient>
        <linearGradient id="qeTrendLine" x1="7" y1="24" x2="26" y2="11" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#10B981" />
          <stop offset="100%" stopColor="#00E676" />
        </linearGradient>
      </defs>

      <rect
        x="1.5"
        y="1.5"
        width="33"
        height="33"
        rx="10"
        fill="url(#qeBadgeBg)"
        stroke="rgba(0, 200, 5, 0.55)"
        strokeWidth="1.4"
      />

      {/* Subtle quant bar backdrop */}
      <rect x="7.5" y="21" width="3" height="6" rx="1.2" fill="rgba(0, 200, 5, 0.25)" />
      <rect x="13" y="17.5" width="3" height="9.5" rx="1.2" fill="rgba(0, 200, 5, 0.35)" />
      <rect x="18.5" y="19" width="3" height="8" rx="1.2" fill="rgba(0, 200, 5, 0.35)" />
      <rect x="24" y="13.5" width="3" height="13.5" rx="1.2" fill="rgba(0, 200, 5, 0.48)" />

      {/* Ascending signal curve */}
      <path
        d="M8.5 22L14 16.5L19 19L25.5 11.5"
        stroke="url(#qeTrendLine)"
        strokeWidth="2.3"
        strokeLinecap="round"
        strokeLinejoin="round"
      />

      {/* Precision AI four-point spark */}
      <path
        d="M27.5 6.5L28.4 9.1L31 10L28.4 10.9L27.5 13.5L26.6 10.9L24 10L26.6 9.1L27.5 6.5Z"
        fill="#00E676"
      />
    </svg>
  )
}
