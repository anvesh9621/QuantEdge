export default function AssistantLogo({ size = 24, className = '' }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 32 32"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={className}
      aria-hidden="true"
    >
      <rect
        x="1.5"
        y="1.5"
        width="29"
        height="29"
        rx="8"
        fill="#0F1724"
        stroke="rgba(0, 200, 5, 0.45)"
        strokeWidth="1.5"
      />
      <path
        d="M7.5 21.5L13 15.5L17.2 18.2L23.5 10.5"
        stroke="#00C805"
        strokeWidth="2.2"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <path
        d="M20.2 10.5H23.8V14.1"
        stroke="#00C805"
        strokeWidth="2"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <circle cx="24" cy="9.5" r="2.2" fill="#00C805" />
      <circle cx="7.5" cy="21.5" r="1.6" fill="#6EE787" />
    </svg>
  )
}
