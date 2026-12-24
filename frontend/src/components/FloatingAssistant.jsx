import { useEffect, useRef, useState } from 'react'
import AskQuantEdgePanel from './AskQuantEdgePanel'
import AssistantLogo from './AssistantLogo'

const API = import.meta.env.VITE_API_URL || 'http://localhost:8000'
const FULL_LAUNCHER_TEXT = 'Ask QuantEdge'

export default function FloatingAssistant({ selectedSymbol, chartRange, chartType }) {
  const [windowState, setWindowState] = useState('closed') // 'closed' | 'open' | 'minimized'
  const [health, setHealth] = useState(null)
  const [typedLength, setTypedLength] = useState(FULL_LAUNCHER_TEXT.length)
  const [hasActiveSession, setHasActiveSession] = useState(false)
  const [prefersReducedMotion, setPrefersReducedMotion] = useState(() => {
    if (typeof window === 'undefined' || !window.matchMedia) return false
    return window.matchMedia('(prefers-reduced-motion: reduce)').matches
  })

  const hasUnsavedWorkRef = useRef(false)
  const windowRef = useRef(null)
  const launcherRef = useRef(null)
  const composerInputRef = useRef(null)

  useEffect(() => {
    if (typeof window === 'undefined' || !window.matchMedia) return
    const mq = window.matchMedia('(prefers-reduced-motion: reduce)')
    const onChange = (evt) => setPrefersReducedMotion(evt.matches)
    mq.addEventListener?.('change', onChange)
    return () => mq.removeEventListener?.('change', onChange)
  }, [])

  // Fetch initial health so launcher dot accurately reflects backend status
  useEffect(() => {
    let active = true
    fetch(`${API}/api/assistant/health`)
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (active) setHealth(data)
      })
      .catch(() => {
        if (active) setHealth({ status: 'unreachable', detail: 'Assistant service unreachable.' })
      })
    return () => {
      active = false
    }
  }, [])

  // Smooth typing loop on launcher when closed/minimized and reduced motion is off
  useEffect(() => {
    if (windowState === 'open' || prefersReducedMotion) {
      return
    }

    let timeoutId = null
    let cancelled = false

    const runCycle = () => {
      if (cancelled) return
      let idx = 0
      setTypedLength(0)

      const typeNext = () => {
        if (cancelled) return
        idx += 1
        setTypedLength(idx)
        if (idx < FULL_LAUNCHER_TEXT.length) {
          timeoutId = setTimeout(typeNext, 72)
        } else {
          // Keep full "Ask QuantEdge" visible briefly before repeating
          timeoutId = setTimeout(runCycle, 5500)
        }
      }

      timeoutId = setTimeout(typeNext, 160)
    }

    runCycle()
    return () => {
      cancelled = true
      if (timeoutId) clearTimeout(timeoutId)
    }
  }, [windowState, prefersReducedMotion])

  // Focus composer input when floating window opens
  useEffect(() => {
    if (windowState === 'open') {
      const id = requestAnimationFrame(() => {
        composerInputRef.current?.focus()
      })
      return () => cancelAnimationFrame(id)
    }
  }, [windowState])

  // Close on outside click ONLY if no conversation/draft work would be hidden accidentally
  useEffect(() => {
    if (windowState !== 'open') return
    const handleOutsideClick = (evt) => {
      if (hasUnsavedWorkRef.current) return
      if (windowRef.current?.contains(evt.target)) return
      if (launcherRef.current?.contains(evt.target)) return
      setWindowState('closed')
    }
    document.addEventListener('mousedown', handleOutsideClick)
    return () => document.removeEventListener('mousedown', handleOutsideClick)
  }, [windowState])

  const isConfigured = health?.status === 'configured'
  const statusDotClass = isConfigured
    ? 'aq-dot-ready'
    : health?.status === 'unreachable'
    ? 'aq-dot-offline'
    : 'aq-dot-warn'

  const launcherLabel =
    windowState === 'open' || prefersReducedMotion
      ? FULL_LAUNCHER_TEXT
      : FULL_LAUNCHER_TEXT.slice(0, typedLength)

  const toggleFromLauncher = () => {
    setWindowState((prev) => (prev === 'open' ? 'minimized' : 'open'))
  }

  return (
    <div className="aq-floating-layer">
      {/* Keep panel mounted while minimized/closed-after-opening so conversation never resets */}
      <div
        ref={windowRef}
        className={`aq-float-window ${windowState === 'open' ? 'is-open' : 'is-hidden'}`}
        aria-hidden={windowState !== 'open'}
      >
        <AskQuantEdgePanel
          selectedSymbol={selectedSymbol}
          chartRange={chartRange}
          chartType={chartType}
          initialHealth={health}
          onHealthUpdate={setHealth}
          onMinimize={() => setWindowState('minimized')}
          onClose={() => setWindowState('closed')}
          isOpen={windowState === 'open'}
          composerInputRef={composerInputRef}
          onWorkStateChange={(hasWork) => {
            hasUnsavedWorkRef.current = hasWork
            setHasActiveSession(hasWork)
          }}
        />
      </div>

      <button
        ref={launcherRef}
        type="button"
        className={`aq-launcher ${windowState === 'open' ? 'is-active' : ''}`}
        onClick={toggleFromLauncher}
        aria-expanded={windowState === 'open'}
        aria-label={
          windowState === 'minimized'
            ? 'Restore Ask QuantEdge chat'
            : windowState === 'open'
            ? 'Minimize Ask QuantEdge chat'
            : 'Open Ask QuantEdge AI Assistant'
        }
      >
        <span className="aq-launcher-logo-wrap">
          <AssistantLogo size={28} />
          <span
            className={`aq-launcher-status ${statusDotClass}`}
            title={health?.detail || (isConfigured ? 'AI Ready' : 'Checking Assistant')}
          />
        </span>

        <span className="aq-launcher-label">
          <span className="aq-launcher-typed">{launcherLabel}</span>
          {!prefersReducedMotion && windowState !== 'open' && (
            <span className="aq-typing-cursor" aria-hidden="true" />
          )}
        </span>

        {hasActiveSession && windowState !== 'open' && (
          <span className="aq-launcher-session-badge" title="Active conversation preserved" />
        )}
      </button>
    </div>
  )
}
