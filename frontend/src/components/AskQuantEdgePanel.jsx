import { useEffect, useRef, useState } from 'react'
import {
  AlertCircle,
  AlertTriangle,
  BookOpen,
  Check,
  ChevronDown,
  Clock,
  Copy,
  ExternalLink,
  History,
  MessageSquarePlus,
  Minus,
  Send,
  ShieldAlert,
  Square,
  ThumbsDown,
  ThumbsUp,
  Trash2,
  X,
} from 'lucide-react'
import AssistantLogo from './AssistantLogo'
import MarkdownContent, { InlineMarkdown } from './MarkdownContent'
import {
  formatINR,
  formatINRInText,
  presentAssistantMessage,
} from '../utils/assistantPresentation'

const API = import.meta.env.VITE_API_URL || 'http://localhost:8000'
const SESSION_STORAGE_KEY = 'quantedge_assistant_session'

function getOrCreateSessionId() {
  try {
    const existing = localStorage.getItem(SESSION_STORAGE_KEY)
    if (existing && /^[A-Za-z0-9_-]{8,64}$/.test(existing)) {
      return existing
    }
    const created =
      typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function'
        ? crypto.randomUUID()
        : `qe_${Date.now()}_${Math.random().toString(36).slice(2, 12)}`
    localStorage.setItem(SESSION_STORAGE_KEY, created)
    return created
  } catch {
    return `qe_mem_${Date.now()}`
  }
}

const GENERAL_STARTERS = [
  'Explain how NIFTY 50 works.',
  'Explain RSI in simple terms.',
  'What does QuantEdge confidence mean?',
  'Compare RELIANCE and TCS.',
  'Explain fundamental vs technical analysis.',
]

function buildContextStarters(symbol) {
  if (!symbol) return GENERAL_STARTERS
  const compareTarget = symbol === 'TCS' ? 'INFY' : 'TCS'
  return [
    `Analyze ${symbol}.`,
    `Explain ${symbol}'s current prediction.`,
    `What do ${symbol}'s technical indicators show?`,
    `Compare ${symbol} and ${compareTarget}.`,
    'Explain RSI in simple terms.',
  ]
}

function ToneIcon({ tone }) {
  if (tone === 'positive') return <span className="aq-tone-glyph" aria-hidden="true">▲</span>
  if (tone === 'negative') return <span className="aq-tone-glyph" aria-hidden="true">▼</span>
  if (tone === 'warning') return <span className="aq-tone-glyph" aria-hidden="true">◆</span>
  return null
}

function SignalPill({ decision }) {
  if (!decision) return null
  const upper = String(decision).toUpperCase()
  const cls = upper === 'BUY' ? 'tone-buy' : upper === 'SELL' ? 'tone-sell' : 'tone-hold'
  const glyph = upper === 'BUY' ? '▲' : upper === 'SELL' ? '▼' : '◆'
  return (
    <span className={`aq-signal-pill ${cls}`} aria-label={`Official QuantEdge signal ${upper}`}>
      <span aria-hidden="true">{glyph}</span>
      <span>{upper}</span>
    </span>
  )
}

function CollapsibleSources({ sources, freshnessTimestamp, isStale }) {
  const hasSources = Array.isArray(sources) && sources.length > 0
  if (!hasSources && !freshnessTimestamp) return null

  return (
    <details className="aq-details-accordion">
      <summary className="aq-details-summary">
        <span className="aq-summary-label">
          <BookOpen size={13} />
          <span>
            Sources{hasSources ? ` (${sources.length})` : ''} &amp; data freshness
          </span>
        </span>
        <ChevronDown size={14} className="aq-details-chevron" />
      </summary>
      <div className="aq-details-body">
        {(freshnessTimestamp || isStale) && (
          <div className={`aq-freshness-row ${isStale ? 'is-stale' : ''}`}>
            <Clock size={11} />
            <span>
              {isStale
                ? `Delayed / stale data (${freshnessTimestamp || 'check date'})`
                : `Verified data timestamp: ${formatINRInText(freshnessTimestamp)}`}
            </span>
          </div>
        )}
        {hasSources && (
          <div className="aq-sources-row" aria-label="Knowledge sources">
            {sources.map((src, sIdx) =>
              src.url ? (
                <a
                  key={`${src.document_id}_${sIdx}`}
                  href={src.url}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="aq-source-chip"
                >
                  <span>
                    {src.title}
                    {src.section_heading ? ` · ${src.section_heading}` : ''}
                  </span>
                  <ExternalLink size={10} />
                </a>
              ) : (
                <span key={`${src.document_id}_${sIdx}`} className="aq-source-chip">
                  {src.title}
                  {src.section_heading ? ` · ${src.section_heading}` : ''}
                </span>
              )
            )}
          </div>
        )}
      </div>
    </details>
  )
}

function CriticalWarnings({ warnings }) {
  if (!Array.isArray(warnings) || warnings.length === 0) return null
  return (
    <div className="aq-critical-alert" role="note" aria-label="Important data warnings">
      {warnings.map((w, idx) => (
        <div key={idx} className="aq-critical-line">
          <AlertTriangle size={13} />
          <span>{formatINRInText(w)}</span>
        </div>
      ))}
    </div>
  )
}

function AssistantMessageView({ message }) {
  if (message.isStreaming) {
    return message.content ? (
      <div className="aq-stream-body">
        <MarkdownContent text={message.content} />
        <span className="aq-stream-cursor" aria-hidden="true" />
      </div>
    ) : (
      <div className="aq-thinking-row">
        <span className="aq-pulse-dot" aria-hidden="true" />
        <span>
          {message.structured_content?.tool_traces?.length > 0
            ? 'Synthesizing live QuantEdge data...'
            : 'Researching QuantEdge data...'}
        </span>
      </div>
    )
  }

  const view = presentAssistantMessage(message)

  // Layout 1: Simple Educational Explanation
  if (view.layout === 'education') {
    return (
      <div className="aq-concise-answer">
        <MarkdownContent text={view.bodyText} />
        <CriticalWarnings warnings={view.criticalWarnings} />
        <CollapsibleSources
          sources={view.sources}
          freshnessTimestamp={view.freshnessTimestamp}
          isStale={view.isStale}
        />
      </div>
    )
  }

  // Layout 2: Stock Snapshot (Price + Market Status + Brief Takeaway)
  if (view.layout === 'snapshot') {
    return (
      <div className="aq-structured-answer">
        {view.priceMetric && (
          <section className="aq-snapshot-card" aria-label="Current Price Snapshot">
            <div className="aq-takeaway-header">
              <div className="aq-eyebrow">Latest Price Snapshot</div>
              {view.marketStatus && (
                <span className={`aq-market-badge ${view.marketStatus.toLowerCase() === 'open' ? 'is-open' : ''}`}>
                  {view.marketStatus.toLowerCase() === 'open' ? 'Market Open' : 'Market Closed'}
                </span>
              )}
            </div>
            <div className={`aq-snapshot-price tone-${view.priceMetric.tone}`}>
              <ToneIcon tone={view.priceMetric.tone} />
              <span>{view.priceMetric.value}</span>
            </div>
            {view.takeaway && <p className="aq-takeaway-text">{view.takeaway}</p>}
          </section>
        )}

        {view.metrics.length > 1 && (
          <div className="aq-metrics-grid">
            {view.metrics.slice(1, 5).map((item, idx) => (
              <div key={idx} className={`aq-metric-card tone-${item.tone}`}>
                <div className="aq-metric-label">
                  <span>{item.label}</span>
                  {item.isStale && <span className="aq-stale-badge">STALE</span>}
                </div>
                <div className="aq-metric-value">
                  <ToneIcon tone={item.tone} />
                  <span>{item.value}</span>
                </div>
              </div>
            ))}
          </div>
        )}

        <CriticalWarnings warnings={view.criticalWarnings} />

        {(view.detailSections.length > 0 || view.analysisSteps.length > 0) && (
          <details className="aq-details-accordion">
            <summary className="aq-details-summary">
              <span>More snapshot details</span>
              <ChevronDown size={14} className="aq-details-chevron" />
            </summary>
            <div className="aq-details-body">
              {view.detailSections.map((sec, sIdx) => (
                <div key={sIdx} className="aq-detail-section">
                  <MarkdownContent text={sec.content} />
                </div>
              ))}
              {view.analysisSteps.length > 0 && (
                <ul className="aq-steps-list">
                  {view.analysisSteps.map((stepText, idx) => (
                    <li key={idx}>{stepText}</li>
                  ))}
                </ul>
              )}
            </div>
          </details>
        )}

        <CollapsibleSources
          sources={view.sources}
          freshnessTimestamp={view.freshnessTimestamp}
          isStale={view.isStale}
        />
      </div>
    )
  }

  // Layouts 3, 4, 5: Conclusion-First (Comparison, Prediction, Complex Analysis)
  return (
    <div className="aq-structured-answer">
      {/* 1. Conclusion / Takeaway + Official Signal */}
      {(view.takeaway || view.officialSignal) && (
        <section className="aq-takeaway-card" aria-label="Quick Takeaway">
          <div className="aq-takeaway-header">
            <div className="aq-eyebrow">
              {view.layout === 'comparison' ? 'Comparison Takeaway' : 'Quick Takeaway'}
            </div>
            <SignalPill decision={view.officialSignal} />
          </div>
          {view.takeaway && <p className="aq-takeaway-text">{view.takeaway}</p>}
        </section>
      )}

      {/* 2. Key Numerical Facts (3-5 compact cards or side-by-side table) */}
      {Array.isArray(view.comparisonRows) && view.comparisonRows.length >= 2 ? (
        <section className="aq-block-section" aria-label="Stock comparison">
          <div className="aq-eyebrow">Key Figures Side by Side</div>
          <div className="aq-compare-wrap">
            <table className="aq-compare-table">
              <thead>
                <tr>
                  <th>Stock</th>
                  <th>Price</th>
                  <th>Return</th>
                  <th>Signal</th>
                  <th>RSI</th>
                  <th>P/E</th>
                </tr>
              </thead>
              <tbody>
                {view.comparisonRows.map((row) => {
                  const retTone =
                    row.period_return_pct > 0
                      ? 'positive'
                      : row.period_return_pct < 0
                      ? 'negative'
                      : 'neutral'
                  return (
                    <tr key={row.symbol}>
                      <td>
                        <strong>{row.symbol}</strong>
                        {row.is_stale && <span className="aq-stale-mini">Stale</span>}
                      </td>
                      <td>{row.current_price != null ? formatINR(row.current_price) : '—'}</td>
                      <td className={`aq-tone-${retTone}`}>
                        {row.period_return_pct != null
                          ? `${row.period_return_pct >= 0 ? '▲ +' : '▼ '}${row.period_return_pct.toFixed(2)}%`
                          : '—'}
                      </td>
                      <td>
                        <SignalPill decision={row.decision} />
                        {!row.decision && '—'}
                      </td>
                      <td>{row.rsi_14 != null ? row.rsi_14.toFixed(1) : '—'}</td>
                      <td>{row.pe_ratio != null ? row.pe_ratio.toFixed(1) : '—'}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        </section>
      ) : view.metrics.length > 0 ? (
        <section className="aq-block-section" aria-label="Important Numbers">
          <div className="aq-eyebrow">Important Numbers</div>
          <div className="aq-metrics-grid">
            {view.metrics.map((item, idx) => (
              <div key={idx} className={`aq-metric-card tone-${item.tone}`}>
                <div className="aq-metric-label">
                  <span>{item.label}</span>
                  {item.isStale && <span className="aq-stale-badge">STALE</span>}
                </div>
                <div className="aq-metric-value">
                  <ToneIcon tone={item.tone} />
                  <span>{item.value}</span>
                </div>
              </div>
            ))}
          </div>
        </section>
      ) : null}

      {/* 3. Brief Plain-English Meaning */}
      {view.meaningItems.length > 0 && (
        <section className="aq-block-section aq-meaning-box" aria-label="What This Means">
          <div className="aq-eyebrow">What This Means</div>
          <ul className="aq-clean-list">
            {view.meaningItems.map((item, idx) => (
              <li key={idx}>
                <InlineMarkdown text={item} />
              </li>
            ))}
          </ul>
        </section>
      )}

      {/* Material Stale / Missing / Outage / Policy Warnings ALWAYS visible */}
      <CriticalWarnings warnings={view.criticalWarnings} />

      {/* 4. Collapsed-by-default Progressive Disclosure: Risks & Limitations */}
      {view.riskItems.length > 0 && (
        <details className="aq-details-accordion aq-risks-accordion">
          <summary className="aq-details-summary">
            <span className="aq-summary-label">
              <ShieldAlert size={13} />
              <span>Risks &amp; model limitations ({view.riskItems.length})</span>
            </span>
            <ChevronDown size={14} className="aq-details-chevron" />
          </summary>
          <div className="aq-details-body">
            <ul className="aq-clean-list">
              {view.riskItems.map((item, idx) => (
                <li key={idx}>
                  <InlineMarkdown text={item} />
                </li>
              ))}
            </ul>
          </div>
        </details>
      )}

      {/* 5. Collapsed-by-default Progressive Disclosure: Detailed Technical Analysis */}
      {(view.detailSections.length > 0 || view.analysisSteps.length > 0) && (
        <details className="aq-details-accordion">
          <summary className="aq-details-summary">
            <span>Detailed analysis &amp; verification steps</span>
            <ChevronDown size={14} className="aq-details-chevron" />
          </summary>
          <div className="aq-details-body">
            {view.detailSections.map((sec, sIdx) => (
              <div key={sIdx} className="aq-detail-section">
                <h5 className="aq-detail-heading">{sec.heading}</h5>
                <MarkdownContent text={sec.content} />
              </div>
            ))}
            {view.analysisSteps.length > 0 && (
              <div className="aq-steps-wrap">
                <div className="aq-eyebrow">Checks Run</div>
                <ul className="aq-steps-list">
                  {view.analysisSteps.map((stepText, idx) => (
                    <li key={idx}>{stepText}</li>
                  ))}
                </ul>
              </div>
            )}
          </div>
        </details>
      )}

      {/* 6. Collapsed-by-default Progressive Disclosure: Sources & Freshness */}
      <CollapsibleSources
        sources={view.sources}
        freshnessTimestamp={view.freshnessTimestamp}
        isStale={view.isStale}
      />
    </div>
  )
}

export default function AskQuantEdgePanel({
  selectedSymbol,
  chartRange,
  chartType,
  initialHealth = null,
  onHealthUpdate,
  onMinimize,
  onClose,
  isOpen = true,
  composerInputRef,
  onWorkStateChange,
}) {
  const [sessionId] = useState(() => getOrCreateSessionId())
  const [health, setHealth] = useState(initialHealth)
  const [conversations, setConversations] = useState([])
  const [activeConvId, setActiveConvId] = useState(null)
  const [messages, setMessages] = useState([])
  const [input, setInput] = useState('')
  const [streaming, setStreaming] = useState(false)
  const [error, setError] = useState(null)
  const [lastFailedPrompt, setLastFailedPrompt] = useState(null)
  const [showHistory, setShowHistory] = useState(false)
  const [copiedId, setCopiedId] = useState(null)
  const [feedbackMap, setFeedbackMap] = useState({})
  const [srAnnouncement, setSrAnnouncement] = useState('')

  const abortRef = useRef(null)
  const endRef = useRef(null)

  const headers = {
    'Content-Type': 'application/json',
    'X-Assistant-Session': sessionId,
  }

  // Inform floating container whether hiding/closing on outside click is safe
  useEffect(() => {
    onWorkStateChange?.(messages.length > 0 || Boolean(input.trim()) || streaming)
  }, [messages.length, input, streaming, onWorkStateChange])

  useEffect(() => {
    if (isOpen) {
      endRef.current?.scrollIntoView({ behavior: 'smooth' })
    }
  }, [messages, streaming, isOpen])

  useEffect(() => {
    let active = true
    fetch(`${API}/api/assistant/health`)
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (active && data) {
          setHealth(data)
          onHealthUpdate?.(data)
        }
      })
      .catch(() => {
        if (active) {
          const fallback = { status: 'unreachable', detail: 'Assistant service unreachable.' }
          setHealth(fallback)
          onHealthUpdate?.(fallback)
        }
      })

    fetch(`${API}/api/assistant/conversations`, {
      headers: { 'X-Assistant-Session': sessionId },
    })
      .then((r) => (r.ok ? r.json() : []))
      .then((list) => {
        if (active && Array.isArray(list)) setConversations(list)
      })
      .catch(() => {})

    return () => {
      active = false
    }
  }, [sessionId, onHealthUpdate])

  const refreshConversations = async () => {
    try {
      const r = await fetch(`${API}/api/assistant/conversations`, {
        headers: { 'X-Assistant-Session': sessionId },
      })
      if (r.ok) {
        const list = await r.json()
        if (Array.isArray(list)) setConversations(list)
      }
    } catch {
      // background refresh failure is non-fatal
    }
  }

  const loadConversation = async (convId) => {
    setError(null)
    try {
      const r = await fetch(`${API}/api/assistant/conversations/${convId}`, {
        headers: { 'X-Assistant-Session': sessionId },
      })
      if (!r.ok) throw new Error('Could not load conversation.')
      const detail = await r.json()
      setActiveConvId(detail.id)
      setMessages(detail.messages || [])
      setShowHistory(false)
    } catch (err) {
      setError(err.message || 'Could not load conversation.')
    }
  }

  const handleDeleteConversation = async (convId, evt) => {
    evt.stopPropagation()
    try {
      const r = await fetch(`${API}/api/assistant/conversations/${convId}`, {
        method: 'DELETE',
        headers: { 'X-Assistant-Session': sessionId },
      })
      if (r.ok) {
        setConversations((prev) => prev.filter((c) => c.id !== convId))
        if (activeConvId === convId) {
          setActiveConvId(null)
          setMessages([])
        }
      }
    } catch {
      setError('Failed to delete conversation.')
    }
  }

  const startNewChat = () => {
    if (streaming && abortRef.current) {
      abortRef.current.abort()
    }
    setActiveConvId(null)
    setMessages([])
    setError(null)
    setLastFailedPrompt(null)
    setShowHistory(false)
    composerInputRef?.current?.focus()
  }

  const stopStreaming = () => {
    if (abortRef.current) {
      abortRef.current.abort()
      abortRef.current = null
    }
    setStreaming(false)
  }

  const handleInputChange = (e) => {
    setInput(e.target.value)
    const el = e.target
    el.style.height = 'auto'
    const nextHeight = Math.min(el.scrollHeight, 120)
    el.style.height = `${nextHeight}px`
    el.style.overflowY = el.scrollHeight > 120 ? 'auto' : 'hidden'
  }

  const sendMessage = async (promptText) => {
    const trimmed = (promptText ?? input).trim()
    if (!trimmed || streaming) return

    setError(null)
    setLastFailedPrompt(null)
    setInput('')
    if (composerInputRef?.current) {
      composerInputRef.current.style.height = 'auto'
      composerInputRef.current.style.overflowY = 'hidden'
    }

    const tempUserId = `user_${Date.now()}`
    const tempAssistantId = `asst_${Date.now()}`

    setMessages((prev) => [
      ...prev,
      { id: tempUserId, role: 'user', content: trimmed },
      { id: tempAssistantId, role: 'assistant', content: '', isStreaming: true },
    ])
    setStreaming(true)

    const controller = new AbortController()
    abortRef.current = controller

    try {
      const resp = await fetch(`${API}/api/assistant/chat`, {
        method: 'POST',
        headers,
        signal: controller.signal,
        body: JSON.stringify({
          conversation_id: activeConvId,
          message: trimmed,
          stream: true,
          context: {
            page: 'stock_detail',
            selected_symbol: selectedSymbol || null,
            chart_range: chartRange || null,
            chart_type: chartType || null,
          },
        }),
      })

      if (!resp.ok || !resp.body) {
        const errPayload = await resp.json().catch(() => ({}))
        throw new Error(errPayload.detail || `Assistant request failed (${resp.status}).`)
      }

      const reader = resp.body.getReader()
      const decoder = new TextDecoder()
      let buffer = ''
      let currentEvent = 'message'

      while (true) {
        const { done, value } = await reader.read()
        if (done) break

        buffer += decoder.decode(value, { stream: true })
        const lines = buffer.split(/\r?\n/)
        buffer = lines.pop() ?? ''

        for (const line of lines) {
          if (line.startsWith('event:')) {
            currentEvent = line.slice(6).trim()
          } else if (line.startsWith('data:')) {
            const rawJson = line.slice(5).trim()
            if (!rawJson) continue
            let data
            try {
              data = JSON.parse(rawJson)
            } catch {
              continue
            }

            if (currentEvent === 'message_start' && data.conversation_id) {
              setActiveConvId(data.conversation_id)
            } else if (currentEvent === 'tool_calls') {
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === tempAssistantId
                    ? {
                        ...m,
                        structured_content: {
                          ...(m.structured_content || {}),
                          tool_traces: data.items || [],
                          key_facts: data.key_facts || [],
                          analysis_steps: data.analysis_steps || [],
                          comparison_rows: data.comparison_rows || [],
                        },
                      }
                    : m
                )
              )
            } else if (currentEvent === 'content_delta' && data.text) {
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === tempAssistantId ? { ...m, content: (m.content || '') + data.text } : m
                )
              )
            } else if (currentEvent === 'sources' && Array.isArray(data.items)) {
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === tempAssistantId ? { ...m, sources: data.items } : m
                )
              )
            } else if (currentEvent === 'message_complete') {
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === tempAssistantId
                    ? {
                        ...m,
                        id: data.message_id || m.id,
                        content: data.sanitized_content || m.content,
                        model_name: data.model_name,
                        structured_content: {
                          ...(m.structured_content || {}),
                          intent: data.intent,
                          sections: data.sections || [],
                          tool_traces: data.tool_traces || m.structured_content?.tool_traces || [],
                          key_facts: data.key_facts || m.structured_content?.key_facts || [],
                          analysis_steps: data.analysis_steps || m.structured_content?.analysis_steps || [],
                          comparison_rows: data.comparison_rows || m.structured_content?.comparison_rows || [],
                          follow_up_prompts: data.follow_up_prompts || [],
                          warnings: data.warnings || [],
                          disclaimer: data.disclaimer,
                        },
                        isStreaming: false,
                      }
                    : m
                )
              )
              refreshConversations()
            } else if (currentEvent === 'error') {
              throw new Error(data.message || 'Assistant failed to respond.')
            }
          }
        }
      }
    } catch (err) {
      if (err.name === 'AbortError') {
        setMessages((prev) =>
          prev.map((m) => (m.id === tempAssistantId ? { ...m, isStreaming: false } : m))
        )
      } else {
        setMessages((prev) => prev.filter((m) => m.id !== tempAssistantId))
        setError(err.message || 'Unable to get a response right now.')
        setLastFailedPrompt(trimmed)
      }
    } finally {
      abortRef.current = null
      setStreaming(false)
    }
  }

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      sendMessage()
    }
  }

  const handlePanelKeyDown = (e) => {
    if (e.key === 'Escape') {
      if (showHistory) {
        setShowHistory(false)
      } else {
        onClose?.()
      }
    }
  }

  const handleCopy = async (id, text) => {
    try {
      await navigator.clipboard.writeText(text)
      setCopiedId(id)
      setSrAnnouncement('Response copied to clipboard.')
      setTimeout(() => setCopiedId(null), 1500)
    } catch {
      setSrAnnouncement('Unable to copy response.')
    }
  }

  const handleFeedback = async (messageId, rating) => {
    if (!messageId || messageId.startsWith('asst_')) return
    setFeedbackMap((prev) => ({ ...prev, [messageId]: rating }))
    try {
      await fetch(`${API}/api/assistant/feedback`, {
        method: 'POST',
        headers,
        body: JSON.stringify({ message_id: messageId, rating }),
      })
    } catch {
      // non-fatal
    }
  }

  const statusText =
    health?.status === 'configured'
      ? `Online (${health.model})`
      : health?.status === 'unconfigured'
      ? 'API Key Not Set'
      : health?.status === 'unreachable'
      ? 'Offline'
      : 'Connecting...'

  const statusDotClass =
    health?.status === 'configured'
      ? 'aq-dot-ready'
      : health?.status === 'unreachable'
      ? 'aq-dot-offline'
      : 'aq-dot-warn'

  const starterPrompts = buildContextStarters(selectedSymbol)

  return (
    <section
      className="aq-window-surface"
      aria-label="Ask QuantEdge AI Market Research Assistant"
      onKeyDown={handlePanelKeyDown}
    >
      <div className="sr-only" role="status" aria-live="polite">
        {srAnnouncement}
      </div>

      {/* ── HEADER ── */}
      <header className="aq-header">
        <div className="aq-title-group">
          <AssistantLogo size={26} />
          <div className="aq-title-meta">
            <div className="aq-title-row">
              <h2 className="aq-title">Ask QuantEdge</h2>
              <span
                className={`aq-header-dot ${statusDotClass}`}
                title={health?.detail || statusText}
                aria-label={statusText}
              />
            </div>
            <div className="aq-subtitle">AI Market Research Assistant</div>
          </div>
        </div>

        <div className="aq-header-actions">
          <button
            type="button"
            className="aq-hdr-btn"
            onClick={() => setShowHistory((v) => !v)}
            aria-label="Conversation history"
            aria-expanded={showHistory}
            title="Conversation history"
          >
            <History size={15} />
          </button>
          <button
            type="button"
            className="aq-hdr-btn"
            onClick={startNewChat}
            aria-label="New conversation"
            title="New conversation"
          >
            <MessageSquarePlus size={15} />
          </button>
          <button
            type="button"
            className="aq-hdr-btn"
            onClick={onMinimize}
            aria-label="Minimize chat"
            title="Minimize"
          >
            <Minus size={15} />
          </button>
          <button
            type="button"
            className="aq-hdr-btn"
            onClick={onClose}
            aria-label="Close chat"
            title="Close (Esc)"
          >
            <X size={15} />
          </button>
        </div>
      </header>

      {/* ── LIVE CONTEXT STRIP ── */}
      <div className="aq-context-strip">
        {selectedSymbol ? (
          <span className="aq-context-chip">
            Watching <strong>{selectedSymbol}</strong>
            {chartRange ? ` · ${chartRange}` : ''}
          </span>
        ) : (
          <span className="aq-context-chip">General market research</span>
        )}
        <span className="aq-status-text">{statusText}</span>
      </div>

      {/* ── SAVED HISTORY PANEL ── */}
      {showHistory && (
        <div className="aq-history-drawer" role="region" aria-label="Conversation history">
          <div className="aq-history-header">
            <span>Recent Conversations</span>
            <button type="button" className="aq-link-btn" onClick={() => setShowHistory(false)}>
              Done
            </button>
          </div>
          {conversations.length === 0 ? (
            <div className="aq-empty-history">No saved conversations yet.</div>
          ) : (
            <ul className="aq-history-list">
              {conversations.map((conv) => (
                <li key={conv.id}>
                  <button
                    type="button"
                    className={`aq-history-item ${conv.id === activeConvId ? 'active' : ''}`}
                    onClick={() => loadConversation(conv.id)}
                  >
                    <span className="aq-history-title">
                      {conv.title || 'Untitled conversation'}
                    </span>
                    <span className="aq-history-meta">{conv.selected_symbol || 'General'}</span>
                  </button>
                  <button
                    type="button"
                    className="aq-delete-btn"
                    onClick={(e) => handleDeleteConversation(conv.id, e)}
                    aria-label={`Delete ${conv.title || 'conversation'}`}
                    title="Delete"
                  >
                    <Trash2 size={13} />
                  </button>
                </li>
              ))}
            </ul>
          )}
        </div>
      )}

      {/* ── SCROLLABLE MESSAGES AREA ── */}
      <div className="aq-messages" role="log" aria-live="polite">
        {messages.length === 0 ? (
          <div className="aq-welcome">
            <p className="aq-welcome-lead">
              {selectedSymbol
                ? `Ask for a plain-English takeaway, forecast check, or technical read on ${selectedSymbol}.`
                : 'Ask about NIFTY 50 stocks, indicators, or how QuantEdge signals work.'}
            </p>
            <div className="aq-starters" aria-label="Suggested starter prompts">
              {starterPrompts.map((q) => (
                <button
                  key={q}
                  type="button"
                  className="aq-starter-btn"
                  onClick={() => sendMessage(q)}
                  disabled={streaming}
                >
                  {q}
                </button>
              ))}
            </div>
          </div>
        ) : (
          messages.map((m) => (
            <article key={m.id} className={`aq-message aq-role-${m.role}`}>
              {m.role === 'user' ? (
                <div className="aq-user-bubble">{m.content}</div>
              ) : (
                <div className="aq-assistant-card">
                  <AssistantMessageView message={m} />

                  {/* Follow-up suggestions on latest reply */}
                  {!m.isStreaming &&
                    Array.isArray(m.structured_content?.follow_up_prompts) &&
                    m.structured_content.follow_up_prompts.length > 0 &&
                    messages[messages.length - 1]?.id === m.id && (
                      <div className="aq-followups" aria-label="Follow-up suggestions">
                        {m.structured_content.follow_up_prompts.map((fp) => (
                          <button
                            key={fp}
                            type="button"
                            className="aq-followup-btn"
                            onClick={() => sendMessage(fp)}
                            disabled={streaming}
                          >
                            {fp}
                          </button>
                        ))}
                      </div>
                    )}

                  {/* Copy + Helpful/Not Helpful */}
                  {!m.isStreaming && m.content && (
                    <div className="aq-message-actions">
                      <button
                        type="button"
                        className="aq-action-btn"
                        onClick={() => handleCopy(m.id, m.content)}
                        aria-label="Copy response"
                      >
                        {copiedId === m.id ? <Check size={12} /> : <Copy size={12} />}
                        <span>{copiedId === m.id ? 'Copied' : 'Copy'}</span>
                      </button>
                      <button
                        type="button"
                        className={`aq-action-btn ${feedbackMap[m.id] === 'helpful' ? 'active' : ''}`}
                        onClick={() => handleFeedback(m.id, 'helpful')}
                        aria-label="Mark response helpful"
                      >
                        <ThumbsUp size={12} />
                      </button>
                      <button
                        type="button"
                        className={`aq-action-btn ${feedbackMap[m.id] === 'not_helpful' ? 'active' : ''}`}
                        onClick={() => handleFeedback(m.id, 'not_helpful')}
                        aria-label="Mark response not helpful"
                      >
                        <ThumbsDown size={12} />
                      </button>
                    </div>
                  )}
                </div>
              )}
            </article>
          ))
        )}
        <div ref={endRef} />
      </div>

      {/* ── ERROR BANNER WITH RETRY ── */}
      {error && (
        <div className="aq-error-banner" role="alert">
          <AlertCircle size={15} />
          <span>{error}</span>
          {lastFailedPrompt && (
            <button
              type="button"
              className="aq-retry-btn"
              aria-label="Retry failed prompt"
              onClick={() => sendMessage(lastFailedPrompt)}
            >
              Retry
            </button>
          )}
        </div>
      )}

      {/* ── FIXED AUTO-GROWING COMPOSER ── */}
      <form
        className="aq-input-bar"
        onSubmit={(e) => {
          e.preventDefault()
          sendMessage()
        }}
      >
        <textarea
          ref={composerInputRef}
          className="aq-textarea"
          rows={1}
          placeholder="Ask about stocks, market trends or technical indicators..."
          value={input}
          onChange={handleInputChange}
          onKeyDown={handleKeyDown}
          aria-label="Ask QuantEdge message input"
          disabled={streaming}
        />
        {streaming ? (
          <button
            type="button"
            className="aq-send-btn aq-stop-btn"
            onClick={stopStreaming}
            aria-label="Stop response"
            title="Stop generation"
          >
            <Square size={14} />
          </button>
        ) : (
          <button
            type="submit"
            className="aq-send-btn"
            disabled={!input.trim()}
            aria-label="Send message"
            title="Send (Enter)"
          >
            <Send size={14} />
          </button>
        )}
      </form>

      <footer className="aq-disclaimer">
        Educational information only; not investment advice or a guaranteed outcome.
      </footer>
    </section>
  )
}
