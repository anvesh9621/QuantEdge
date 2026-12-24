import { useEffect, useRef, useState } from 'react'
import {
  AlertCircle,
  AlertTriangle,
  BookOpen,
  Check,
  Copy,
  Database,
  ExternalLink,
  History,
  MessageSquarePlus,
  Send,
  Sparkles,
  Square,
  ThumbsDown,
  ThumbsUp,
  Trash2,
  X,
} from 'lucide-react'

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
  'What is RSI and how do traders interpret it?',
  'Explain fundamental vs technical analysis.',
  'How does QuantEdge generate BUY, SELL, or HOLD signals?',
]

function buildStockStarters(symbol) {
  if (!symbol) return GENERAL_STARTERS
  const compareTarget = symbol === 'TCS' ? 'INFY' : 'TCS'
  return [
    `Analyze ${symbol} using its current data and signal.`,
    `Why is ${symbol} showing its current QuantEdge prediction?`,
    `What do ${symbol}'s technical indicators and key stats show?`,
    `Compare ${symbol} and ${compareTarget} over 1Y.`,
  ]
}

function renderFormattedText(text) {
  if (!text) return null
  return text.split(/\n{2,}/).map((block, bIdx) => {
    const lines = block.split('\n').filter((line) => line.trim().length > 0)
    const isList = lines.length > 0 && lines.every((l) => /^[-*•]\s+/.test(l.trim()))
    if (isList) {
      return (
        <ul key={bIdx} className="aq-msg-list">
          {lines.map((line, lIdx) => (
            <li key={lIdx}>{line.trim().replace(/^[-*•]\s+/, '')}</li>
          ))}
        </ul>
      )
    }
    return (
      <p key={bIdx} className="aq-msg-paragraph">
        {lines.join(' ')}
      </p>
    )
  })
}

export default function AskQuantEdgePanel({
  selectedSymbol,
  chartRange,
  chartType,
  mode = 'page', // 'page' | 'drawer'
  onClose,
}) {
  const [sessionId] = useState(() => getOrCreateSessionId())
  const [health, setHealth] = useState(null)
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

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, streaming])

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
  }, [sessionId])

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
      // ignore background refresh error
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
  }

  const stopStreaming = () => {
    if (abortRef.current) {
      abortRef.current.abort()
      abortRef.current = null
    }
    setStreaming(false)
  }

  const sendMessage = async (promptText) => {
    const trimmed = (promptText ?? input).trim()
    if (!trimmed || streaming) return

    setError(null)
    setLastFailedPrompt(null)
    setInput('')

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
            page: mode === 'page' && !selectedSymbol ? 'assistant' : 'stock_detail',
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

  const handlePanelKeyDown = (e) => {
    if (e.key === 'Escape') {
      if (showHistory) {
        setShowHistory(false)
      } else if (onClose) {
        onClose()
      }
    }
  }

  const suggestedPrompts =
    mode === 'drawer' || selectedSymbol ? buildStockStarters(selectedSymbol) : GENERAL_STARTERS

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

  const statusLabel =
    health?.status === 'configured'
      ? `AI Ready (${health.model})`
      : health?.status === 'unconfigured'
      ? 'API Key Not Set'
      : health?.status === 'unreachable'
      ? 'Service Unavailable'
      : 'Checking Service...'

  const statusDotColor =
    health?.status === 'configured'
      ? 'var(--color-up)'
      : health?.status === 'unconfigured'
      ? 'var(--color-hold)'
      : 'var(--text-muted)'

  return (
    <section
      className={`aq-container ${mode === 'drawer' ? 'aq-drawer-mode' : 'aq-page-mode'}`}
      aria-label="Ask QuantEdge Assistant"
      onKeyDown={handlePanelKeyDown}
    >
      <div className="sr-only" role="status" aria-live="polite">
        {srAnnouncement}
      </div>
      <header className="aq-header">
        <div className="aq-title-group">
          <div className="aq-icon-badge" aria-hidden="true">
            <Sparkles size={18} />
          </div>
          <div>
            <h2 className="aq-title">Ask QuantEdge</h2>
            <div className="aq-subtitle">AI market research assistant</div>
          </div>
        </div>

        <div className="aq-header-actions">
          <span className="aq-status-pill" title={health?.detail || statusLabel}>
            <span className="aq-status-dot" style={{ background: statusDotColor }} />
            <span>{statusLabel}</span>
          </span>
          <button
            type="button"
            className="toolbar-btn aq-icon-btn"
            onClick={() => setShowHistory((v) => !v)}
            aria-label="Toggle conversation history"
            title="Conversation history"
          >
            <History size={15} />
          </button>
          <button
            type="button"
            className="toolbar-btn aq-icon-btn"
            onClick={startNewChat}
            aria-label="New conversation"
            title="New chat"
          >
            <MessageSquarePlus size={15} />
          </button>
          {onClose && (
            <button
              type="button"
              className="toolbar-btn aq-icon-btn"
              onClick={onClose}
              aria-label="Close Ask QuantEdge"
              title="Close"
            >
              <X size={15} />
            </button>
          )}
        </div>
      </header>

      <div className="aq-context-strip">
        {selectedSymbol ? (
          <span className="aq-context-chip">
            Context: <strong>{selectedSymbol}</strong>
            {chartRange ? ` · ${chartRange}` : ''}
            {chartType ? ` · ${chartType}` : ''}
          </span>
        ) : (
          <span className="aq-context-chip">General market mode</span>
        )}
        <span className="aq-phase-note">
          Hybrid RAG + live QuantEdge tools active
        </span>
      </div>

      {messages.length > 0 && selectedSymbol && (
        <div className="aq-context-suggestions" aria-label={`Quick prompts for ${selectedSymbol}`}>
          {suggestedPrompts.slice(0, 2).map((q) => (
            <button
              key={q}
              type="button"
              className="aq-followup-btn"
              onClick={() => sendMessage(q)}
              disabled={streaming}
            >
              {q}
            </button>
          ))}
        </div>
      )}

      {showHistory && (
        <div className="aq-history-drawer" role="region" aria-label="Conversation history">
          <div className="aq-history-header">
            <span>Recent Conversations</span>
            <button type="button" className="aq-link-btn" onClick={() => setShowHistory(false)}>
              Close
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
                    <span className="aq-history-meta">
                      {conv.selected_symbol || 'General'}
                    </span>
                  </button>
                  <button
                    type="button"
                    className="aq-delete-btn"
                    onClick={(e) => handleDeleteConversation(conv.id, e)}
                    aria-label={`Delete ${conv.title || 'conversation'}`}
                  >
                    <Trash2 size={14} />
                  </button>
                </li>
              ))}
            </ul>
          )}
        </div>
      )}

      <div className="aq-messages" role="log" aria-live="polite">
        {messages.length === 0 ? (
          <div className="aq-welcome">
            <p className="aq-welcome-lead">
              Ask about market concepts, technical indicators, or how quantitative trading works.
            </p>
            <div className="aq-starters">
              {suggestedPrompts.map((q) => (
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
              <div className="aq-message-role">
                {m.role === 'user' ? 'You' : 'Ask QuantEdge'}
                {m.model_name && <span className="aq-model-tag">{m.model_name}</span>}
              </div>
              <div className="aq-message-body">
                {!m.isStreaming &&
                m.role === 'assistant' &&
                Array.isArray(m.structured_content?.sections) &&
                m.structured_content.sections.length >= 2 ? (
                  <div className="aq-sections" aria-label="Structured analysis sections">
                    {m.structured_content.sections.map((sec, secIdx) => (
                      <div key={secIdx} className="aq-section-card">
                        <h4 className="aq-section-heading">{sec.heading}</h4>
                        <div className="aq-section-body">{renderFormattedText(sec.content)}</div>
                      </div>
                    ))}
                  </div>
                ) : m.content ? (
                  renderFormattedText(m.content)
                ) : (
                  <span className="aq-typing">
                    {m.structured_content?.tool_traces?.length > 0
                      ? 'Synthesizing live QuantEdge data...'
                      : 'Thinking...'}
                  </span>
                )}
              </div>
              {m.role === 'assistant' &&
                Array.isArray(m.structured_content?.key_facts) &&
                m.structured_content.key_facts.length > 0 && (
                  <div className="aq-facts-grid" aria-label="Verified backend facts">
                    {m.structured_content.key_facts.map((fact, fIdx) => (
                      <div key={fIdx} className={`aq-fact-card ${fact.is_stale ? 'stale' : ''}`}>
                        <div className="aq-fact-label">
                          <span>{fact.label}</span>
                          {fact.is_stale && (
                            <span className="aq-stale-tag">
                              <AlertTriangle size={10} /> STALE
                            </span>
                          )}
                        </div>
                        <div className="aq-fact-value">{fact.value}</div>
                        {fact.timestamp && (
                          <div className="aq-fact-ts">{fact.timestamp}</div>
                        )}
                      </div>
                    ))}
                  </div>
                )}
              {m.role === 'assistant' &&
                Array.isArray(m.structured_content?.comparison_rows) &&
                m.structured_content.comparison_rows.length >= 2 && (
                  <div className="aq-compare-wrap" aria-label="Stock comparison summary">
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
                        {m.structured_content.comparison_rows.map((row) => (
                          <tr key={row.symbol}>
                            <td>
                              <strong>{row.symbol}</strong>
                              {row.is_stale && <span className="aq-stale-mini">stale</span>}
                            </td>
                            <td>{row.current_price != null ? `₹${row.current_price.toFixed(2)}` : '—'}</td>
                            <td>
                              {row.period_return_pct != null
                                ? `${row.period_return_pct >= 0 ? '+' : ''}${row.period_return_pct.toFixed(2)}%`
                                : '—'}
                            </td>
                            <td>{row.decision || '—'}</td>
                            <td>{row.rsi_14 != null ? row.rsi_14.toFixed(1) : '—'}</td>
                            <td>{row.pe_ratio != null ? row.pe_ratio.toFixed(1) : '—'}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              {m.role === 'assistant' &&
                Array.isArray(m.structured_content?.analysis_steps) &&
                m.structured_content.analysis_steps.length > 0 && (
                  <div className="aq-tools-row" aria-label="Analysis steps performed">
                    <span className="aq-sources-label">
                      <Database size={12} />
                      <span>Steps:</span>
                    </span>
                    {m.structured_content.analysis_steps.map((stepText, sIdx) => (
                      <span key={sIdx} className="aq-source-chip">
                        {stepText}
                      </span>
                    ))}
                  </div>
                )}
              {m.role === 'assistant' &&
                Array.isArray(m.structured_content?.follow_up_prompts) &&
                m.structured_content.follow_up_prompts.length > 0 &&
                !m.isStreaming &&
                messages[messages.length - 1]?.id === m.id && (
                  <div className="aq-followups" aria-label="Suggested follow-ups">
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
              {m.role === 'assistant' &&
                Array.isArray(m.structured_content?.warnings) &&
                m.structured_content.warnings.length > 0 && (
                  <div className="aq-warnings-box">
                    {m.structured_content.warnings.map((w, wIdx) => (
                      <div key={wIdx} className="aq-warning-line">
                        <AlertTriangle size={12} />
                        <span>{w}</span>
                      </div>
                    ))}
                  </div>
                )}
              {m.role === 'assistant' && Array.isArray(m.sources) && m.sources.length > 0 && (
                <div className="aq-sources-row" aria-label="Knowledge sources">
                  <span className="aq-sources-label">
                    <BookOpen size={12} />
                    <span>Sources:</span>
                  </span>
                  {m.sources.map((src, sIdx) =>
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
                        <ExternalLink size={11} />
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
              {m.role === 'assistant' && !m.isStreaming && m.content && (
                <div className="aq-message-actions">
                  <button
                    type="button"
                    className="aq-action-btn"
                    onClick={() => handleCopy(m.id, m.content)}
                    aria-label="Copy response"
                  >
                    {copiedId === m.id ? <Check size={13} /> : <Copy size={13} />}
                    <span>{copiedId === m.id ? 'Copied' : 'Copy'}</span>
                  </button>
                  <button
                    type="button"
                    className={`aq-action-btn ${feedbackMap[m.id] === 'helpful' ? 'active' : ''}`}
                    onClick={() => handleFeedback(m.id, 'helpful')}
                    aria-label="Mark response helpful"
                  >
                    <ThumbsUp size={13} />
                  </button>
                  <button
                    type="button"
                    className={`aq-action-btn ${feedbackMap[m.id] === 'not_helpful' ? 'active' : ''}`}
                    onClick={() => handleFeedback(m.id, 'not_helpful')}
                    aria-label="Mark response not helpful"
                  >
                    <ThumbsDown size={13} />
                  </button>
                </div>
              )}
            </article>
          ))
        )}
        <div ref={endRef} />
      </div>

      {error && (
        <div className="aq-error-banner" role="alert">
          <AlertCircle size={16} />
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

      <form
        className="aq-input-bar"
        onSubmit={(e) => {
          e.preventDefault()
          sendMessage()
        }}
      >
        <textarea
          className="aq-textarea"
          rows={2}
          placeholder="Ask a stock-market or indicator question..."
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={handleKeyDown}
          aria-label="Message Ask QuantEdge"
          disabled={streaming}
        />
        {streaming ? (
          <button
            type="button"
            className="aq-send-btn aq-stop-btn"
            onClick={stopStreaming}
            aria-label="Stop response"
          >
            <Square size={15} />
          </button>
        ) : (
          <button
            type="submit"
            className="aq-send-btn"
            disabled={!input.trim()}
            aria-label="Send message"
          >
            <Send size={15} />
          </button>
        )}
      </form>

      <footer className="aq-disclaimer">
        Educational information only; not investment advice or a guaranteed outcome.
      </footer>
    </section>
  )
}
