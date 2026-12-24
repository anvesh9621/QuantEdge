/* Pure formatting, Markdown AST parsing, & hierarchical answer-presentation utilities */

const inrFormatter = new Intl.NumberFormat('en-IN', {
  minimumFractionDigits: 2,
  maximumFractionDigits: 2,
})

export function formatINR(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return '—'
  return `₹${inrFormatter.format(Number(value))}`
}

export function formatINRInText(text) {
  if (!text) return ''
  return text.replace(/₹\s*([0-9][0-9,]*)(?:\.([0-9]+))?/g, (_match, intPart, decPart) => {
    const cleanNum = Number(`${intPart.replace(/,/g, '')}${decPart ? `.${decPart}` : ''}`)
    if (Number.isNaN(cleanNum)) return _match
    return `₹${new Intl.NumberFormat('en-IN', {
      minimumFractionDigits: decPart ? Math.min(2, decPart.length) : 0,
      maximumFractionDigits: 2,
    }).format(cleanNum)}`
  })
}

export function stripRawMarkdown(text) {
  if (!text) return ''
  return text
    .replace(/\*\*(.*?)\*\*/g, '$1')
    .replace(/__(.*?)__/g, '$1')
    .replace(/\*([^*\n]+)\*/g, '$1')
    .replace(/`([^`\n]+)`/g, '$1')
    .replace(/\*\*/g, '')
    .replace(/^#{1,6}\s+/gm, '')
    .trim()
}

export function tokenizeInlineMarkdown(text) {
  if (!text) return []
  const normalized = formatINRInText(text)
  const tokens = []
  const tokenRe =
    /(\*\*[^*\n]+?\*\*|\*[^*\n]+?\*|`[^`\n]+?`|\[[^\]\n]+\]\(https?:\/\/[^\s)]+\))/g
  let lastIndex = 0
  let match

  while ((match = tokenRe.exec(normalized)) !== null) {
    if (match.index > lastIndex) {
      tokens.push({ type: 'text', value: normalized.slice(lastIndex, match.index).replace(/\*\*/g, '') })
    }
    const tok = match[0]
    if (tok.startsWith('**') && tok.endsWith('**')) {
      tokens.push({ type: 'bold', value: tok.slice(2, -2) })
    } else if (tok.startsWith('*') && tok.endsWith('*')) {
      tokens.push({ type: 'italic', value: tok.slice(1, -1) })
    } else if (tok.startsWith('`') && tok.endsWith('`')) {
      tokens.push({ type: 'code', value: tok.slice(1, -1) })
    } else if (tok.startsWith('[')) {
      const m = tok.match(/^\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)$/)
      if (m) {
        tokens.push({ type: 'link', label: m[1], href: m[2] })
      } else {
        tokens.push({ type: 'text', value: tok })
      }
    }
    lastIndex = match.index + tok.length
  }
  if (lastIndex < normalized.length) {
    tokens.push({ type: 'text', value: normalized.slice(lastIndex).replace(/\*\*/g, '') })
  }
  return tokens
}

export function parseMarkdownBlocks(text) {
  if (!text) return []
  const cleanLines = text.replace(/\r\n/g, '\n').split('\n')
  const blocks = []
  let i = 0

  while (i < cleanLines.length) {
    const line = cleanLines[i].trim()
    if (!line || /^-{3,}$/.test(line)) {
      i += 1
      continue
    }

    if (line.startsWith('|') && i + 1 < cleanLines.length && /^\|?[\s:|-]+\|/.test(cleanLines[i + 1].trim())) {
      const headers = line
        .split('|')
        .map((c) => c.trim())
        .filter(Boolean)
      i += 2
      const rows = []
      while (i < cleanLines.length && cleanLines[i].trim().startsWith('|')) {
        const cols = cleanLines[i]
          .trim()
          .split('|')
          .map((c) => c.trim())
          .filter(Boolean)
        if (cols.length > 0) rows.push(cols)
        i += 1
      }
      blocks.push({ type: 'table', headers, rows })
      continue
    }

    const headingMatch = line.match(/^#{1,6}\s+(.+)$/)
    if (headingMatch) {
      blocks.push({ type: 'heading', text: headingMatch[1].replace(/\*\*/g, '').trim() })
      i += 1
      continue
    }

    if (/^[-*•]\s+/.test(line)) {
      const items = []
      while (i < cleanLines.length && /^[-*•]\s+/.test(cleanLines[i].trim())) {
        items.push(cleanLines[i].trim().replace(/^[-*•]\s+/, ''))
        i += 1
      }
      blocks.push({ type: 'ul', items })
      continue
    }

    if (/^\d+\.\s+/.test(line)) {
      const items = []
      while (i < cleanLines.length && /^\d+\.\s+/.test(cleanLines[i].trim())) {
        items.push(cleanLines[i].trim().replace(/^\d+\.\s+/, ''))
        i += 1
      }
      blocks.push({ type: 'ol', items })
      continue
    }

    const paraLines = []
    while (
      i < cleanLines.length &&
      cleanLines[i].trim() !== '' &&
      !/^#{1,6}\s+/.test(cleanLines[i].trim()) &&
      !/^[-*•]\s+/.test(cleanLines[i].trim()) &&
      !/^\d+\.\s+/.test(cleanLines[i].trim()) &&
      !/^-{3,}$/.test(cleanLines[i].trim())
    ) {
      paraLines.push(cleanLines[i].trim())
      i += 1
    }
    if (paraLines.length > 0) {
      blocks.push({ type: 'p', text: paraLines.join(' ') })
    }
  }
  return blocks
}

function getToneFromValue(val) {
  if (!val) return 'neutral'
  const str = String(val).toUpperCase()
  if (str.includes('BUY') || str.includes('+') || str.includes('BULLISH')) return 'positive'
  if (str.includes('SELL') || /-\d/.test(str) || str.includes('BEARISH')) return 'negative'
  if (str.includes('HOLD') || str.includes('STALE') || str.includes('NEUTRAL')) return 'warning'
  return 'neutral'
}

function buildCompactMetrics(keyFacts, comparisonRows) {
  const seenLabels = new Set()
  const metrics = []

  const singleRow = Array.isArray(comparisonRows) && comparisonRows.length === 1 ? comparisonRows[0] : null
  if (singleRow) {
    const candidates = [
      { label: 'Current Price', value: singleRow.current_price != null ? formatINR(singleRow.current_price) : null },
      { label: 'QuantEdge Signal', value: singleRow.decision || null },
      { label: 'Predicted Price', value: singleRow.predicted_price != null ? formatINR(singleRow.predicted_price) : null },
      {
        label: 'Predicted Return',
        value:
          singleRow.predicted_return_pct != null
            ? `${singleRow.predicted_return_pct >= 0 ? '+' : ''}${Number(singleRow.predicted_return_pct).toFixed(2)}%`
            : null,
      },
      { label: 'RSI (14)', value: singleRow.rsi_14 != null ? Number(singleRow.rsi_14).toFixed(1) : null },
      { label: 'SMA (20)', value: singleRow.sma_20 != null ? formatINR(singleRow.sma_20) : null },
    ]
    for (const c of candidates) {
      if (c.value && !seenLabels.has(c.label)) {
        seenLabels.add(c.label)
        metrics.push({ ...c, tone: getToneFromValue(c.value), isStale: Boolean(singleRow.is_stale) })
      }
    }
  }

  for (const fact of keyFacts || []) {
    if (!fact || !fact.label || !fact.value) continue
    if (fact.label.includes('Price')) {
      const lbl = `${fact.symbol || ''} Price`.trim()
      if (!seenLabels.has(lbl)) {
        seenLabels.add(lbl)
        metrics.push({
          label: lbl,
          value: formatINRInText(fact.value),
          timestamp: fact.timestamp,
          isStale: Boolean(fact.is_stale),
          tone: getToneFromValue(fact.value),
        })
      }
    } else if (fact.label.includes('Signal')) {
      const mDec = fact.value.match(/^(BUY|SELL|HOLD)/)
      if (mDec && !seenLabels.has('QuantEdge Signal')) {
        seenLabels.add('QuantEdge Signal')
        metrics.push({
          label: 'QuantEdge Signal',
          value: mDec[1],
          timestamp: fact.timestamp,
          isStale: Boolean(fact.is_stale),
          tone: getToneFromValue(mDec[1]),
        })
      }
      const mTarget = fact.value.match(/Target\s*(₹[0-9,.]+)\s*\(([+-]?[0-9.]+%)\)/)
      if (mTarget && !seenLabels.has('Next-Day Forecast')) {
        seenLabels.add('Next-Day Forecast')
        metrics.push({
          label: 'Next-Day Forecast',
          value: `${formatINRInText(mTarget[1])} (${mTarget[2]})`,
          timestamp: fact.timestamp,
          isStale: Boolean(fact.is_stale),
          tone: getToneFromValue(mTarget[2]),
        })
      }
    } else if (fact.label.includes('Indicators')) {
      const mRsi = fact.value.match(/RSI\s*([0-9.]+)/)
      const mSma = fact.value.match(/SMA20\s*(₹[0-9,.]+)/)
      if (mRsi && !seenLabels.has('RSI (14)')) {
        seenLabels.add('RSI (14)')
        const rNum = Number(mRsi[1])
        metrics.push({
          label: 'RSI (14)',
          value: mRsi[1],
          isStale: Boolean(fact.is_stale),
          tone: rNum <= 30 ? 'negative' : rNum >= 70 ? 'warning' : 'neutral',
        })
      }
      if (mSma && !seenLabels.has('SMA (20)')) {
        seenLabels.add('SMA (20)')
        metrics.push({
          label: 'SMA (20)',
          value: formatINRInText(mSma[1]),
          isStale: Boolean(fact.is_stale),
          tone: 'neutral',
        })
      }
    } else if (!seenLabels.has(fact.label) && metrics.length < 6) {
      seenLabels.add(fact.label)
      metrics.push({
        label: fact.label,
        value: formatINRInText(fact.value),
        timestamp: fact.timestamp,
        isStale: Boolean(fact.is_stale),
        tone: getToneFromValue(fact.value),
      })
    }
  }

  return metrics.slice(0, 6)
}

function splitSentences(text, maxCount = 3) {
  const clean = stripRawMarkdown(text).replace(/\s+/g, ' ').trim()
  if (!clean) return ''
  const parts = clean.match(/[^.!?]+[.!?]+/g) || [clean]
  return formatINRInText(parts.slice(0, maxCount).join(' ').trim())
}

const CONCISE_INTENTS = new Set([
  'general_education',
  'technical_analysis_concept',
  'fundamental_concept',
  'platform_help',
])

export function presentAssistantMessage(message) {
  const sc = message?.structured_content || {}
  const intent = sc.intent || ''
  const rawText = message?.content || ''
  const sections = Array.isArray(sc.sections) ? sc.sections : []
  const keyFacts = Array.isArray(sc.key_facts) ? sc.key_facts : []
  const comparisonRows = Array.isArray(sc.comparison_rows) ? sc.comparison_rows : []
  const analysisSteps = Array.isArray(sc.analysis_steps) ? sc.analysis_steps : []
  const warnings = Array.isArray(sc.warnings) ? sc.warnings : []
  const sources = Array.isArray(message?.sources) ? message.sources : []

  const metrics = buildCompactMetrics(keyFacts, comparisonRows)
  const isConciseEducational =
    CONCISE_INTENTS.has(intent) && metrics.length === 0 && comparisonRows.length < 2

  if (isConciseEducational) {
    return {
      mode: 'concise',
      bodyText: rawText,
      metrics: [],
      comparisonRows: [],
      takeaway: '',
      meaningItems: [],
      riskItems: warnings.filter((w) => w.toLowerCase().includes('policy')),
      detailSections: sections,
      analysisSteps,
      sources,
      freshnessTimestamp: null,
      isStale: false,
      staleWarnings: [],
    }
  }

  let takeaway = ''
  const meaningItems = []
  const riskItems = []
  const detailSections = []

  for (const sec of sections) {
    const h = (sec.heading || '').toLowerCase()
    const content = (sec.content || '').trim()
    if (!content) continue

    if (/(overall|takeaway|summary|conclusion|answer)/.test(h) && !takeaway) {
      takeaway = splitSentences(content, 3)
    } else if (/(interpretation|meaning|explanation|what this means)/.test(h)) {
      const bullets = content
        .split('\n')
        .map((l) => l.trim().replace(/^[-*•]\s+/, ''))
        .filter((l) => l.length > 0 && !/^(risk|uncertainty|limitation)/i.test(l))
      for (const b of bullets) {
        if (/(risk|does not guarantee|uncertainty|caution|prolonged|not a calibrated|limit)/i.test(b)) {
          if (riskItems.length < 4) riskItems.push(b)
        } else if (meaningItems.length < 4) {
          meaningItems.push(b)
        }
      }
      if (!takeaway && meaningItems.length > 0) {
        takeaway = splitSentences(meaningItems.slice(0, 2).join(' '), 2)
      }
    } else if (/(risk|uncertainty|limitation|caution|warning|conflict)/.test(h)) {
      const bullets = content
        .split('\n')
        .map((l) => l.trim().replace(/^[-*•]\s+/, ''))
        .filter((l) => l.length > 0 && !/not\s+implemented/i.test(l))
      for (const b of bullets.slice(0, 3)) {
        if (riskItems.length < 4) riskItems.push(b)
      }
    } else {
      detailSections.push(sec)
    }
  }

  if (!takeaway) {
    const paragraphs = rawText
      .split(/\n{2,}/)
      .map((p) => stripRawMarkdown(p))
      .filter(
        (p) =>
          p.length > 20 &&
          !/^(here is the quantedge|here is a side-by-side|\d+\.\s+|verified market|technical indicators)/i.test(p)
      )
    if (paragraphs[0]) {
      takeaway = splitSentences(paragraphs[0], 3)
    } else if (metrics.length > 0) {
      const priceM = metrics.find((m) => m.label.includes('Price'))
      const sigM = metrics.find((m) => m.label === 'QuantEdge Signal')
      const predM = metrics.find((m) => m.label === 'Next-Day Forecast' || m.label === 'Predicted Price')
      const rsiM = metrics.find((m) => m.label === 'RSI (14)')
      const parts = []
      if (sigM && priceM) parts.push(`Currently trading at ${priceM.value} with a QuantEdge ${sigM.value} signal.`)
      else if (priceM) parts.push(`Latest recorded price is ${priceM.value}.`)
      if (predM) parts.push(`Next-day forecast stands at ${predM.value}.`)
      if (rsiM) parts.push(`RSI (14) is ${rsiM.value}.`)
      takeaway = parts.join(' ')
    }
    if (!takeaway) {
      takeaway = splitSentences(rawText, 3)
    }
  }

  if (meaningItems.length === 0 && rawText) {
    const lines = rawText
      .split('\n')
      .map((l) => l.trim())
      .filter((l) => /^[-*•]\s+/.test(l))
      .map((l) => l.replace(/^[-*•]\s+/, ''))
      .filter((l) => !/(rsi_14|confidence_score|not a calibrated|timestamp)/i.test(l))
    for (const ln of lines.slice(0, 3)) {
      if (!takeaway.includes(stripRawMarkdown(ln))) {
        meaningItems.push(ln)
      }
    }
  }

  const staleWarnings = []
  for (const w of warnings) {
    if (/(stale|behind expected trading|unavailable|policy guardrail)/i.test(w)) {
      staleWarnings.push(w)
      if (!riskItems.some((r) => stripRawMarkdown(r) === w)) {
        riskItems.push(w)
      }
    }
  }

  const firstTs = (keyFacts.find((f) => f?.timestamp) || {}).timestamp || null
  const isStale = keyFacts.some((f) => Boolean(f?.is_stale)) || comparisonRows.some((r) => Boolean(r?.is_stale))
  const hasRichDetails = detailSections.length > 0 || (sections.length === 0 && rawText.length > 280)

  return {
    mode: metrics.length > 0 || comparisonRows.length >= 2 || sections.length >= 2 ? 'structured' : 'concise',
    bodyText: rawText,
    takeaway,
    metrics,
    comparisonRows,
    meaningItems: meaningItems.slice(0, 4),
    riskItems: riskItems.slice(0, 4),
    detailSections:
      detailSections.length > 0
        ? detailSections
        : hasRichDetails
        ? [{ heading: 'Full Research Breakdown', content: rawText }]
        : [],
    analysisSteps,
    sources,
    freshnessTimestamp: firstTs,
    isStale,
    staleWarnings,
  }
}
