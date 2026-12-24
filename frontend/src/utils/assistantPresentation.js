/* Pure formatting, Markdown AST parsing, & context-sensitive hierarchical presentation */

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

function splitSentences(text, maxCount = 3) {
  const clean = stripRawMarkdown(text).replace(/\s+/g, ' ').trim()
  if (!clean) return ''
  const parts = clean.match(/[^.!?]+[.!?]+/g) || [clean]
  return formatINRInText(parts.slice(0, maxCount).join(' ').trim())
}

function extractCompactFacts(keyFacts, comparisonRows, rawText) {
  const seenLabels = new Set()
  const metrics = []
  let officialSignal = null
  let marketStatus = null
  let priceMetric = null

  const singleRow = Array.isArray(comparisonRows) && comparisonRows.length === 1 ? comparisonRows[0] : null
  if (singleRow) {
    if (singleRow.decision) officialSignal = singleRow.decision
    const candidates = [
      { label: 'Current Price', value: singleRow.current_price != null ? formatINR(singleRow.current_price) : null },
      {
        label: 'Predicted Target',
        value: singleRow.predicted_price != null ? formatINR(singleRow.predicted_price) : null,
      },
      {
        label: 'Expected Move',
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
        const entry = { ...c, tone: getToneFromValue(c.value), isStale: Boolean(singleRow.is_stale) }
        metrics.push(entry)
        if (c.label === 'Current Price') priceMetric = entry
      }
    }
  }

  for (const fact of keyFacts || []) {
    if (!fact || !fact.label || !fact.value) continue
    if (fact.label.includes('Price')) {
      const mStatus = fact.label.match(/\(([^)]+)\)/)
      if (mStatus) marketStatus = mStatus[1]
      const lbl = 'Current Price'
      if (!seenLabels.has(lbl)) {
        seenLabels.add(lbl)
        const entry = {
          label: lbl,
          value: formatINRInText(fact.value),
          timestamp: fact.timestamp,
          isStale: Boolean(fact.is_stale),
          tone: getToneFromValue(fact.value),
        }
        metrics.push(entry)
        priceMetric = entry
      }
    } else if (fact.label.includes('Signal')) {
      const mDec = fact.value.match(/^(BUY|SELL|HOLD)/)
      if (mDec) officialSignal = mDec[1]
      const mTarget = fact.value.match(/Target\s*(₹[0-9,.]+)\s*\(([+-]?[0-9.]+%)\)/)
      if (mTarget && !seenLabels.has('Predicted Target')) {
        seenLabels.add('Predicted Target')
        metrics.push({
          label: 'Predicted Target',
          value: `${formatINRInText(mTarget[1])} (${mTarget[2]})`,
          timestamp: fact.timestamp,
          isStale: Boolean(fact.is_stale),
          tone: getToneFromValue(mTarget[2]),
        })
      }
      const mScore = fact.value.match(/Score\s*([0-9.]+%)/)
      if (mScore && !seenLabels.has('Signal Score')) {
        seenLabels.add('Signal Score')
        metrics.push({
          label: 'Signal Score',
          value: mScore[1],
          timestamp: fact.timestamp,
          isStale: Boolean(fact.is_stale),
          tone: 'neutral',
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
    } else if (!seenLabels.has(fact.label) && metrics.length < 5) {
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

  // Fallback signal extraction if structured text mentions official decision without key_fact
  if (!officialSignal && rawText) {
    const m = rawText.match(/\bQuantEdge\b[^.!?\n]{0,40}\b(BUY|SELL|HOLD)\b/i)
    if (m) officialSignal = m[1].toUpperCase()
  }

  return {
    metrics: metrics.slice(0, 5),
    officialSignal,
    marketStatus,
    priceMetric,
  }
}

const EDUCATIONAL_INTENTS = new Set([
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

  const { metrics, officialSignal, marketStatus, priceMetric } = extractCompactFacts(
    keyFacts,
    comparisonRows,
    rawText
  )

  // Material warnings: always keep stale data, missing fields, outages, or policy notices visible
  const criticalWarnings = []
  for (const w of warnings) {
    if (/(stale|behind expected trading|unavailable|missing|failed|outage|policy guardrail)/i.test(w)) {
      if (!criticalWarnings.includes(w)) criticalWarnings.push(w)
    }
  }

  const firstTs = (keyFacts.find((f) => f?.timestamp) || {}).timestamp || null
  const isStale =
    keyFacts.some((f) => Boolean(f?.is_stale)) ||
    comparisonRows.some((r) => Boolean(r?.is_stale))

  // Layout 1: Educational / Concept answer (simple explanation + example, no dashboard bloat)
  if (EDUCATIONAL_INTENTS.has(intent) && metrics.length === 0 && comparisonRows.length < 2) {
    let exampleText = ''
    const exMatch = rawText.match(/(?:^|\n)\s*(?:\*\*Example:?\*\*|Example:|For example[:,]?)\s*([^\n]+(?:\n(?![#*-\d]).+)*)/i)
    if (exMatch) {
      exampleText = stripRawMarkdown(exMatch[1]).trim()
    }
    return {
      layout: 'education',
      bodyText: rawText,
      exampleText,
      officialSignal: null,
      marketStatus: null,
      takeaway: '',
      metrics: [],
      comparisonRows: [],
      meaningItems: [],
      riskItems: [],
      criticalWarnings,
      detailSections: [],
      analysisSteps,
      sources,
      freshnessTimestamp: firstTs,
      isStale,
    }
  }

  // Layout 2: Stock Snapshot (clean price + market status card + 1-2 line takeaway)
  if (intent === 'stock_snapshot' && comparisonRows.length < 2) {
    const takeaway = splitSentences(rawText, 2)
    const detailSections =
      rawText.length > 260 ? [{ heading: 'Full Market Snapshot Details', content: rawText }] : []
    return {
      layout: 'snapshot',
      bodyText: rawText,
      officialSignal,
      marketStatus: marketStatus || 'market status unverified',
      priceMetric,
      takeaway,
      metrics: metrics.slice(0, 4),
      comparisonRows: [],
      meaningItems: [],
      riskItems: [],
      criticalWarnings,
      detailSections,
      analysisSteps,
      sources,
      freshnessTimestamp: firstTs,
      isStale,
    }
  }

  // Classify parsed sections into Conclusion/Takeaway, What This Means, Risks (collapsible), Detailed (collapsible)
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
        } else if (meaningItems.length < 3) {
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
      for (const b of bullets.slice(0, 4)) {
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
      const priceM = metrics.find((m) => m.label === 'Current Price')
      const predM = metrics.find((m) => m.label === 'Predicted Target')
      const rsiM = metrics.find((m) => m.label === 'RSI (14)')
      const parts = []
      if (officialSignal && priceM) parts.push(`Trading near ${priceM.value} with an official QuantEdge ${officialSignal} signal.`)
      else if (priceM) parts.push(`Latest recorded price is ${priceM.value}.`)
      if (predM) parts.push(`Next-day forecast is ${predM.value}.`)
      if (rsiM) parts.push(`RSI (14) stands at ${rsiM.value}.`)
      takeaway = parts.join(' ')
    }
    if (!takeaway) takeaway = splitSentences(rawText, 3)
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

  // Fallback detailed breakdown when raw response had long prose without section splits
  const resolvedDetails =
    detailSections.length > 0
      ? detailSections
      : rawText.length > 260
      ? [{ heading: 'Full Research Breakdown', content: rawText }]
      : []

  // Layout 3: Stock Comparison
  if (intent === 'stock_comparison' || comparisonRows.length >= 2) {
    const missingNotes = comparisonRows
      .filter((r) => Array.isArray(r.missing_fields) && r.missing_fields.length > 0)
      .map((r) => `${r.symbol} missing: ${r.missing_fields.join(', ')}`)
    for (const mn of missingNotes) {
      if (!criticalWarnings.includes(mn)) criticalWarnings.push(mn)
    }
    return {
      layout: 'comparison',
      bodyText: rawText,
      officialSignal: null,
      marketStatus: null,
      takeaway,
      metrics: [],
      comparisonRows,
      meaningItems: meaningItems.slice(0, 3),
      riskItems,
      criticalWarnings,
      detailSections: resolvedDetails,
      analysisSteps,
      sources,
      freshnessTimestamp: firstTs,
      isStale,
    }
  }

  // Layout 4: Prediction Explanation
  if (intent === 'prediction_explanation') {
    return {
      layout: 'prediction',
      bodyText: rawText,
      officialSignal,
      marketStatus,
      takeaway,
      metrics: metrics.slice(0, 5),
      comparisonRows: [],
      meaningItems: meaningItems.slice(0, 3),
      riskItems,
      criticalWarnings,
      detailSections: resolvedDetails,
      analysisSteps,
      sources,
      freshnessTimestamp: firstTs,
      isStale,
    }
  }

  // Layout 5: Complex Stock / Indicator / Multi-stock Analysis
  return {
    layout: 'complex',
    bodyText: rawText,
    officialSignal,
    marketStatus,
    takeaway,
    metrics: metrics.slice(0, 5),
    comparisonRows: [],
    meaningItems: meaningItems.slice(0, 3),
    riskItems,
    criticalWarnings,
    detailSections: resolvedDetails,
    analysisSteps,
    sources,
    freshnessTimestamp: firstTs,
    isStale,
  }
}
