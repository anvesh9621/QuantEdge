import {
  parseMarkdownBlocks,
  stripRawMarkdown,
  tokenizeInlineMarkdown,
} from '../utils/assistantPresentation'

export function InlineMarkdown({ text }) {
  const tokens = tokenizeInlineMarkdown(text)
  return tokens.map((tok, idx) => {
    if (tok.type === 'bold') return <strong key={idx}>{tok.value}</strong>
    if (tok.type === 'italic') return <em key={idx}>{tok.value}</em>
    if (tok.type === 'code') {
      return (
        <code key={idx} className="aq-inline-code">
          {tok.value}
        </code>
      )
    }
    if (tok.type === 'link') {
      return (
        <a
          key={idx}
          href={tok.href}
          target="_blank"
          rel="noopener noreferrer"
          className="aq-inline-link"
        >
          {tok.label}
        </a>
      )
    }
    return tok.value
  })
}

export default function MarkdownContent({ text }) {
  const blocks = parseMarkdownBlocks(text)
  if (blocks.length === 0) return null

  return (
    <div className="aq-md-root">
      {blocks.map((blk, idx) => {
        if (blk.type === 'heading') {
          return (
            <h5 key={idx} className="aq-md-heading">
              <InlineMarkdown text={blk.text} />
            </h5>
          )
        }
        if (blk.type === 'ul') {
          return (
            <ul key={idx} className="aq-md-list">
              {blk.items.map((item, k) => (
                <li key={k}>
                  <InlineMarkdown text={item} />
                </li>
              ))}
            </ul>
          )
        }
        if (blk.type === 'ol') {
          return (
            <ol key={idx} className="aq-md-olist">
              {blk.items.map((item, k) => (
                <li key={k}>
                  <InlineMarkdown text={item} />
                </li>
              ))}
            </ol>
          )
        }
        if (blk.type === 'table') {
          return (
            <div key={idx} className="aq-compare-wrap">
              <table className="aq-compare-table">
                <thead>
                  <tr>
                    {blk.headers.map((h, hi) => (
                      <th key={hi}>{stripRawMarkdown(h)}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {blk.rows.map((r, ri) => (
                    <tr key={ri}>
                      {r.map((cell, ci) => (
                        <td key={ci}>
                          <InlineMarkdown text={cell} />
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )
        }
        return (
          <p key={idx} className="aq-md-p">
            <InlineMarkdown text={blk.text} />
          </p>
        )
      })}
    </div>
  )
}
