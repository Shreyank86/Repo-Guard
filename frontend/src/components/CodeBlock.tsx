import { useState } from 'react'
import { Check, Copy } from 'lucide-react'

const PY_KW = /\b(def|async|await|return|if|elif|else|for|while|in|not|and|or|is|None|True|False|class|import|from|as|try|except|finally|with|raise|yield|pass|break|continue|lambda|assert|global|nonlocal)\b/

function highlightLine(line: string): React.ReactNode {
  if (/^\s*#/.test(line)) {
    return <span className="syn-com">{line}</span>
  }
  const tokens: React.ReactNode[] = []
  let i = 0
  let key = 0
  while (i < line.length) {
    const ch = line[i]
    if (ch === '#') {
      tokens.push(<span key={key++} className="syn-com">{line.slice(i)}</span>)
      break
    }
    if (ch === '"' || ch === "'") {
      const q = ch
      let j = i + 1
      while (j < line.length && line[j] !== q) {
        if (line[j] === '\\') j++
        j++
      }
      tokens.push(<span key={key++} className="syn-str">{line.slice(i, j + 1)}</span>)
      i = j + 1
      continue
    }
    const rest = line.slice(i)
    const numM = /^\b\d+(?:\.\d+)?\b/.exec(rest)
    if (numM) {
      tokens.push(<span key={key++} className="syn-num">{numM[0]}</span>)
      i += numM[0].length
      continue
    }
    const kwM = /^([A-Za-z_][A-Za-z0-9_]*)/.exec(rest)
    if (kwM) {
      const w = kwM[1]
      if (PY_KW.test(w)) tokens.push(<span key={key++} className="syn-kw">{w}</span>)
      else tokens.push(w)
      i += w.length
      continue
    }
    tokens.push(ch)
    i++
  }
  return tokens
}

export function CodeBlock({
  code,
  language = 'python',
  title,
  highlight = true,
}: {
  code: string
  language?: string
  title?: string
  highlight?: boolean
}) {
  const [copied, setCopied] = useState(false)
  const isPy = /python|py/i.test(language)

  function copy() {
    navigator.clipboard?.writeText(code).catch(() => {})
    setCopied(true)
    setTimeout(() => setCopied(false), 1600)
  }

  return (
    <div className="rg-code-frame">
      <div className="rg-code-bar">
        <span>{title || language || 'code'}</span>
        <button className="rg-mini-btn" type="button" onClick={copy} aria-label="Copy code">
          {copied ? <Check size={14} /> : <Copy size={14} />}
          {copied ? 'Copied' : 'Copy'}
        </button>
      </div>
      <pre className="rg-code-pre">
        <code>
          {highlight && isPy
            ? code.split('\n').map((ln, idx) => (
                <div key={idx}>{highlightLine(ln)}</div>
              ))
            : code}
        </code>
      </pre>
    </div>
  )
}
