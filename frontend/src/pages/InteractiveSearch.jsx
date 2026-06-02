import React, {useEffect, useMemo, useRef, useState} from 'react'
import { clearInteractiveSession, interactive } from '../api'

function repairText(value = '') {
  const text = String(value)
  if (!/[ÃÂØÙï»â€™]/.test(text)) return text
  try {
    const bytes = Uint8Array.from(text, char => char.charCodeAt(0) & 255)
    const decoded = new TextDecoder('utf-8', {fatal: false}).decode(bytes)
    const score = candidate => {
      const arabic = (candidate.match(/[\u0600-\u06ff]/g) || []).length
      const broken = (candidate.match(/[ÃÂØÙï»]/g) || []).length
      return arabic * 4 - broken * 3
    }
    return score(decoded) > score(text) ? decoded : text
  } catch {
    return text
  }
}

function detectDirection(text = '') {
  return /[\u0600-\u06ff]/.test(text) ? 'auto' : 'ltr'
}

function trimSource(source = '') {
  return source.split(/[\\/]/).pop() || source
}

function answerSections(answer = '') {
  const clean = repairText(answer).trim()
  const labels = ['Summary', 'Conversation Context Used', 'Key Points', 'Missing Or Not Found']
  const sections = []
  for (let index = 0; index < labels.length; index += 1) {
    const label = labels[index]
    const next = labels[index + 1]
    const start = clean.indexOf(`${label}:`)
    if (start < 0) continue
    const contentStart = start + label.length + 1
    const end = next ? clean.indexOf(`${next}:`, contentStart) : clean.length
    sections.push({
      label,
      text: clean.slice(contentStart, end < 0 ? clean.length : end).trim()
    })
  }
  return sections.length ? sections : [{label: 'Answer', text: clean}]
}

function AnswerBlock({ text }) {
  return (
    <div className="rag-answer">
      {answerSections(text).map(section => (
        <section key={section.label} className="rag-answer-section">
          <h4>{section.label}</h4>
          <div className="answer-text" dir={detectDirection(section.text)}>{section.text || 'None'}</div>
        </section>
      ))}
    </div>
  )
}

function ChatMessage({ message }) {
  const text = repairText(message.text)
  return (
    <article className={`chat-message ${message.role === 'user' ? 'user' : 'assistant'}`}>
      <div className="chat-role">{message.role === 'user' ? 'You' : 'Assistant'}</div>
      {message.role === 'assistant' ? (
        <AnswerBlock text={text} />
      ) : (
        <div className="chat-bubble-text" dir={detectDirection(text)}>{text}</div>
      )}
    </article>
  )
}

function Metric({ label, value }) {
  return <span className="metric-chip">{label}: <strong>{value ?? '-'}</strong></span>
}

function formatMs(value) {
  return Number.isFinite(Number(value)) ? `${Number(value).toFixed(1)} ms` : '-'
}

export default function InteractiveSearch({ collection }){
  const [sessionId, setSessionId] = useState('session1')
  const [msg, setMsg] = useState('')
  const [history, setHistory] = useState([])
  const [followups, setFollowups] = useState([])
  const [sources, setSources] = useState([])
  const [meta, setMeta] = useState(null)
  const [citations, setCitations] = useState([])
  const [latestAnswer, setLatestAnswer] = useState('')
  const [latency, setLatency] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const feedRef = useRef(null)

  const visibleHistory = useMemo(
    () => history.map(message => ({...message, text: repairText(message.text)})),
    [history]
  )

  useEffect(() => {
    if (!feedRef.current) return
    feedRef.current.scrollTop = feedRef.current.scrollHeight
  }, [visibleHistory.length, loading])

  async function send(){
    const text = msg.trim()
    if (!text) return
    setMsg('')
    setLoading(true)
    setError('')
    setHistory(current => [...current, {role: 'user', text}])
    const t0 = performance.now()
    try {
      const res = await interactive(sessionId, text, collection, 3, 0)
      const t1 = performance.now()
      setLatency((t1-t0).toFixed(1))
      setHistory(res.session_history || [])
      setFollowups(res.followups || [])
      setSources(res.sources || [])
      setCitations(res.citations || [])
      setLatestAnswer(res.answer || '')
      setMeta({
        turn: res.turn,
        language: res.language_detected,
        rewrittenQuery: repairText(res.rewritten_query || ''),
        latency: res.latency_ms || {}
      })
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  async function clearChat(){
    setError('')
    setHistory([])
    setFollowups([])
    setSources([])
    setCitations([])
    setLatestAnswer('')
    setMeta(null)
    setLatency(null)
    try {
      await clearInteractiveSession(sessionId)
    } catch (err) {
      setError(err.message)
    }
  }

  return (
    <div className="interactive-workspace">
      <section className="chat-panel">
        <div className="chat-toolbar">
          <label>
            Session
            <input value={sessionId} onChange={e=>setSessionId(e.target.value)} />
          </label>
          <div className="chat-status">
            {meta && <Metric label="Turn" value={meta.turn} />}
            {meta && <Metric label="Lang" value={meta.language} />}
            {meta && <Metric label="Retrieval" value={formatMs(meta.latency.retrieval)} />}
            {meta && <Metric label="Generation" value={formatMs(meta.latency.generation_total)} />}
            {latency && <Metric label="Round trip" value={`${latency} ms`} />}
            <button className="clear-chat-button" onClick={clearChat} disabled={loading}>Clear</button>
          </div>
        </div>

        {meta && (
          <div className="rewrite-strip">
            <span>Standalone query</span>
            <strong dir={detectDirection(meta.rewrittenQuery)}>{meta.rewrittenQuery}</strong>
          </div>
        )}

        {error && <div className="error">{error}</div>}

        <div className="chat-feed" ref={feedRef}>
          {visibleHistory.length === 0 && (
            <div className="empty chat-empty">Start a session by asking about a PDF term, then ask a follow-up that depends on the previous turn.</div>
          )}
          {visibleHistory.map((message, index) => (
            <ChatMessage key={`${message.role}-${index}`} message={message} />
          ))}
          {loading && <div className="chat-thinking">Retrieving context and generating a grounded answer...</div>}
        </div>

        {followups.length > 0 && (
          <div className="followup-row">
            {followups.slice(0, 3).map((f,i)=> (
              <button key={i} className="followup-chip" onClick={() => setMsg(repairText(f.question))}>
                {repairText(f.question)}
              </button>
            ))}
          </div>
        )}

        <div className="composer">
          <textarea
            value={msg}
            onChange={e=>setMsg(e.target.value)}
            onKeyDown={e => {
              if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault()
                send()
              }
            }}
            placeholder="Ask a follow-up question"
            rows={2}
          />
          <button onClick={send} disabled={loading}>{loading ? 'Sending...' : 'Send'}</button>
        </div>
      </section>

      <aside className="evidence-panel">
        <section>
          <h3>Latest Answer</h3>
          {latestAnswer ? <AnswerBlock text={latestAnswer} /> : <div className="empty">No answer yet.</div>}
        </section>

        <section>
          <h3>Citations</h3>
          {citations.length === 0 && <div className="empty">No citations yet.</div>}
          {citations.map(c => (
            <article className="citation-card" key={`${c.doc_id}-${c.chunk_id}`}>
              <div className="citation-top">
                <strong>[{c.id}] {trimSource(c.doc_id)}</strong>
                <span>p.{c.page} | {c.relevance.toFixed(2)}</span>
              </div>
              <p dir={detectDirection(c.snippet)}>{repairText(c.snippet)}</p>
            </article>
          ))}
        </section>

        <details className="retrieval-details">
          <summary>Retrieved Chunks</summary>
          {sources.map((s, i) => (
            <article className="source-compact" key={`${s.source}-${s.id}`}>
              <div className="meta">[{i + 1}] {trimSource(s.source)} | chunk {s.id} | page {s.page} | score {s.score.toFixed(3)}</div>
              <p dir={detectDirection(s.text)}>{repairText(s.text)}</p>
            </article>
          ))}
        </details>

        {meta && (
          <details className="retrieval-details">
            <summary>Latency Breakdown</summary>
            <div className="metric-grid">
              <Metric label="Rewrite" value={`${meta.latency.query_rewrite ?? '-'} ms`} />
              <Metric label="Retrieval" value={`${meta.latency.retrieval ?? '-'} ms`} />
              <Metric label="Generation" value={`${meta.latency.generation_total ?? '-'} ms`} />
              <Metric label="Total" value={`${meta.latency.total ?? '-'} ms`} />
            </div>
          </details>
        )}
      </aside>
    </div>
  )
}
