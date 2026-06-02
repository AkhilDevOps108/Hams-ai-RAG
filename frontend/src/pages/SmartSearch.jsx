import React, {useState} from 'react'
import { smartQuery } from '../api'

export default function SmartSearch({ collection }){
  const [q, setQ] = useState('')
  const [answer, setAnswer] = useState(null)
  const [sources, setSources] = useState([])
  const [latency, setLatency] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [searched, setSearched] = useState(false)

  async function run(){
    if (!q.trim()) return
    setLoading(true)
    setError('')
    const t0 = performance.now()
    try {
      const res = await smartQuery(collection, q, 3, 0)
      const t1 = performance.now()
      setLatency({
        retrieval: res.latency_ms?.retrieval,
        generation: res.latency_ms?.generation_total,
        total: res.latency_ms?.total ?? (t1 - t0)
      })
      setAnswer(res.answer)
      setSources(res.sources || [])
      setSearched(true)
    } catch (err) {
      setError(err.message)
      setAnswer(null)
      setSources([])
      setSearched(true)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div>
      <div className="controls">
        <input value={q} onChange={e=>setQ(e.target.value)} onKeyDown={e => e.key === 'Enter' && run()} placeholder="Ask a question" />
        <button onClick={run} disabled={loading}>{loading ? 'Thinking...' : 'Ask'}</button>
        {latency && (
          <div className="latency-row">
            <span className="metric-chip">Retrieval: <strong>{formatMs(latency.retrieval)}</strong></span>
            <span className="metric-chip">Generation: <strong>{formatMs(latency.generation)}</strong></span>
            <span className="metric-chip">Total: <strong>{formatMs(latency.total)}</strong></span>
          </div>
        )}
      </div>
      {error && <div className="error">{error}</div>}
      {searched && !loading && !error && !answer && (
        <div className="empty">No answer returned.</div>
      )}
      {answer && (
        <div className="answer">
          <h3>Answer</h3>
          <div className="answer-text">{answer}</div>
          <h4>Sources</h4>
          <div className="sources">
            {sources.map((s, i) => (
              <div className="source" key={`${s.source}-${s.id}`}>
                <div className="meta">[{i + 1}] {s.source} | chunk {s.id} | page {s.page} | score {s.score.toFixed(3)}</div>
                <div>{s.text}</div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}

function formatMs(value) {
  return Number.isFinite(Number(value)) ? `${Number(value).toFixed(1)} ms` : '-'
}
