import React, {useState} from 'react'
import { quickSearch } from '../api'

export default function QuickSearch({ collection }){
  const [q, setQ] = useState('')
  const [results, setResults] = useState([])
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
      const res = await quickSearch(collection, q, 10)
      const t1 = performance.now()
      setLatency(((res.latency_ms && res.latency_ms.total) || (t1-t0)).toFixed(1))
      setResults(res.results || [])
      setSearched(true)
    } catch (err) {
      setError(err.message)
      setResults([])
      setSearched(true)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div>
      <div className="controls">
        <input value={q} onChange={e=>setQ(e.target.value)} onKeyDown={e => e.key === 'Enter' && run()} placeholder="Search query" />
        <button onClick={run} disabled={loading}>{loading ? 'Searching...' : 'Search'}</button>
        {latency && <span className="latency">{latency} ms</span>}
      </div>
      {error && <div className="error">{error}</div>}
      <div className="results">
        {searched && !loading && !error && results.length === 0 && (
          <div className="empty">No keyword matches found. Try fewer words or switch to Smart AI Search.</div>
        )}
        {results.map((r,i)=> (
          <div key={i} className="result">
            <div className="meta">doc: {r.doc_id} | chunk: {r.chunk_id} | score: {r.score.toFixed(3)} | page: {r.page}</div>
            <div className="snippet" dangerouslySetInnerHTML={{__html: r.snippet}} />
          </div>
        ))}
      </div>
    </div>
  )
}
