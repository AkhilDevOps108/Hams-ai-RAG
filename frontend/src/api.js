const API_BASE = import.meta.env.VITE_API_BASE || 'http://localhost:8080'

async function parseResponse(resp) {
  const body = await resp.json().catch(() => ({}))
  if (!resp.ok) {
    const detail = body.detail || body.message || resp.statusText
    throw new Error(typeof detail === 'string' ? detail : JSON.stringify(detail))
  }
  return body
}

export async function quickSearch(collection, query, top_k=5){
  const resp = await fetch(`${API_BASE}/v1/search/quick`, {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({collection, query, top_k})
  })
  return parseResponse(resp)
}

export async function uploadPdf(collection, file) {
  const form = new FormData()
  form.append('collection', collection)
  form.append('file', file)
  const resp = await fetch(`${API_BASE}/v1/ingest/upload`, {
    method: 'POST',
    body: form
  })
  return parseResponse(resp)
}

export async function smartQuery(collection, question, top_k=3, rerank_top_k=0){
  const resp = await fetch(`${API_BASE}/v1/rag/query`, {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({collection, question, top_k, rerank_top_k})
  })
  return parseResponse(resp)
}

export async function interactive(session_id, user_message, collection='default', top_k=3, rerank_top_k=0){
  const resp = await fetch(`${API_BASE}/v1/rag/interactive`, {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({session_id, user_message, collection, top_k, rerank_top_k})
  })
  return parseResponse(resp)
}

export async function clearInteractiveSession(session_id){
  const resp = await fetch(`${API_BASE}/v1/rag/interactive/${encodeURIComponent(session_id)}`, {
    method: 'DELETE'
  })
  return parseResponse(resp)
}
