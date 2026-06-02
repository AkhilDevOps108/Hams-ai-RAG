import React, { useState } from 'react'
import { uploadPdf } from '../api'

export default function UploadPdf({ collection }) {
  const [file, setFile] = useState(null)
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)

  async function run() {
    if (!file) return
    setLoading(true)
    setError('')
    setResult(null)
    try {
      const res = await uploadPdf(collection, file)
      setResult(res)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="upload-panel">
      <div className="controls">
        <input
          type="file"
          accept="application/pdf,.pdf"
          onChange={e => setFile(e.target.files?.[0] || null)}
        />
        <button onClick={run} disabled={loading || !file}>
          {loading ? 'Uploading...' : 'Upload PDF'}
        </button>
      </div>

      {file && <div className="meta">Selected: {file.name}</div>}
      {error && <div className="error">{error}</div>}
      {result && (
        <div className="answer">
          <h3>Ingested</h3>
          <div className="answer-text">
            Collection: {result.collection}
            {'\n'}Chunks: {result.chunks}
            {'\n'}Index path: {result.index_path}
          </div>
        </div>
      )}
    </div>
  )
}
