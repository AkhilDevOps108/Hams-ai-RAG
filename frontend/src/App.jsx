import React, { useState } from 'react'
import QuickSearch from './pages/QuickSearch'
import SmartSearch from './pages/SmartSearch'
import InteractiveSearch from './pages/InteractiveSearch'
import UploadPdf from './pages/UploadPdf'

export default function App() {
  const [tab, setTab] = useState('quick')
  const [collection, setCollection] = useState('hamsai')
  return (
    <div className="app">
      <header>
        <div className="topbar">
          <h1>HamsAI RAG</h1>
          <label>
            Collection
            <input value={collection} onChange={e => setCollection(e.target.value)} />
          </label>
        </div>
        <nav>
          <button className={tab === 'upload' ? 'active' : ''} onClick={() => setTab('upload')}>Upload PDF</button>
          <button className={tab === 'quick' ? 'active' : ''} onClick={() => setTab('quick')}>Quick Search</button>
          <button className={tab === 'smart' ? 'active' : ''} onClick={() => setTab('smart')}>Smart AI Search</button>
          <button className={tab === 'interactive' ? 'active' : ''} onClick={() => setTab('interactive')}>Interactive AI Search</button>
        </nav>
      </header>
      <main>
        <section className={tab === 'upload' ? 'tab-panel active' : 'tab-panel'}>
          <UploadPdf collection={collection} />
        </section>
        <section className={tab === 'quick' ? 'tab-panel active' : 'tab-panel'}>
          <QuickSearch collection={collection} />
        </section>
        <section className={tab === 'smart' ? 'tab-panel active' : 'tab-panel'}>
          <SmartSearch collection={collection} />
        </section>
        <section className={tab === 'interactive' ? 'tab-panel active' : 'tab-panel'}>
          <InteractiveSearch collection={collection} />
        </section>
      </main>
    </div>
  )
}
