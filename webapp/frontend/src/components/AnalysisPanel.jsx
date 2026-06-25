import { useState } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import axios from 'axios'
import FileUpload from './FileUpload'
import LoadingSpinner from './LoadingSpinner'

const API_BASE = 'http://localhost:8000'

/**
 * AnalysisPanel — Clean, minimal control panel.
 */
export default function AnalysisPanel({ onAnalysisStart, onAnalysisComplete, isAnalyzing }) {
  const [mode, setMode] = useState('audio')        // 'audio' | 'video' | 'combined'
  const [logic, setLogic] = useState('OR')          // 'AND' | 'OR'
  const [audioFile, setAudioFile] = useState(null)
  const [videoFile, setVideoFile] = useState(null)
  const [error, setError] = useState(null)

  const modes = [
    { id: 'audio', label: 'Audio Only', icon: '🎵', desc: 'Speech patterns from .wav audio' },
    { id: 'video', label: 'Video Only', icon: '🎥', desc: 'Behavioral cues from .mp4 video' },
    { id: 'combined', label: 'Combined', icon: '🔗', desc: 'Multi-modal audio + video analysis' },
  ]

  const canSubmit = () => {
    if (isAnalyzing) return false
    if (mode === 'audio') return !!audioFile
    if (mode === 'video') return !!videoFile
    return !!audioFile && !!videoFile
  }

  const handleSubmit = async () => {
    setError(null)
    onAnalysisStart()

    try {
      let response
      if (mode === 'audio') {
        const formData = new FormData()
        formData.append('file', audioFile)
        response = await axios.post(`${API_BASE}/predict-audio`, formData, {
          headers: { 'Content-Type': 'multipart/form-data' },
        })
      } else if (mode === 'video') {
        const formData = new FormData()
        formData.append('file', videoFile)
        response = await axios.post(`${API_BASE}/predict-video`, formData, {
          headers: { 'Content-Type': 'multipart/form-data' },
        })
      } else {
        const formData = new FormData()
        formData.append('audio_file', audioFile)
        formData.append('video_file', videoFile)
        formData.append('logic', logic)
        response = await axios.post(`${API_BASE}/predict-combined`, formData, {
          headers: { 'Content-Type': 'multipart/form-data' },
        })
      }
      onAnalysisComplete(response.data)
    } catch (err) {
      const detail = err.response?.data?.detail || err.message || 'Analysis failed'
      setError(detail)
      onAnalysisComplete(null)
    }
  }

  return (
    <div>
      {/* Section Header */}
      <div style={{ textAlign: 'center', marginBottom: '40px' }}>
        <h2 className="section-title">Analysis Configuration</h2>
        <p className="section-subtitle">
          Select input mode and upload files for screening
        </p>
      </div>

      {/* Mode Selection */}
      <div style={{
        display: 'grid',
        gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))',
        gap: '16px',
        marginBottom: '32px',
      }}>
        {modes.map((m) => (
          <motion.div
            key={m.id}
            whileHover={{ y: -2 }}
            whileTap={{ scale: 0.98 }}
            className={`mode-card ${mode === m.id ? 'selected' : ''}`}
            onClick={() => setMode(m.id)}
          >
            <div style={{ fontSize: '28px', marginBottom: '8px' }}>{m.icon}</div>
            <h3 style={{ fontWeight: 600, fontSize: '1rem', marginBottom: '4px', color: 'var(--clr-primary)' }}>
              {m.label}
            </h3>
            <p style={{ color: 'var(--clr-text-muted)', fontSize: '0.85rem' }}>{m.desc}</p>
          </motion.div>
        ))}
      </div>

      {/* AND/OR Toggle */}
      <AnimatePresence>
        {mode === 'combined' && (
          <motion.div
            initial={{ opacity: 0, height: 0 }}
            animate={{ opacity: 1, height: 'auto' }}
            exit={{ opacity: 0, height: 0 }}
            style={{
              display: 'flex',
              justifyContent: 'center',
              alignItems: 'center',
              gap: '16px',
              marginBottom: '32px',
              overflow: 'hidden'
            }}
          >
            <span style={{ color: 'var(--clr-text-muted)', fontSize: '0.9rem', fontWeight: 500 }}>
              Fusion Logic:
            </span>
            <div className="toggle-container">
              <button
                className={`toggle-option ${logic === 'AND' ? 'active' : ''}`}
                onClick={() => setLogic('AND')}
              >
                AND
              </button>
              <button
                className={`toggle-option ${logic === 'OR' ? 'active' : ''}`}
                onClick={() => setLogic('OR')}
              >
                OR
              </button>
            </div>
            <span style={{ color: 'var(--clr-text-light)', fontSize: '0.8rem', maxWidth: '250px' }}>
              {logic === 'AND'
                ? 'Both models must flag'
                : 'Either model flagging is sufficient'}
            </span>
          </motion.div>
        )}
      </AnimatePresence>

      {/* File Upload Areas */}
      <div className="premium-card" style={{ padding: '32px', marginBottom: '24px' }}>
        <div style={{
          display: 'grid',
          gridTemplateColumns: mode === 'combined' ? '1fr 1fr' : '1fr',
          gap: '24px',
        }}>
          {(mode === 'audio' || mode === 'combined') && (
            <FileUpload
              accept={{ 'audio/wav': ['.wav'], 'audio/x-wav': ['.wav'] }}
              label="Upload Audio File (.wav)"
              file={audioFile}
              onFileSelect={setAudioFile}
              icon="🎵"
            />
          )}
          {(mode === 'video' || mode === 'combined') && (
            <FileUpload
              accept={{ 'video/mp4': ['.mp4'] }}
              label="Upload Video File (.mp4)"
              file={videoFile}
              onFileSelect={setVideoFile}
              icon="🎥"
            />
          )}
        </div>

        {/* Error Display */}
        <AnimatePresence>
          {error && (
            <motion.div
              initial={{ opacity: 0, y: -10 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -10 }}
              style={{
                marginTop: '20px',
                padding: '12px 16px',
                borderRadius: '8px',
                background: 'var(--clr-danger-bg)',
                color: 'var(--clr-danger-text)',
                border: '1px solid var(--clr-danger-border)',
                fontSize: '0.9rem',
                fontWeight: 500,
                display: 'flex',
                alignItems: 'center',
                gap: '8px'
              }}
            >
              <span>⚠️</span> {error}
            </motion.div>
          )}
        </AnimatePresence>

        {/* Submit Button */}
        <div style={{ textAlign: 'center', marginTop: '32px' }}>
          <button
            className="btn-primary"
            disabled={!canSubmit()}
            onClick={handleSubmit}
            style={{ padding: '12px 48px', fontSize: '1rem' }}
          >
            {isAnalyzing ? 'Analyzing...' : 'Run Analysis'}
          </button>
        </div>
      </div>

      {/* Loading Animation */}
      <AnimatePresence>
        {isAnalyzing && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
          >
            <LoadingSpinner message={`Analyzing ${mode} data...`} />
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}
