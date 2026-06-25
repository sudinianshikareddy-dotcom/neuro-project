import { useEffect, useState } from 'react'
import { motion } from 'framer-motion'
import { Doughnut, Bar } from 'react-chartjs-2'
import {
  Chart as ChartJS,
  ArcElement,
  Tooltip,
  Legend,
  CategoryScale,
  LinearScale,
  BarElement,
  Title,
} from 'chart.js'

ChartJS.register(ArcElement, Tooltip, Legend, CategoryScale, LinearScale, BarElement, Title)

/**
 * ResultsDisplay — Refined minimal results layout.
 */
export default function ResultsDisplay({ results }) {
  const [animatedConf, setAnimatedConf] = useState(0)

  useEffect(() => {
    if (!results) return
    const target = results.confidence || 0
    let current = 0
    const step = target / 60
    const interval = setInterval(() => {
      current += step
      if (current >= target) {
        current = target
        clearInterval(interval)
      }
      setAnimatedConf(current)
    }, 16)
    return () => clearInterval(interval)
  }, [results])

  if (!results || !results.success) {
    return (
      <motion.div
        initial={{ opacity: 0 }}
        animate={{ opacity: 1 }}
        className="premium-card"
        style={{ padding: '48px', textAlign: 'center' }}
      >
        <div style={{ fontSize: '48px', marginBottom: '16px' }}>❌</div>
        <h3 style={{ color: 'var(--clr-danger-text)', fontWeight: 700, fontSize: '1.25rem' }}>
          Analysis Failed
        </h3>
        <p style={{ color: 'var(--clr-text-muted)', marginTop: '8px' }}>
          Please try again with a valid file. Make sure the backend server is running.
        </p>
      </motion.div>
    )
  }

  const confidence = results.confidence || 0
  const isAutism = results.prediction?.toLowerCase() === 'autism detected'
  const riskLevel = results.risk_level || 'Medium'
  const riskClass = riskLevel === 'High' ? 'risk-high' : riskLevel === 'Low' ? 'risk-low' : 'risk-medium'

  // Refined Gauge parameters
  const radius = 75
  const circumference = 2 * Math.PI * radius
  const gaugePercent = Math.min(animatedConf / 100, 1)
  const dashOffset = circumference * (1 - gaugePercent)
  // Use muted danger/success colors instead of neon
  const gaugeColor = isAutism ? 'var(--clr-danger-text)' : 'var(--clr-success-text)'

  const probData = results.probabilities || {}
  const isCombined = results.analysis_type === 'combined'

  // Refined Chart Colors
  const chartColors = ['#6366F1', '#14B8A6', '#334155']

  const doughnutData = {
    labels: Object.keys(probData),
    datasets: [{
      data: Object.values(probData),
      backgroundColor: chartColors.map(c => c + 'E6'), // 90% opacity
      borderColor: '#FFFFFF',
      borderWidth: 2,
    }],
  }

  const barLabels = []
  const barValues = []
  if (isCombined) {
    const ar = results.audio_result
    const vr = results.video_result
    if (ar) {
      barLabels.push('Audio Model')
      barValues.push(ar.confidence)
    }
    if (vr) {
      barLabels.push('Video Model')
      barValues.push(vr.confidence)
    }
    barLabels.push('Combined Score')
    barValues.push(confidence)
  } else {
    Object.entries(probData).forEach(([label, value]) => {
      barLabels.push(label)
      barValues.push(value)
    })
  }

  const barData = {
    labels: barLabels,
    datasets: [{
      label: 'Confidence %',
      data: barValues,
      backgroundColor: barLabels.map((_, i) =>
        i === barLabels.length - 1 ? '#6366F1' : '#14B8A6'
      ),
      borderRadius: 6,
      borderSkipped: false,
    }],
  }

  const chartOptions = {
    responsive: true,
    plugins: {
      legend: { display: false },
      title: { display: false },
    },
    scales: {
      x: {
        ticks: { color: 'var(--clr-text-muted)', font: { family: 'Inter', size: 12 } },
        grid: { display: false },
        border: { display: false }
      },
      y: {
        ticks: { color: 'var(--clr-text-light)', font: { family: 'Inter', size: 12 } },
        grid: { color: 'var(--clr-divider)', drawBorder: false },
        min: 0, max: 100,
        border: { display: false }
      },
    },
  }

  return (
    <motion.div
      initial={{ opacity: 0, y: 30 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.6 }}
    >
      <div style={{ textAlign: 'center', marginBottom: '40px' }}>
        <h2 className="section-title">Analysis Results</h2>
        <p className="section-subtitle">
          {isCombined ? `Combined analysis via ${results.logic} logical fusion` : `${results.analysis_type} analysis complete`}
        </p>
      </div>

      {/* Main Result Card */}
      <div className="premium-card" style={{
        padding: '48px 32px',
        textAlign: 'center',
        marginBottom: '32px',
        borderColor: isAutism ? 'var(--clr-danger-border)' : 'var(--clr-success-border)',
        background: isAutism ? '#FEF2F2' : '#F0FDF4' // Very subtle red/green tint
      }}>
        <motion.div
          initial={{ scale: 0.5 }}
          animate={{ scale: 1 }}
          transition={{ type: 'spring', stiffness: 200, damping: 15 }}
          style={{ fontSize: '48px', marginBottom: '16px' }}
        >
          {isAutism ? '⚠️' : '✅'}
        </motion.div>
        <h3 style={{
          fontSize: '1.75rem',
          fontWeight: 700,
          color: isAutism ? 'var(--clr-danger-text)' : 'var(--clr-success-text)',
          marginBottom: '16px',
          letterSpacing: '-0.02em'
        }}>
          {results.prediction}
        </h3>
        <span className={`${riskClass}`} style={{
          display: 'inline-block',
          padding: '6px 20px',
          borderRadius: '100px',
          fontWeight: 600,
          fontSize: '0.85rem',
        }}>
          {riskLevel} Risk
        </span>
      </div>

      {/* Grid: Gauge & Charts */}
      <div style={{
        display: 'grid',
        gridTemplateColumns: 'repeat(auto-fit, minmax(300px, 1fr))',
        gap: '24px',
        marginBottom: '24px',
      }}>
        {/* Confidence Gauge */}
        <div className="premium-card" style={{ padding: '32px 24px', textAlign: 'center' }}>
          <h4 style={{ fontWeight: 600, marginBottom: '24px', color: 'var(--clr-primary)', fontSize: '1.05rem' }}>
            Confidence Score
          </h4>
          <div className="gauge-container">
            <svg width="180" height="180" viewBox="0 0 200 200">
              <circle cx="100" cy="100" r={radius} className="gauge-bg" />
              <circle
                cx="100" cy="100" r={radius}
                className="gauge-fill"
                style={{
                  stroke: gaugeColor,
                  strokeDasharray: circumference,
                  strokeDashoffset: dashOffset,
                }}
              />
              <text x="100" y="100" textAnchor="middle" fill="var(--clr-primary)"
                style={{ fontSize: '2rem', fontWeight: 700, fontFamily: 'Inter' }}>
                {animatedConf.toFixed(1)}%
              </text>
              <text x="100" y="125" textAnchor="middle" fill="var(--clr-text-light)"
                style={{ fontSize: '0.8rem', fontWeight: 500 }}>
                Confidence
              </text>
            </svg>
          </div>
        </div>

        {/* Probability Doughnut */}
        {Object.keys(probData).length > 0 && (
          <div className="premium-card" style={{ padding: '32px 24px', textAlign: 'center' }}>
            <h4 style={{ fontWeight: 600, marginBottom: '24px', color: 'var(--clr-primary)', fontSize: '1.05rem' }}>
              Probability Breakdown
            </h4>
            <div style={{ maxWidth: '240px', margin: '0 auto' }}>
              <Doughnut
                data={doughnutData}
                options={{
                  plugins: {
                    legend: {
                      position: 'bottom',
                      labels: { color: 'var(--clr-text-muted)', font: { family: 'Inter', size: 12 }, padding: 16, usePointStyle: true }
                    },
                  },
                  cutout: '70%',
                  borderWidth: 0,
                }}
              />
            </div>
          </div>
        )}
      </div>

      {/* Bar Chart */}
      <div className="premium-card" style={{ padding: '36px' }}>
        <h4 style={{ fontWeight: 600, marginBottom: '24px', color: 'var(--clr-primary)', fontSize: '1.05rem', textAlign: 'center' }}>
          {isCombined ? 'Model Comparison' : 'Class Probabilities'}
        </h4>
        <div style={{ maxHeight: '280px', margin: '0 auto', maxWidth: '600px' }}>
          <Bar data={barData} options={chartOptions} />
        </div>
      </div>

      {/* Combined Model Breakdown Cards */}
      {isCombined && (
        <div style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))',
          gap: '24px',
          marginTop: '24px',
        }}>
          {results.audio_result && (
            <div className="premium-card" style={{ padding: '24px', borderLeft: '4px solid var(--clr-accent)' }}>
              <h4 style={{ fontWeight: 600, marginBottom: '8px', color: 'var(--clr-text-muted)', fontSize: '0.9rem', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                Audio Model
              </h4>
              <p style={{ color: 'var(--clr-primary)', fontWeight: 700, fontSize: '1.1rem', marginBottom: '4px' }}>
                {results.audio_result.prediction}
              </p>
              <p style={{ color: 'var(--clr-text-light)', fontSize: '0.85rem' }}>
                Confidence: {results.audio_result.confidence}%
              </p>
            </div>
          )}
          {results.video_result && (
            <div className="premium-card" style={{ padding: '24px', borderLeft: '4px solid var(--clr-accent-teal)' }}>
              <h4 style={{ fontWeight: 600, marginBottom: '8px', color: 'var(--clr-text-muted)', fontSize: '0.9rem', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                Video Model
              </h4>
              <p style={{ color: 'var(--clr-primary)', fontWeight: 700, fontSize: '1.1rem', marginBottom: '4px' }}>
                {results.video_result.prediction}
              </p>
              <p style={{ color: 'var(--clr-text-light)', fontSize: '0.85rem' }}>
                Confidence: {results.video_result.confidence}%
              </p>
            </div>
          )}
        </div>
      )}

      {/* Disclaimer */}
      <div style={{
        marginTop: '32px',
        padding: '20px',
        borderRadius: '12px',
        background: 'var(--clr-warning-bg)',
        border: '1px solid var(--clr-warning-border)',
        textAlign: 'center',
      }}>
        <p style={{ color: 'var(--clr-warning-text)', fontSize: '0.85rem', fontWeight: 500 }}>
          ⚠️ <strong>Disclaimer:</strong> This tool is for screening purposes only and is not a clinical diagnosis.
          Consult a qualified healthcare professional.
        </p>
      </div>
    </motion.div>
  )
}
