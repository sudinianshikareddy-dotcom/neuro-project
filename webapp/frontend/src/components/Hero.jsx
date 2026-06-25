import { motion } from 'framer-motion'

/**
 * Hero — Clean, minimal landing section inspired by Stripe/Linear.
 */
export default function Hero({ onGetStarted }) {
  return (
    <section style={{
      minHeight: '100vh',
      display: 'flex',
      flexDirection: 'column',
      alignItems: 'center',
      justifyContent: 'center',
      textAlign: 'center',
      padding: '120px 20px 80px',
      position: 'relative',
      overflow: 'hidden',
    }}>
      {/* Subtle background pattern - very light dot grid */}
      <div style={{
        position: 'absolute',
        inset: 0,
        zIndex: -1,
        backgroundImage: 'radial-gradient(#E2E8F0 1px, transparent 1px)',
        backgroundSize: '24px 24px',
        opacity: 0.6,
        maskImage: 'linear-gradient(to bottom, white, transparent)',
        WebkitMaskImage: 'linear-gradient(to bottom, white, transparent)',
      }} />

      {/* Badge */}
      <motion.div
        initial={{ opacity: 0, y: 10 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.5 }}
        style={{
          display: 'inline-flex',
          alignItems: 'center',
          gap: '8px',
          padding: '6px 16px',
          borderRadius: '100px',
          background: 'var(--clr-bg-card)',
          border: '1px solid var(--clr-border)',
          color: 'var(--clr-secondary)',
          fontWeight: 500,
          fontSize: '0.85rem',
          marginBottom: '32px',
          boxShadow: 'var(--shadow-sm)'
        }}
      >
        <span style={{ width: '8px', height: '8px', borderRadius: '50%', background: 'var(--clr-accent)' }}></span>
        AI-Powered Screening Platform
      </motion.div>

      {/* Title */}
      <motion.h1
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.6, delay: 0.1 }}
        style={{
          fontSize: 'clamp(2.5rem, 6vw, 4.25rem)',
          fontWeight: 800,
          lineHeight: 1.1,
          maxWidth: '850px',
          marginBottom: '24px',
          color: 'var(--clr-primary)',
          letterSpacing: '-0.03em'
        }}
      >
        Autism Detection through <br />
        <span style={{ color: 'var(--clr-accent)' }}>Audio & Video</span> Analysis
      </motion.h1>

      {/* Subtitle */}
      <motion.p
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.6, delay: 0.2 }}
        style={{
          color: 'var(--clr-text-muted)',
          fontSize: 'clamp(1.05rem, 2vw, 1.25rem)',
          maxWidth: '650px',
          lineHeight: 1.6,
          marginBottom: '48px',
          fontWeight: 400,
        }}
      >
        Leveraging VGG16 and Bidirectional LSTM neural networks to analyze
        behavioral patterns for early spectrum disorder screening.
      </motion.p>

      {/* CTA Buttons */}
      <motion.div
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.6, delay: 0.3 }}
        style={{ display: 'flex', gap: '16px', flexWrap: 'wrap', justifyContent: 'center' }}
      >
        <button className="btn-primary" onClick={onGetStarted}>
          Start Analysis
        </button>
        <button className="btn-secondary" onClick={() => {
          document.getElementById('quiz-section')?.scrollIntoView({ behavior: 'smooth' })
        }}>
          Take Parent Quiz
        </button>
      </motion.div>

      {/* Stats Row */}
      <motion.div
        initial={{ opacity: 0 }}
        animate={{ opacity: 1 }}
        transition={{ duration: 0.8, delay: 0.5 }}
        style={{
          display: 'flex',
          gap: '64px',
          marginTop: '100px',
          flexWrap: 'wrap',
          justifyContent: 'center',
          paddingTop: '40px',
          borderTop: '1px solid var(--clr-border)',
          width: '100%',
          maxWidth: '800px'
        }}
      >
        {[
          { value: 'BiLSTM', label: 'Audio Model' },
          { value: 'VGG16', label: 'Video Model' },
          { value: '3 Modes', label: 'Analysis Options' },
        ].map((stat, i) => (
          <div key={i} style={{ textAlign: 'center' }}>
            <div style={{ fontSize: '1.25rem', fontWeight: 700, color: 'var(--clr-primary)' }}>
              {stat.value}
            </div>
            <div style={{ color: 'var(--clr-text-light)', fontSize: '0.85rem', marginTop: '4px', fontWeight: 500 }}>
              {stat.label}
            </div>
          </div>
        ))}
      </motion.div>
    </section>
  )
}
