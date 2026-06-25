import { motion } from 'framer-motion'

/**
 * LoadingSpinner — Clean, minimal spinner replacing the glowing brain.
 */
export default function LoadingSpinner({ message = 'Analyzing...' }) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0 }}
      style={{
        display: 'flex',
        flexDirection: 'column',
        alignItems: 'center',
        justifyContent: 'center',
        padding: '40px 20px',
      }}
    >
      {/* Sleek SVG Spinner */}
      <motion.svg
        animate={{ rotate: 360 }}
        transition={{ duration: 1.2, repeat: Infinity, ease: 'linear' }}
        width="48" height="48" viewBox="0 0 50 50"
        style={{ marginBottom: '24px' }}
      >
        <circle
          cx="25" cy="25" r="20"
          fill="none"
          stroke="var(--clr-divider)"
          strokeWidth="4"
        />
        <circle
          cx="25" cy="25" r="20"
          fill="none"
          stroke="var(--clr-accent)"
          strokeWidth="4"
          strokeLinecap="round"
          strokeDasharray="80"
          strokeDashoffset="40"
        />
      </motion.svg>

      {/* Status message */}
      <p style={{
        color: 'var(--clr-primary)',
        fontSize: '1rem',
        fontWeight: 600,
        marginBottom: '4px',
      }}>
        {message}
      </p>

      {/* Sub-message */}
      <motion.div
        animate={{ opacity: [0.5, 1, 0.5] }}
        transition={{ duration: 2, repeat: Infinity }}
        style={{
          color: 'var(--clr-text-light)',
          fontSize: '0.85rem',
        }}
      >
        Processing data...
      </motion.div>
    </motion.div>
  )
}
