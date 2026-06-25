/**
 * Footer — Clean, stark minimal layout.
 */
export default function Footer() {
  return (
    <footer style={{
      padding: '48px 20px',
      textAlign: 'center',
      borderTop: '1px solid var(--clr-border)',
      background: 'var(--clr-bg-page)',
      marginTop: '40px'
    }}>
      <div style={{
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        gap: '10px',
        marginBottom: '16px',
      }}>
        {/* Simple minimal logo icon matching Navbar */}
        <div style={{
          width: '24px', height: '24px', borderRadius: '6px',
          background: 'var(--clr-primary)',
          display: 'flex', alignItems: 'center', justifyContent: 'center',
        }}>
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
            <path d="M12 2L2 7L12 12L22 7L12 2Z" stroke="white" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"/>
          </svg>
        </div>
        <span style={{ fontWeight: 700, fontSize: '1rem', color: 'var(--clr-primary)', letterSpacing: '-0.02em' }}>
          NeuroDetect
        </span>
      </div>

      <p style={{ color: 'var(--clr-text-muted)', fontSize: '0.85rem', maxWidth: '500px', margin: '0 auto 12px' }}>
        AI-powered autism screening utilizing deep learning models for audio and video analysis.
      </p>

      <p style={{ color: 'var(--clr-text-light)', fontSize: '0.8rem' }}>
        Developed for academic research purposes • Not for clinical diagnosis
      </p>

      <p style={{ color: 'var(--clr-border-hover)', fontSize: '0.75rem', marginTop: '32px', fontWeight: 500 }}>
        © {new Date().getFullYear()} NeuroDetect
      </p>
    </footer>
  )
}
