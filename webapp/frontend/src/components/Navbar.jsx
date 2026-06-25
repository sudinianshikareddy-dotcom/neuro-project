import { motion } from 'framer-motion'
import { useState, useEffect } from 'react'

/**
 * Navbar — Refined minimal light design.
 */
export default function Navbar({ activeSection, onNavigate }) {
  const [scrolled, setScrolled] = useState(false)

  useEffect(() => {
    const handleScroll = () => {
      setScrolled(window.scrollY > 20)
    }
    window.addEventListener('scroll', handleScroll)
    return () => window.removeEventListener('scroll', handleScroll)
  }, [])

  const navItems = [
    { id: 'home', label: 'Home' },
    { id: 'analysis', label: 'Analysis' },
    { id: 'quiz', label: 'Parent Quiz' },
  ]

  return (
    <motion.nav
      initial={{ y: -80 }}
      animate={{ y: 0 }}
      transition={{ duration: 0.5, ease: 'easeOut' }}
      style={{
        position: 'fixed',
        top: 0,
        left: 0,
        right: 0,
        zIndex: 100,
        padding: '16px 48px',
        display: 'flex',
        justifyContent: 'space-between',
        alignItems: 'center',
        background: scrolled ? 'rgba(255, 255, 255, 0.9)' : 'transparent',
        backdropFilter: scrolled ? 'blur(12px)' : 'none',
        borderBottom: scrolled ? '1px solid var(--clr-border)' : '1px solid transparent',
        transition: 'all 0.3s ease',
      }}
    >
      {/* Logo */}
      <div 
        style={{ display: 'flex', alignItems: 'center', gap: '12px', cursor: 'pointer' }}
        onClick={() => window.scrollTo({ top: 0, behavior: 'smooth' })}
      >
        <div style={{
          width: '32px', height: '32px', borderRadius: '8px',
          background: 'var(--clr-primary)',
          display: 'flex', alignItems: 'center', justifyContent: 'center',
        }}>
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
            <path d="M12 2L2 7L12 12L22 7L12 2Z" stroke="white" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"/>
            <path d="M2 17L12 22L22 17" stroke="white" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"/>
            <path d="M2 12L12 17L22 12" stroke="white" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"/>
          </svg>
        </div>
        <span style={{ fontWeight: 700, fontSize: '1.25rem', color: 'var(--clr-primary)', letterSpacing: '-0.02em' }}>
          NeuroDetect
        </span>
      </div>

      {/* Nav Links */}
      <div style={{ display: 'flex', gap: '24px' }}>
        {navItems.map(item => {
          const isActive = activeSection === item.id;
          return (
            <button
              key={item.id}
              onClick={() => item.id === 'home'
                ? window.scrollTo({ top: 0, behavior: 'smooth' })
                : onNavigate(item.id)
              }
              style={{
                position: 'relative',
                padding: '8px 4px',
                border: 'none',
                background: 'transparent',
                color: isActive ? 'var(--clr-primary)' : 'var(--clr-text-muted)',
                fontWeight: 500,
                fontSize: '0.95rem',
                cursor: 'pointer',
                transition: 'color 0.2s ease',
              }}
              onMouseEnter={(e) => e.currentTarget.style.color = 'var(--clr-primary)'}
              onMouseLeave={(e) => e.currentTarget.style.color = isActive ? 'var(--clr-primary)' : 'var(--clr-text-muted)'}
            >
              {item.label}
              {isActive && (
                <motion.div
                  layoutId="underline"
                  style={{
                    position: 'absolute',
                    bottom: 0,
                    left: 0,
                    right: 0,
                    height: '2px',
                    background: 'var(--clr-primary)',
                    borderRadius: '2px',
                  }}
                />
              )}
            </button>
          )
        })}
      </div>
    </motion.nav>
  )
}
