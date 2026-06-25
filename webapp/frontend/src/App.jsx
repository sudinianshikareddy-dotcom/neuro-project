import { useState, useRef } from 'react'
import { AnimatePresence } from 'framer-motion'
import Hero from './components/Hero'
import AnalysisPanel from './components/AnalysisPanel'
import ResultsDisplay from './components/ResultsDisplay'
import ParentQuiz from './components/ParentQuiz'
import Navbar from './components/Navbar'
import Footer from './components/Footer'

/**
 * App.jsx — Clean layout without background orbs.
 */
function App() {
  const [activeSection, setActiveSection] = useState('home')
  const [results, setResults] = useState(null)
  const [isAnalyzing, setIsAnalyzing] = useState(false)

  // Refs for smooth scrolling to sections
  const analysisRef = useRef(null)
  const quizRef = useRef(null)
  const resultsRef = useRef(null)

  const scrollToSection = (section) => {
    setActiveSection(section)
    const refs = { analysis: analysisRef, quiz: quizRef, results: resultsRef }
    refs[section]?.current?.scrollIntoView({ behavior: 'smooth', block: 'start' })
  }

  const handleAnalysisComplete = (data) => {
    setResults(data)
    setIsAnalyzing(false)
    // Auto-scroll to results after a brief delay
    setTimeout(() => {
      resultsRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' })
    }, 300)
  }

  return (
    <div style={{ minHeight: '100vh' }}>
      {/* Navigation */}
      <Navbar
        activeSection={activeSection}
        onNavigate={scrollToSection}
      />

      {/* Hero Section */}
      <Hero onGetStarted={() => scrollToSection('analysis')} />

      {/* Analysis Section */}
      <section
        ref={analysisRef}
        id="analysis-section"
        style={{ padding: '100px 20px', maxWidth: '1000px', margin: '0 auto' }}
      >
        <AnalysisPanel
          onAnalysisStart={() => setIsAnalyzing(true)}
          onAnalysisComplete={handleAnalysisComplete}
          isAnalyzing={isAnalyzing}
        />
      </section>

      {/* Results Section */}
      <AnimatePresence>
        {results && (
          <section
            ref={resultsRef}
            id="results-section"
            style={{ padding: '0px 20px 100px', maxWidth: '1000px', margin: '0 auto' }}
          >
            <ResultsDisplay results={results} />
          </section>
        )}
      </AnimatePresence>

      {/* Parent Quiz Section */}
      <section
        ref={quizRef}
        id="quiz-section"
        style={{ padding: '100px 20px', maxWidth: '800px', margin: '0 auto' }}
      >
        <ParentQuiz />
      </section>

      {/* Footer */}
      <Footer />
    </div>
  )
}

export default App
