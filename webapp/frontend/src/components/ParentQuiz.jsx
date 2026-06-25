import { useState } from 'react'
import { motion, AnimatePresence } from 'framer-motion'

/**
 * ParentQuiz — Refined minimal questionnaire.
 */

const QUESTIONS = [
  { id: 1, text: "Does your child look at you when you call his/her name?", scoring: 'no' },
  { id: 2, text: "How easy is it for you to get eye contact with your child?", scoring: 'no' },
  { id: 3, text: "Does your child point to indicate interest (e.g., pointing at an airplane)?", scoring: 'no' },
  { id: 4, text: "Does your child enjoy pretend play (e.g., feeding a doll, talking on a toy phone)?", scoring: 'no' },
  { id: 5, text: "Does your child follow where you're looking?", scoring: 'no' },
  { id: 6, text: "Does your child place your hand on an object when wanting you to use it?", scoring: 'yes' },
  { id: 7, text: "Does your child bring objects to show you?", scoring: 'no' },
  { id: 8, text: "Does your child wave back when you wave at him/her?", scoring: 'no' },
  { id: 9, text: "Does your child respond when spoken to (not just their name)?", scoring: 'no' },
  { id: 10, text: "Does your child walk without holding onto anything?", scoring: 'no' },
  { id: 11, text: "Has your child ever been unusually sensitive to noises?", scoring: 'yes' },
  { id: 12, text: "Does your child smile in response to your face or your smile?", scoring: 'no' },
  { id: 13, text: "Does your child imitate you (e.g., clapping, waving)?", scoring: 'no' },
  { id: 14, text: "Does your child use simple gestures (e.g., waving bye-bye)?", scoring: 'no' },
  { id: 15, text: "Does your child seem interested in other children?", scoring: 'no' },
]

function getInterpretation(score) {
  if (score <= 2) {
    return {
      level: 'Low Risk',
      colorClass: 'var(--clr-success-text)',
      bgClass: 'var(--clr-success-bg)',
      borderClass: 'var(--clr-success-border)',
      icon: '✅',
      message: 'Based on the quiz responses, the risk level appears low. However, if you have any concerns about your child\'s development, please consult a pediatrician.',
    }
  } else if (score <= 7) {
    return {
      level: 'Medium Risk',
      colorClass: 'var(--clr-warning-text)',
      bgClass: 'var(--clr-warning-bg)',
      borderClass: 'var(--clr-warning-border)',
      icon: '⚠️',
      message: 'Some responses suggest potential areas of concern. We recommend scheduling a follow-up screening with a developmental specialist or pediatrician.',
    }
  } else {
    return {
      level: 'Higher Risk',
      colorClass: 'var(--clr-danger-text)',
      bgClass: 'var(--clr-danger-bg)',
      borderClass: 'var(--clr-danger-border)',
      icon: '🔴',
      message: 'Several responses indicate possible developmental concerns. We strongly recommend consulting a developmental pediatrician or child psychologist for a comprehensive assessment.',
    }
  }
}

export default function ParentQuiz() {
  const [answers, setAnswers] = useState({})
  const [showResults, setShowResults] = useState(false)
  const [currentPage, setCurrentPage] = useState(0)

  const questionsPerPage = 5
  const totalPages = Math.ceil(QUESTIONS.length / questionsPerPage)
  const currentQuestions = QUESTIONS.slice(
    currentPage * questionsPerPage,
    (currentPage + 1) * questionsPerPage
  )

  const handleAnswer = (questionId, answer) => {
    setAnswers(prev => ({ ...prev, [questionId]: answer }))
  }

  const calculateScore = () => {
    let score = 0
    QUESTIONS.forEach(q => {
      const answer = answers[q.id]
      if (!answer) return
      if (q.scoring === 'yes' && answer === 'yes') score++
      if (q.scoring === 'no' && answer === 'no') score++
    })
    return score
  }

  const answeredAll = QUESTIONS.every(q => answers[q.id])
  const progress = (Object.keys(answers).length / QUESTIONS.length) * 100

  const handleSubmit = () => {
    if (answeredAll) setShowResults(true)
  }

  const handleReset = () => {
    setAnswers({})
    setShowResults(false)
    setCurrentPage(0)
  }

  const score = calculateScore()
  const interpretation = getInterpretation(score)

  return (
    <div>
      {/* Section Header */}
      <div style={{ textAlign: 'center', marginBottom: '40px' }}>
        <h2 className="section-title">Parent Screening Quiz</h2>
        <p className="section-subtitle">
          Behavioral questionnaire based on M-CHAT-R for initial screening
        </p>
      </div>

      <AnimatePresence mode="wait">
        {!showResults ? (
          <motion.div
            key="quiz"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
          >
            {/* Progress Bar */}
            <div className="premium-card" style={{ padding: '24px', marginBottom: '24px' }}>
              <div style={{
                display: 'flex',
                justifyContent: 'space-between',
                alignItems: 'center',
                marginBottom: '12px',
              }}>
                <span style={{ color: 'var(--clr-text-muted)', fontSize: '0.85rem', fontWeight: 600 }}>
                  Progress: {Object.keys(answers).length} / {QUESTIONS.length}
                </span>
                <span style={{ color: 'var(--clr-accent)', fontSize: '0.85rem', fontWeight: 700 }}>
                  {Math.round(progress)}%
                </span>
              </div>
              <div style={{
                height: '6px',
                borderRadius: '3px',
                background: 'var(--clr-divider)',
                overflow: 'hidden',
              }}>
                <motion.div
                  animate={{ width: `${progress}%` }}
                  transition={{ duration: 0.4 }}
                  style={{
                    height: '100%',
                    borderRadius: '3px',
                    background: 'var(--clr-accent)',
                  }}
                />
              </div>
            </div>

            {/* Questions */}
            <div className="premium-card" style={{ padding: '32px' }}>
              {currentQuestions.map((q, idx) => (
                <motion.div
                  key={q.id}
                  initial={{ opacity: 0, x: -10 }}
                  animate={{ opacity: 1, x: 0 }}
                  transition={{ delay: idx * 0.05 }}
                  style={{
                    padding: '24px 0',
                    borderBottom: idx < currentQuestions.length - 1
                      ? '1px solid var(--clr-divider)' : 'none',
                  }}
                >
                  <p style={{
                    fontWeight: 500,
                    fontSize: '1.05rem',
                    marginBottom: '16px',
                    color: 'var(--clr-primary)',
                    lineHeight: 1.5,
                  }}>
                    <span style={{ color: 'var(--clr-text-light)', marginRight: '8px', fontSize: '0.9rem' }}>{q.id}.</span>
                    {q.text}
                  </p>
                  <div style={{ display: 'flex', gap: '12px', maxWidth: '400px' }}>
                    <button
                      className={`quiz-option ${answers[q.id] === 'yes' ? 'selected' : ''}`}
                      onClick={() => handleAnswer(q.id, 'yes')}
                    >
                      Yes
                    </button>
                    <button
                      className={`quiz-option ${answers[q.id] === 'no' ? 'selected' : ''}`}
                      onClick={() => handleAnswer(q.id, 'no')}
                    >
                      No
                    </button>
                  </div>
                </motion.div>
              ))}

              {/* Pagination */}
              <div style={{
                display: 'flex',
                justifyContent: 'space-between',
                alignItems: 'center',
                marginTop: '16px',
                paddingTop: '24px',
                borderTop: '1px solid var(--clr-border)',
              }}>
                <button
                  className="btn-secondary"
                  onClick={() => setCurrentPage(p => Math.max(0, p - 1))}
                  disabled={currentPage === 0}
                  style={{
                    opacity: currentPage === 0 ? 0.3 : 1,
                    padding: '10px 20px',
                  }}
                >
                  Previous
                </button>

                <span style={{ color: 'var(--clr-text-light)', fontSize: '0.85rem', fontWeight: 500 }}>
                  Page {currentPage + 1} of {totalPages}
                </span>

                {currentPage < totalPages - 1 ? (
                  <button
                    className="btn-secondary"
                    onClick={() => setCurrentPage(p => p + 1)}
                    style={{ padding: '10px 20px' }}
                  >
                    Next
                  </button>
                ) : (
                  <button
                    className="btn-primary"
                    onClick={handleSubmit}
                    disabled={!answeredAll}
                    style={{
                      opacity: answeredAll ? 1 : 0.5,
                      padding: '10px 24px',
                    }}
                  >
                    View Results
                  </button>
                )}
              </div>
            </div>
          </motion.div>
        ) : (
          <motion.div
            key="results"
            initial={{ opacity: 0, scale: 0.95 }}
            animate={{ opacity: 1, scale: 1 }}
            exit={{ opacity: 0 }}
          >
            {/* Score Card */}
            <div className="premium-card" style={{
              padding: '48px 32px',
              textAlign: 'center',
              marginBottom: '24px',
              border: `1px solid ${interpretation.borderClass}`,
              background: interpretation.bgClass,
            }}>
              <div style={{ fontSize: '48px', marginBottom: '16px' }}>
                {interpretation.icon}
              </div>
              <h3 style={{
                fontSize: '1.75rem',
                fontWeight: 800,
                color: interpretation.colorClass,
                marginBottom: '8px',
                letterSpacing: '-0.02em',
              }}>
                {interpretation.level}
              </h3>
              <p style={{
                color: 'var(--clr-primary)',
                fontSize: '1.1rem',
                marginBottom: '24px',
                fontWeight: 500,
              }}>
                Score: <strong>{score}</strong> out of {QUESTIONS.length}
              </p>

              <p style={{
                color: 'var(--clr-text-muted)',
                fontSize: '0.95rem',
                maxWidth: '550px',
                margin: '0 auto',
                lineHeight: 1.6,
              }}>
                {interpretation.message}
              </p>
            </div>

            {/* Action Buttons */}
            <div style={{ display: 'flex', justifyContent: 'center', gap: '16px', marginTop: '24px' }}>
              <button className="btn-secondary" onClick={handleReset}>
                Retake Quiz
              </button>
              <button className="btn-primary" onClick={() => {
                document.getElementById('analysis-section')?.scrollIntoView({ behavior: 'smooth' })
              }}>
                Start AI Analysis
              </button>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}
