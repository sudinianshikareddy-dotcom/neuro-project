import { useCallback } from 'react'
import { useDropzone } from 'react-dropzone'
import { motion, AnimatePresence } from 'framer-motion'

/**
 * FileUpload — Clean, minimal drag-and-drop.
 */
export default function FileUpload({ accept, label, file, onFileSelect, icon = '📁' }) {
  const onDrop = useCallback((acceptedFiles) => {
    if (acceptedFiles.length > 0) {
      onFileSelect(acceptedFiles[0])
    }
  }, [onFileSelect])

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept,
    maxFiles: 1,
    multiple: false,
  })

  return (
    <motion.div
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.4 }}
    >
      <div
        {...getRootProps()}
        className={`upload-zone ${isDragActive ? 'upload-zone-active' : ''}`}
        style={{
          ...(file && {
            borderColor: 'var(--clr-success-border)',
            background: 'var(--clr-success-bg)',
          }),
        }}
      >
        <input {...getInputProps()} />

        <AnimatePresence mode="wait">
          {file ? (
            <motion.div
              key="file-info"
              initial={{ opacity: 0, scale: 0.95 }}
              animate={{ opacity: 1, scale: 1 }}
              exit={{ opacity: 0, scale: 0.95 }}
            >
              <div style={{ fontSize: '36px', marginBottom: '8px' }}>✅</div>
              <p style={{ fontWeight: 600, color: 'var(--clr-success-text)', fontSize: '1rem' }}>
                {file.name}
              </p>
              <p style={{ color: 'var(--clr-text-muted)', fontSize: '0.8rem', marginTop: '4px' }}>
                {(file.size / (1024 * 1024)).toFixed(2)} MB — Click to replace
              </p>
            </motion.div>
          ) : (
            <motion.div
              key="upload-prompt"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
            >
              <div style={{ fontSize: '36px', marginBottom: '8px' }}>{icon}</div>
              <p style={{ fontWeight: 500, color: 'var(--clr-primary)', fontSize: '1rem' }}>
                {isDragActive ? 'Drop here' : label}
              </p>
              <p style={{ color: 'var(--clr-text-light)', fontSize: '0.85rem', marginTop: '4px' }}>
                Drag & drop or click to browse
              </p>
            </motion.div>
          )}
        </AnimatePresence>
      </div>
    </motion.div>
  )
}
