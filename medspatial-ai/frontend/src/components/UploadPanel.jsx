/**
 * MedSpatial AI — UploadPanel (Redesigned)
 * Minimal clinical light theme · Drag-and-drop DICOM upload with progress tracking.
 */

import React, { useState, useCallback } from 'react';
import { useDropzone } from 'react-dropzone';
import { uploadDicomFiles, getScan } from '../services/api';

/* ─── design tokens ────────────────────────────────────────────────────── */
const T = {
  // surface
  bg:          '#FAFAFA',
  card:        '#FFFFFF',
  // borders
  border:      '#E4E7ED',
  borderFocus: '#3B82F6',
  borderErr:   '#F87171',
  // text
  textPrimary: '#111827',
  textSecond:  '#6B7280',
  textMuted:   '#9CA3AF',
  // accent
  accent:      '#3B82F6',
  accentLight: '#EFF6FF',
  accentMid:   '#BFDBFE',
  // status
  green:       '#10B981',
  greenLight:  '#ECFDF5',
  redLight:    '#FEF2F2',
  redText:     '#DC2626',
  // type scale
  mono:        "'JetBrains Mono', 'Fira Code', monospace",
  sans:        "'Outfit', 'DM Sans', system-ui, sans-serif",
  // radii
  radius:      '10px',
  radiusSm:    '6px',
  // shadow
  shadow:      '0 1px 3px rgba(0,0,0,0.06), 0 1px 2px rgba(0,0,0,0.04)',
  shadowFocus: '0 0 0 3px rgba(59,130,246,0.15)',
};

/* ─── tiny keyframes injected once ─────────────────────────────────────── */
const KEYFRAMES = `
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

@keyframes _up-spin  { to { transform: rotate(360deg); } }
@keyframes _up-pulse { 0%,100% { opacity:1 } 50% { opacity:.5 } }
@keyframes _up-slide { from { transform: scaleX(0); } to { transform: scaleX(1); } }
@keyframes _up-in    { from { opacity:0; transform: translateY(4px) } to { opacity:1; transform:none } }
`;

let _injected = false;
function injectKeyframes() {
  if (_injected || typeof document === 'undefined') return;
  const s = document.createElement('style');
  s.textContent = KEYFRAMES;
  document.head.appendChild(s);
  _injected = true;
}

/* ─── sub-components ────────────────────────────────────────────────────── */

function UploadIcon({ size = 32, color = T.textMuted }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none"
      stroke={color} strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
      <path d="M4 16v2a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-2" />
      <polyline points="16 12 12 8 8 12" />
      <line x1="12" y1="8" x2="12" y2="20" />
    </svg>
  );
}

function CheckIcon({ size = 20, color = T.green }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none"
      stroke={color} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <polyline points="20 6 9 17 4 12" />
    </svg>
  );
}

function Spinner({ size = 20 }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none"
      stroke={T.accent} strokeWidth="2.5" strokeLinecap="round"
      style={{ animation: '_up-spin 0.8s linear infinite' }}>
      <circle cx="12" cy="12" r="10" strokeOpacity="0.2" />
      <path d="M12 2a10 10 0 0 1 10 10" />
    </svg>
  );
}

function AlertIcon({ size = 14, color = T.redText }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none"
      stroke={color} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <circle cx="12" cy="12" r="10" />
      <line x1="12" y1="8" x2="12" y2="12" />
      <line x1="12" y1="16" x2="12.01" y2="16" />
    </svg>
  );
}

function FileIcon({ size = 14, color = T.accent }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none"
      stroke={color} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
      <polyline points="14 2 14 8 20 8" />
    </svg>
  );
}

/* ─── progress bar ──────────────────────────────────────────────────────── */
function ProgressBar({ progress }) {
  return (
    <div style={{
      width: '100%',
      height: 3,
      background: T.accentMid,
      borderRadius: 99,
      overflow: 'hidden',
    }}>
      <div style={{
        height: '100%',
        width: `${progress}%`,
        background: `linear-gradient(90deg, ${T.accent} 0%, #60A5FA 100%)`,
        borderRadius: 99,
        transition: 'width 0.25s ease',
        transformOrigin: 'left',
      }} />
    </div>
  );
}

/* ─── main component ────────────────────────────────────────────────────── */
export default function UploadPanel({ onUploadComplete }) {
  injectKeyframes();

  const [uploading, setUploading] = useState(false);
  const [progress,  setProgress]  = useState(0);
  const [error,     setError]     = useState(null);
  const [fileCount, setFileCount] = useState(0);
  const [done,      setDone]      = useState(false);

  const onDrop = useCallback(async (acceptedFiles) => {
    if (acceptedFiles.length === 0) return;

    setUploading(true);
    setFileCount(acceptedFiles.length);
    setProgress(0);
    setError(null);
    setDone(false);

    try {
      const result = await uploadDicomFiles(acceptedFiles, (pct) => setProgress(pct));
      const scan   = await getScan(result.scan_id);
      onUploadComplete(scan);
      setProgress(100);
      setDone(true);

      setTimeout(() => {
        setUploading(false);
        setDone(false);
        setProgress(0);
        setFileCount(0);
      }, 2000);
    } catch (err) {
      console.error('Upload failed:', err);
      setError(err.response?.data?.detail || 'Upload failed. Please try again.');
      setUploading(false);
    }
  }, [onUploadComplete]);

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: {
      'application/dicom':      ['.dcm', '.dicom'],
      'application/octet-stream': ['.dcm'],
    },
    multiple: true,
    disabled: uploading,
  });

  /* ── zone border / background based on state ── */
  const zoneBorder = done
    ? `1.5px solid ${T.green}`
    : isDragActive
      ? `1.5px solid ${T.accent}`
      : `1.5px dashed ${T.border}`;

  const zoneBackground = done
    ? T.greenLight
    : isDragActive
      ? T.accentLight
      : T.card;

  const zoneShadow = isDragActive ? T.shadowFocus : 'none';

  return (
    <section style={{ fontFamily: T.sans, padding: 20,border: 2, borderColor:'black'}}>

      {/* ── section label ── */}
      <div style={{
        display:        'flex',
        alignItems:     'center',
        gap:            6,
        marginBottom:   12,
      }}>
        <span style={{
          fontSize:     11,
          fontWeight:   600,
          letterSpacing: '0.08em',
          textTransform: 'uppercase',
          color:        T.textMuted,
        }}>
          DICOM Upload
        </span>
        {/* <div style={{
          flex:       1,
          height:     1,
          background: T.border,
        }} /> */}
      </div>

      {/* ── drop zone ── */}
      <div
        {...getRootProps()}
        style={{
          position:       'relative',
          borderRadius:   T.radius,
          border:         zoneBorder,
          background:     zoneBackground,
          boxShadow:      zoneShadow,
          cursor:         uploading ? 'default' : 'pointer',
          transition:     'border-color 0.18s ease, background 0.18s ease, box-shadow 0.18s ease',
          overflow:       'hidden',
          padding:        uploading ? '18px 20px' : '28px 20px',
        }}
      >
        <input {...getInputProps()} />

        {/* uploading state */}
        {uploading && (
          <div style={{
            animation: '_up-in 0.2s ease',
          }}>
            {/* status row */}
            <div style={{
              display:        'flex',
              alignItems:     'center',
              justifyContent: 'space-between',
              marginBottom:   10,
            }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                {done
                  ? <CheckIcon size={18} />
                  : <Spinner size={18} />}
                <span style={{
                  fontSize:   13,
                  fontWeight: 500,
                  color:      done ? T.green : T.textPrimary,
                }}>
                  {done ? 'Scan ready' : 'Uploading…'}
                </span>
              </div>

              {/* progress percentage */}
              <span style={{
                fontFamily: T.mono,
                fontSize:   12,
                fontWeight: 500,
                color:      done ? T.green : T.accent,
                minWidth:   36,
                textAlign:  'right',
              }}>
                {Math.round(progress)}%
              </span>
            </div>

            <ProgressBar progress={progress} />

            {/* file count hint */}
            {fileCount > 0 && !done && (
              <div style={{
                display:    'flex',
                alignItems: 'center',
                gap:        5,
                marginTop:  8,
              }}>
                <FileIcon size={12} color={T.textMuted} />
                <span style={{ fontSize: 11, color: T.textMuted }}>
                  {fileCount} file{fileCount !== 1 ? 's' : ''} selected
                </span>
              </div>
            )}
          </div>
        )}

        {/* idle / drag state */}
        {!uploading && (
          <div style={{
            display:        'flex',
            flexDirection:  'column',
            alignItems:     'center',
            gap:            10,
            animation:      '_up-in 0.2s ease',
          }}>
            {/* icon container */}
            <div style={{
              width:          44,
              height:         44,
              borderRadius:   '50%',
              background:     isDragActive ? T.accentMid : '#F3F4F6',
              display:        'flex',
              alignItems:     'center',
              justifyContent: 'center',
              transition:     'background 0.18s ease',
            }}>
              <UploadIcon
                size={20}
                color={isDragActive ? T.accent : T.textMuted}
              />
            </div>

            {/* text */}
            <div style={{ textAlign: 'center' }}>
              <p style={{
                margin:     0,
                fontSize:   13,
                fontWeight: 500,
                color:      isDragActive ? T.accent : T.textPrimary,
              }}>
                {isDragActive ? 'Release to upload' : 'Drop DICOM files here'}
              </p>
              <p style={{
                margin:     '4px 0 0',
                fontSize:   11,
                color:      T.textMuted,
                letterSpacing: '0.01em',
              }}>
                or <span style={{ color: T.accent, fontWeight: 500 }}>browse files</span>
                {' '}· .dcm / .dicom
              </p>
            </div>

            {/* badge strip */}
            <div style={{
              display:    'flex',
              gap:        6,
              marginTop:  2,
            }}>
              {['Multi-file', 'DICOM 3.0', 'Encrypted transit'].map(tag => (
                <span key={tag} style={{
                  fontSize:       10,
                  fontWeight:     500,
                  letterSpacing:  '0.03em',
                  color:          T.textMuted,
                  background:     '#F3F4F6',
                  borderRadius:   4,
                  padding:        '2px 7px',
                }}>
                  {tag}
                </span>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* ── error banner ── */}
      {error && (
        <div style={{
          display:        'flex',
          alignItems:     'flex-start',
          gap:            8,
          marginTop:      8,
          padding:        '9px 12px',
          background:     T.redLight,
          border:         `1px solid #FECACA`,
          borderRadius:   T.radiusSm,
          animation:      '_up-in 0.2s ease',
        }}>
          <div style={{ marginTop: 1, flexShrink: 0 }}>
            <AlertIcon />
          </div>
          <p style={{
            margin:     0,
            fontSize:   12,
            color:      T.redText,
            lineHeight: 1.5,
          }}>
            {error}
          </p>
        </div>
      )}
    </section>
  );
}