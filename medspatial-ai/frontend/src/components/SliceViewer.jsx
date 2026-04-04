/**
 * TriNetra — Slice Viewer (Redesigned)
 * Dark medical canvas · teal accent · axial / coronal / sagittal navigation.
 */

import React, { useState, useEffect, useCallback, useRef } from 'react';
import { getSlice } from '../services/api';

/* ─── design tokens ───────────────────────────────────────────────────── */
const T = {
  /* light shell */
  card:        '#FFFFFF',
  bg:          '#F7F9FC',
  border:      '#E4E7ED',
  textPrimary: '#111827',
  textSecond:  '#6B7280',
  textMuted:   '#9CA3AF',
  shadow:      '0 1px 3px rgba(0,0,0,0.07), 0 1px 2px rgba(0,0,0,0.04)',
  /* dark viewer canvas */
  canvasBg:    '#080E18',
  canvasBg2:   '#0D1520',
  /* teal accent — medical display standard */
  teal:        '#007B62',
  tealLight:   '#E6F4F1',
  tealMid:     '#A7D8CF',
  tealDim:     'rgba(0,123,98,0.18)',
  /* type */
  mono:        "'JetBrains Mono', 'Fira Code', monospace",
  sans:        "'Outfit', 'DM Sans', system-ui, sans-serif",
  radius:      '10px',
  radiusSm:    '6px',
};

/* ─── keyframes ───────────────────────────────────────────────────────── */
const KF = `
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

@keyframes _sv-spin  { to { transform: rotate(360deg); } }
@keyframes _sv-in    { from { opacity:0; transform:translateY(5px) } to { opacity:1; transform:none } }
@keyframes _sv-img   { from { opacity:0 } to { opacity:1 } }
@keyframes _sv-scan  {
  0%   { top: 0%;   opacity: .6; }
  100% { top: 100%; opacity: 0;  }
}

/* slider — webkit */
input[type=range].sv-slider {
  -webkit-appearance: none;
  appearance: none;
  width: 100%;
  height: 3px;
  border-radius: 99px;
  background: ${T.border};
  outline: none;
  cursor: pointer;
}
input[type=range].sv-slider::-webkit-slider-thumb {
  -webkit-appearance: none;
  appearance: none;
  width: 15px;
  height: 15px;
  border-radius: 50%;
  background: ${T.teal};
  border: 2.5px solid ${T.card};
  box-shadow: 0 1px 4px rgba(0,123,98,0.4);
  transition: transform 0.15s ease;
}
input[type=range].sv-slider:hover::-webkit-slider-thumb { transform: scale(1.2); }
input[type=range].sv-slider::-moz-range-thumb {
  width: 15px; height: 15px;
  border-radius: 50%;
  background: ${T.teal};
  border: 2.5px solid ${T.card};
  box-shadow: 0 1px 4px rgba(0,123,98,0.4);
}
/* tinted fill on left side of thumb */
input[type=range].sv-slider::-webkit-slider-runnable-track { border-radius: 99px; }
`;

let _kfInjected = false;
function injectKf() {
  if (_kfInjected || typeof document === 'undefined') return;
  const s = document.createElement('style');
  s.textContent = KF;
  document.head.appendChild(s);
  _kfInjected = true;
}

/* ─── axis config ─────────────────────────────────────────────────────── */
const AXES = [
  { key: 'axial',    label: 'Axial',    short: 'AX', dimKey: 'x' },
  { key: 'coronal',  label: 'Coronal',  short: 'CO', dimKey: 'y' },
  { key: 'sagittal', label: 'Sagittal', short: 'SA', dimKey: 'z' },
];

/* ─── helpers ─────────────────────────────────────────────────────────── */
function Spinner() {
  return (
    <svg width={22} height={22} viewBox="0 0 24 24" fill="none"
      stroke={T.teal} strokeWidth="2.5" strokeLinecap="round"
      style={{ animation: '_sv-spin 0.75s linear infinite' }}>
      <circle cx="12" cy="12" r="10" strokeOpacity="0.2" />
      <path d="M12 2a10 10 0 0 1 10 10" />
    </svg>
  );
}

/* ─── empty state ─────────────────────────────────────────────────────── */
function EmptyState() {
  return (
    <div style={{
      fontFamily:     T.sans,
      borderRadius:   T.radius,
      border:         `1px dashed ${T.border}`,
      background:     T.bg,
      padding:        '20px 16px',
      display:        'flex',
      flexDirection:  'column',
      alignItems:     'center',
      gap:             8,
      textAlign:      'center',
    }}>
      {/* slice stack illustration */}
      <svg width={36} height={36} viewBox="0 0 36 36" fill="none">
        <rect x="4"  y="22" width="28" height="5" rx="2" fill={T.border} />
        <rect x="4"  y="15" width="28" height="5" rx="2" fill={T.border} opacity=".7" />
        <rect x="4"  y="8"  width="28" height="5" rx="2" fill={T.tealMid} opacity=".5" />
      </svg>
      <p style={{ margin: 0, fontSize: 12, fontWeight: 500, color: T.textSecond }}>
        No scan loaded
      </p>
      <p style={{ margin: 0, fontSize: 11, color: T.textMuted, lineHeight: 1.4 }}>
        Reconstruct a scan to<br />navigate 2D slices
      </p>
    </div>
  );
}

/* ─── canvas overlay — axis + position readout ────────────────────────── */
function CanvasOverlay({ axis, sliceIndex, totalSlices, loading }) {
  const axCfg = AXES.find(a => a.key === axis);
  const pct   = totalSlices > 0 ? Math.round((sliceIndex / (totalSlices - 1)) * 100) : 0;

  return (
    <>
      {/* top-left: axis badge */}
      <div style={{
        position:      'absolute',
        top:            8,
        left:           8,
        display:       'flex',
        alignItems:    'center',
        gap:            5,
        background:    'rgba(8,14,24,0.75)',
        border:        `1px solid ${T.teal}44`,
        borderRadius:   5,
        padding:       '3px 8px',
        backdropFilter:'blur(4px)',
      }}>
        <span style={{
          width: 6, height: 6,
          borderRadius: '50%',
          background: T.teal,
          flexShrink: 0,
        }} />
        <span style={{
          fontFamily:    T.mono,
          fontSize:       10,
          fontWeight:     500,
          color:          T.teal,
          letterSpacing: '0.07em',
        }}>
          {axCfg?.short}
        </span>
      </div>

      {/* top-right: position readout */}
      <div style={{
        position:      'absolute',
        top:            8,
        right:          8,
        background:    'rgba(8,14,24,0.75)',
        border:        `1px solid rgba(255,255,255,0.07)`,
        borderRadius:   5,
        padding:       '3px 8px',
        backdropFilter:'blur(4px)',
      }}>
        <span style={{
          fontFamily:    T.mono,
          fontSize:       10,
          color:         'rgba(255,255,255,0.55)',
          letterSpacing: '0.05em',
        }}>
          {String(sliceIndex).padStart(3, '0')}
          <span style={{ opacity: .4 }}> / </span>
          {String(totalSlices).padStart(3, '0')}
        </span>
      </div>

      {/* bottom-left: depth % */}
      <div style={{
        position:    'absolute',
        bottom:       8,
        left:         8,
        background:  'rgba(8,14,24,0.6)',
        borderRadius: 4,
        padding:     '2px 7px',
      }}>
        <span style={{
          fontFamily: T.mono,
          fontSize:    9,
          color:      `${T.teal}BB`,
        }}>
          {pct}% depth
        </span>
      </div>

      {/* loading shimmer bar */}
      {loading && (
        <div style={{
          position:   'absolute',
          top:         0, left: 0, right: 0,
          height:      2,
          background: `linear-gradient(90deg, transparent, ${T.teal}, transparent)`,
          animation:  '_sv-scan 1s ease-in-out infinite',
          opacity:     0.8,
        }} />
      )}
    </>
  );
}

/* ═══════════════════════════════════════════════════════════════════════ */
/*  Main Component                                                          */
/* ═══════════════════════════════════════════════════════════════════════ */

export default function SliceViewer({ scanId, volumeDimensions }) {
  injectKf();

  const [axis,       setAxis]       = useState('axial');
  const [sliceIndex, setSliceIndex] = useState(0);
  const [sliceData,  setSliceData]  = useState(null);
  const [totalSlices,setTotalSlices]= useState(0);
  const [loading,    setLoading]    = useState(false);
  const [imgLoaded,  setImgLoaded]  = useState(false);

  const axCfg  = AXES.find(a => a.key === axis);
  const maxSlice = volumeDimensions
    ? (volumeDimensions[axCfg.dimKey] ?? 100) - 1
    : 100;

  /* ── fetch slice ── */
  const fetchSlice = useCallback(async () => {
    if (!scanId) return;
    setLoading(true);
    setImgLoaded(false);
    try {
      const data = await getSlice(scanId, axis, sliceIndex);
      setSliceData(data.image_data);
      setTotalSlices(data.total_slices);
    } catch (e) {
      console.error('Slice fetch:', e);
    }
    setLoading(false);
  }, [scanId, axis, sliceIndex]);

  useEffect(() => { fetchSlice(); }, [fetchSlice]);

  /* ── reset index on axis change ── */
  useEffect(() => {
    setSliceIndex(Math.floor(maxSlice / 2));
  }, [axis, maxSlice]);

  /* ── keyboard arrow navigation ── */
  const containerRef = useRef(null);
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const onKey = (e) => {
      if (e.key === 'ArrowUp' || e.key === 'ArrowRight')
        setSliceIndex(i => Math.min(i + 1, maxSlice));
      if (e.key === 'ArrowDown' || e.key === 'ArrowLeft')
        setSliceIndex(i => Math.max(i - 1, 0));
    };
    el.addEventListener('keydown', onKey);
    return () => el.removeEventListener('keydown', onKey);
  }, [maxSlice]);

  if (!scanId || !volumeDimensions) {
    return (
      <section style={{ fontFamily: T.sans }}>
        <SectionLabel />
        <EmptyState />
      </section>
    );
  }

  return (
    <section
      ref={containerRef}
      tabIndex={0}
      style={{
        fontFamily: T.sans,
        outline:    'none',
        animation:  '_sv-in 0.2s ease',
      }}
    >
      <SectionLabel />

      {/* ── viewer card ── */}
      <div style={{
        borderRadius: T.radius,
        border:       `1px solid ${T.border}`,
        overflow:     'hidden',
        boxShadow:    T.shadow,
        background:   T.card,
      }}>

        {/* ── dark canvas area ── */}
        <div style={{
          position:   'relative',
          width:      '100%',
          aspectRatio: '1 / 1',
          background: `linear-gradient(145deg, ${T.canvasBg} 0%, ${T.canvasBg2} 100%)`,
          display:    'flex',
          alignItems: 'center',
          justifyContent: 'center',
          overflow:   'hidden',
        }}>
          {sliceData ? (
            <img
              src={`data:image/png;base64,${sliceData}`}
              alt={`${axis} slice ${sliceIndex}`}
              onLoad={() => setImgLoaded(true)}
              style={{
                width:     '100%',
                height:    '100%',
                objectFit: 'contain',
                filter:    'contrast(1.08) brightness(1.02)',
                opacity:    imgLoaded ? 1 : 0,
                transition:'opacity 0.18s ease',
              }}
            />
          ) : (
            <div style={{
              display:        'flex',
              flexDirection:  'column',
              alignItems:     'center',
              gap:             8,
            }}>
              {loading
                ? <Spinner />
                : (
                  <span style={{ fontSize: 11, color: 'rgba(255,255,255,0.25)' }}>
                    No slice data
                  </span>
                )
              }
            </div>
          )}

          {/* overlays */}
          <CanvasOverlay
            axis={axis}
            sliceIndex={sliceIndex}
            totalSlices={totalSlices}
            loading={loading && !!sliceData}
          />

          {/* crosshair reticle */}
          <div style={{
            position:       'absolute',
            top:             '50%', left: '50%',
            transform:      'translate(-50%,-50%)',
            width:           20, height: 20,
            pointerEvents:  'none',
            opacity:         0.2,
          }}>
            <div style={{ position:'absolute', top:'50%', left:0, right:0, height:1, background:T.teal }} />
            <div style={{ position:'absolute', left:'50%', top:0, bottom:0, width:1, background:T.teal }} />
          </div>
        </div>

        {/* ── controls strip ── */}
        <div style={{
          padding:    '10px 12px 12px',
          background:  T.bg,
          borderTop:  `1px solid ${T.border}`,
          display:    'flex',
          flexDirection: 'column',
          gap:          10,
        }}>

          {/* axis tabs */}
          <div style={{
            display:         'grid',
            gridTemplateColumns: 'repeat(3, 1fr)',
            gap:              4,
          }}>
            {AXES.map(ax => {
              const active = axis === ax.key;
              return (
                <button
                  key={ax.key}
                  onClick={() => setAxis(ax.key)}
                  style={{
                    padding:       '5px 0',
                    borderRadius:   T.radiusSm,
                    border:        `1px solid ${active ? T.teal : T.border}`,
                    background:    active ? T.tealLight : T.card,
                    color:         active ? T.teal : T.textSecond,
                    fontSize:       11,
                    fontWeight:     active ? 600 : 400,
                    fontFamily:     T.sans,
                    cursor:        'pointer',
                    letterSpacing: '0.02em',
                    transition:    'all 0.15s ease',
                  }}
                  onMouseEnter={e => {
                    if (!active) e.currentTarget.style.background = '#F9FAFB';
                  }}
                  onMouseLeave={e => {
                    if (!active) e.currentTarget.style.background = T.card;
                  }}
                >
                  {ax.label}
                </button>
              );
            })}
          </div>

          {/* slider row */}
          <div style={{
            display:    'flex',
            alignItems: 'center',
            gap:         8,
          }}>
            {/* prev arrow */}
            <NavArrow
              dir="prev"
              onClick={() => setSliceIndex(i => Math.max(i - 1, 0))}
              disabled={sliceIndex === 0}
            />

            <div style={{ flex: 1, display: 'flex', flexDirection: 'column', gap: 5 }}>
              <input
                type="range"
                className="sv-slider"
                min={0}
                max={maxSlice || 100}
                value={sliceIndex}
                onChange={e => setSliceIndex(parseInt(e.target.value))}
                style={{
                  /* dynamic tint left of thumb */
                  background: `linear-gradient(to right,
                    ${T.teal} 0%,
                    ${T.teal} ${(sliceIndex / (maxSlice || 1)) * 100}%,
                    ${T.border} ${(sliceIndex / (maxSlice || 1)) * 100}%,
                    ${T.border} 100%)`,
                }}
                aria-label="Slice position"
              />
              {/* tick marks */}
              <div style={{
                display:        'flex',
                justifyContent: 'space-between',
                padding:        '0 1px',
              }}>
                {[0, 25, 50, 75, 100].map(pct => (
                  <span key={pct} style={{
                    fontFamily: T.mono,
                    fontSize:    8,
                    color:       T.textMuted,
                  }}>
                    {Math.round((pct / 100) * maxSlice)}
                  </span>
                ))}
              </div>
            </div>

            {/* next arrow */}
            <NavArrow
              dir="next"
              onClick={() => setSliceIndex(i => Math.min(i + 1, maxSlice))}
              disabled={sliceIndex === maxSlice}
            />
          </div>

          {/* keyboard hint */}
          <p style={{
            margin: 0,
            fontSize: 10,
            color: T.textMuted,
            textAlign: 'center',
          }}>
            ← → arrow keys to navigate · click canvas to focus
          </p>
        </div>
      </div>
    </section>
  );
}

/* ─── section label ───────────────────────────────────────────────────── */
function SectionLabel() {
  return (
    <div style={{
      display:      'flex',
      alignItems:   'center',
      gap:           6,
      marginBottom:  10,
      fontFamily:    T.sans,
    }}>
      <span style={{
        fontSize:      11,
        fontWeight:    600,
        letterSpacing: '0.08em',
        textTransform: 'uppercase',
        color:         T.textMuted,
      }}>
        Slice Viewer
      </span>
      <div style={{ flex: 1, height: 1, background: T.border }} />
    </div>
  );
}

/* ─── nav arrow button ────────────────────────────────────────────────── */
function NavArrow({ dir, onClick, disabled }) {
  const [hov, setHov] = useState(false);
  return (
    <button
      onClick={onClick}
      disabled={disabled}
      onMouseEnter={() => setHov(true)}
      onMouseLeave={() => setHov(false)}
      style={{
        width:          26,
        height:         26,
        borderRadius:    T.radiusSm,
        border:         `1px solid ${T.border}`,
        background:      hov && !disabled ? T.tealLight : T.card,
        cursor:          disabled ? 'not-allowed' : 'pointer',
        display:        'flex',
        alignItems:     'center',
        justifyContent: 'center',
        padding:         0,
        flexShrink:      0,
        opacity:         disabled ? 0.35 : 1,
        transition:     'background 0.14s ease',
      }}
      aria-label={dir === 'prev' ? 'Previous slice' : 'Next slice'}
    >
      <svg width={12} height={12} viewBox="0 0 24 24" fill="none"
        stroke={disabled ? T.textMuted : T.teal}
        strokeWidth="2.5" strokeLinecap="round">
        {dir === 'prev'
          ? <polyline points="15 18 9 12 15 6" />
          : <polyline points="9 18 15 12 9 6" />}
      </svg>
    </button>
  );
}