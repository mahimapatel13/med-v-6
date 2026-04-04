/**
 * TriNetra — Header Component (Patient-Friendly)
 * CT scan icon · "Vision Beyond" tagline · simplified status for patients.
 */

import React from 'react';

/* ─── design tokens ───────────────────────────────────────────────────── */
const T = {
  card:        '#FFFFFF',
  border:      '#E4E7ED',
  accent:      '#3B82F6',
  accentLight: '#EFF6FF',
  accentMid:   '#BFDBFE',
  textPrimary: '#111827',
  textSecond:  '#6B7280',
  textMuted:   '#9CA3AF',
  green:       '#10B981',
  greenLight:  '#ECFDF5',
  amber:       '#F59E0B',
  amberLight:  '#FFFBEB',
  red:         '#EF4444',
  redLight:    '#FEF2F2',
  shadow:      '0 1px 0 #E4E7ED, 0 2px 10px rgba(0,0,0,0.05)',
  mono:        "'JetBrains Mono', 'Fira Code', monospace",
  sans:        "'Outfit', 'DM Sans', system-ui, sans-serif",
};

/* ─── keyframes ───────────────────────────────────────────────────────── */
const KF = `
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

@keyframes _h-in    { from { opacity:0; transform:translateY(-8px) } to { opacity:1; transform:none } }
@keyframes _h-slide { from { opacity:0; transform:translateX(10px)  } to { opacity:1; transform:none } }
@keyframes _h-pulse {
  0%,100% { opacity:1; box-shadow: 0 0 0 0   rgba(245,158,11,0.4); }
  50%     { opacity:.7; box-shadow: 0 0 0 5px rgba(245,158,11,0);   }
}

@media (max-width: 540px) {
  ._h-tagline  { display: none !important; }
  ._h-hrdiv   { display: none !important; }
  ._h-bodypart { display: none !important; }
}
@media (max-width: 380px) {
  ._h-modality { display: none !important; }
}
`;

let _injected = false;
function injectKf() {
  if (_injected || typeof document === 'undefined') return;
  const s = document.createElement('style');
  s.textContent = KF;
  document.head.appendChild(s);
  _injected = true;
}

/* ─── CT Scanner icon (SVG) ───────────────────────────────────────────── */
function CTScanIcon({ size = 38 }) {
  return (
    <svg width={size} height={size} viewBox="0 0 42 42" fill="none"
      xmlns="http://www.w3.org/2000/svg" aria-label="CT scanner">
      {/* outer gantry ring */}
      <circle cx="21" cy="21" r="18" stroke={T.accent} strokeWidth="2" opacity="0.2" />
      {/* mid ring */}
      <circle cx="21" cy="21" r="13" stroke={T.accent} strokeWidth="1.8" opacity="0.45" />
      {/* bore aperture */}
      <circle cx="21" cy="21" r="8.5" stroke={T.accent} strokeWidth="2.2" />
      {/* rotating arc — active quadrant */}
      <path d="M21 12.5 A8.5 8.5 0 0 1 29.5 21"
        stroke={T.accent} strokeWidth="3.2" strokeLinecap="round" />
      {/* patient table entering from right */}
      <rect x="27.5" y="19.5" width="12" height="3" rx="1.5"
        fill={T.accent} opacity="0.5" />
      {/* centre bore dot */}
      <circle cx="21" cy="21" r="2" fill={T.accent} />
    </svg>
  );
}

/* ─── modality labels — human-readable ───────────────────────────────── */
const MODALITY_LABEL = {
  CT:  'CT Scan',
  MRI: 'MRI Scan',
  CR:  'X-Ray',
  DX:  'X-Ray',
  US:  'Ultrasound',
  PT:  'PET Scan',
  NM:  'Nuclear Medicine',
  MG:  'Mammography',
};

/* ─── status config — patient-friendly ──────────────────────────────── */
function resolveStatus(scanStatus, activeScan) {
  if (scanStatus === 'processing') return {
    color:  T.amber,
    bg:     T.amberLight,
    border: '#FDE68A',
    pulse:  true,
    label:  'Analysing your scan…',
  };
  if (scanStatus === 'error') return {
    color:  T.red,
    bg:     T.redLight,
    border: '#FECACA',
    pulse:  false,
    label:  'Something went wrong',
  };
  if (activeScan) return {
    color:  T.green,
    bg:     T.greenLight,
    border: '#A7F3D0',
    pulse:  false,
    label:  'Scan ready',
  };
  return null; // nothing shown when idle
}

/* ─── scan context pill ────────────────────────────────────────────────── */
function ScanContext({ activeScan }) {
  if (!activeScan) return null;

  const modLabel = MODALITY_LABEL[activeScan.modality] || activeScan.modality || 'Scan';
  const bodyPart = activeScan.body_part
    ? activeScan.body_part.charAt(0).toUpperCase() + activeScan.body_part.slice(1).toLowerCase()
    : null;

  return (
    <div style={{
      display:     'flex',
      alignItems:  'center',
      gap:          6,
      background:   T.accentLight,
      border:      `1px solid ${T.accentMid}`,
      borderRadius:  99,
      padding:     '4px 12px',
      animation:   '_h-slide 0.22s ease',
    }}>
      {/* waveform icon */}
      <svg width={13} height={13} viewBox="0 0 24 24" fill="none"
        stroke={T.accent} strokeWidth="2.2" strokeLinecap="round">
        <path d="M2 12h2.5M19.5 12H22M6 7v10M18 7v10M10 4v16M14 4v16" />
      </svg>

      <span className="_h-modality" style={{
        fontFamily: T.sans,
        fontSize:    12,
        fontWeight:  600,
        color:       T.accent,
        whiteSpace: 'nowrap',
      }}>
        {modLabel}
      </span>

      {bodyPart && (
        <>
          <span className="_h-hrdiv" style={{
            width: 1, height: 11,
            background: T.accentMid,
            flexShrink: 0,
          }} />
          <span className="_h-bodypart" style={{
            fontFamily: T.sans,
            fontSize:    12,
            fontWeight:  500,
            color:       T.textPrimary,
            whiteSpace: 'nowrap',
          }}>
            {bodyPart}
          </span>
        </>
      )}
    </div>
  );
}

/* ─── status badge ────────────────────────────────────────────────────── */
function StatusBadge({ scanStatus, activeScan }) {
  const st = resolveStatus(scanStatus, activeScan);
  if (!st) return null;

  return (
    <div style={{
      display:     'flex',
      alignItems:  'center',
      gap:          6,
      background:   st.bg,
      border:      `1px solid ${st.border}`,
      borderRadius:  99,
      padding:     '4px 12px',
      animation:   '_h-slide 0.28s ease',
    }}>
      <span style={{
        width:         7,
        height:        7,
        borderRadius: '50%',
        background:    st.color,
        flexShrink:    0,
        animation:     st.pulse ? '_h-pulse 1.6s ease-in-out infinite' : 'none',
      }} />
      <span style={{
        fontFamily: T.sans,
        fontSize:    12,
        fontWeight:  500,
        color:       st.color,
        whiteSpace: 'nowrap',
      }}>
        {st.label}
      </span>
    </div>
  );
}

/* ─── Header ───────────────────────────────────────────────────────────── */
export default function Header({ scanStatus, activeScan }) {
  injectKf();

  return (
    <header style={{
      position:       'sticky',
      top:             0,
      zIndex:          100,
      display:        'flex',
      alignItems:     'center',
      justifyContent: 'space-between',
      height:          58,
      padding:        '0 20px',
      background:      T.card,
      boxShadow:       T.shadow,
      fontFamily:      T.sans,
      animation:      '_h-in 0.25s ease',
      flexShrink:      0,
    }}>

      {/* ── Brand ───────────────────────────────────────────────────── */}
      <div style={{
        display:    'flex',
        alignItems: 'center',
        gap:         11,
        flexShrink:  0,
      }}>
        <CTScanIcon size={38} />

        <div style={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
          {/* wordmark */}
          <div style={{
            display:    'flex',
            alignItems: 'baseline',
            gap:         1,
            lineHeight:  1,
          }}>
            <span style={{
              fontSize:      18,
              fontWeight:    700,
              color:         T.textPrimary,
              letterSpacing: '-0.025em',
            }}>
              C2
            </span>
            <span style={{
              fontSize:      18,
              fontWeight:    300,
              color:         T.accent,
              letterSpacing: '-0.01em',
            }}>
              Three
            </span>
          </div>

          {/* tagline */}
          <span className="_h-tagline" style={{
            fontSize:      9,
            fontWeight:    500,
            letterSpacing: '0.15em',
            textTransform: 'uppercase',
            color:         T.textMuted,
            lineHeight:    1,
          }}>
            Vision Beyond
          </span>
        </div>
      </div>

      {/* ── Right — context + status ─────────────────────────────────── */}
      <div style={{
        display:        'flex',
        alignItems:     'center',
        gap:             8,
        flexWrap:       'wrap',
        justifyContent: 'flex-end',
      }}>
        <ScanContext activeScan={activeScan} />
        <StatusBadge scanStatus={scanStatus} activeScan={activeScan} />
      </div>
    </header>
  );
}