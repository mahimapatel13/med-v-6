/**
 * TriNetra — Layer Controls (Redesigned)
 * Clinical light theme · SVG tissue icons · smooth toggle + opacity controls.
 */

import React, { useState } from 'react';

/* ─── design tokens ───────────────────────────────────────────────────── */
const T = {
  card:        '#FFFFFF',
  bg:          '#F7F9FC',
  border:      '#E4E7ED',
  borderFocus: '#3B82F6',
  textPrimary: '#111827',
  textSecond:  '#6B7280',
  textMuted:   '#9CA3AF',
  accent:      '#3B82F6',
  accentLight: '#EFF6FF',
  accentMid:   '#BFDBFE',
  shadow:      '0 1px 3px rgba(0,0,0,0.07), 0 1px 2px rgba(0,0,0,0.04)',
  mono:        "'JetBrains Mono', 'Fira Code', monospace",
  sans:        "'Outfit', 'DM Sans', system-ui, sans-serif",
  radius:      '10px',
  radiusSm:    '6px',
};

/* ─── keyframes ───────────────────────────────────────────────────────── */
const KF = `
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

@keyframes _lc-in    { from { opacity:0; transform:translateY(4px) } to { opacity:1; transform:none } }
@keyframes _lc-check { 0% { transform:scale(.8) } 60% { transform:scale(1.15) } 100% { transform:scale(1) } }

/* layer opacity slider */
input[type=range].lc-slider {
  -webkit-appearance: none;
  appearance: none;
  height: 3px;
  border-radius: 99px;
  outline: none;
  cursor: pointer;
  width: 100%;
}
input[type=range].lc-slider::-webkit-slider-thumb {
  -webkit-appearance: none;
  appearance: none;
  width: 12px; height: 12px;
  border-radius: 50%;
  background: var(--lc-thumb, #3B82F6);
  border: 2px solid #fff;
  box-shadow: 0 1px 3px rgba(0,0,0,0.2);
  transition: transform .15s ease;
}
input[type=range].lc-slider:hover::-webkit-slider-thumb { transform: scale(1.25); }
input[type=range].lc-slider:disabled { opacity: .4; cursor: not-allowed; }
input[type=range].lc-slider:disabled::-webkit-slider-thumb { transform: none; }
input[type=range].lc-slider::-moz-range-thumb {
  width:12px; height:12px; border-radius:50%;
  background: #3B82F6; border:2px solid #fff;
  box-shadow: 0 1px 3px rgba(0,0,0,0.2);
}
`;

let _kfInjected = false;
function injectKf() {
  if (_kfInjected || typeof document === 'undefined') return;
  const s = document.createElement('style');
  s.textContent = KF;
  document.head.appendChild(s);
  _kfInjected = true;
}

/* ─── tissue SVG icons ────────────────────────────────────────────────── */
const TissueIcon = {
  primary: ({ color, size = 16 }) => (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none"
      stroke={color} strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
      <path d="M21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16z"/>
      <polyline points="3.27 6.96 12 12.01 20.73 6.96"/>
      <line x1="12" y1="22.08" x2="12" y2="12"/>
    </svg>
  ),
  bone: ({ color, size = 16 }) => (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none"
      stroke={color} strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
      <path d="M18.5 5.5a3 3 0 0 0-4.24 0L5.5 14.26a3 3 0 1 0 4.24 4.24l8.76-8.76a3 3 0 0 0 0-4.24z"/>
      <circle cx="5" cy="19" r="1.5" fill={color} stroke="none"/>
      <circle cx="19" cy="5" r="1.5" fill={color} stroke="none"/>
    </svg>
  ),
  soft_tissue: ({ color, size = 16 }) => (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none"
      stroke={color} strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
      <path d="M20.84 4.61a5.5 5.5 0 0 0-7.78 0L12 5.67l-1.06-1.06a5.5 5.5 0 0 0-7.78 7.78l1.06 1.06L12 21.23l7.78-7.78 1.06-1.06a5.5 5.5 0 0 0 0-7.78z"/>
    </svg>
  ),
  air: ({ color, size = 16 }) => (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none"
      stroke={color} strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
      <path d="M9 18c0 1.1.9 2 2 2h2a2 2 0 0 0 0-4H4"/>
      <path d="M9 6c0-1.1.9-2 2-2h2a2 2 0 0 1 0 4H2"/>
      <path d="M14 12H2"/>
    </svg>
  ),
  vessel: ({ color, size = 16 }) => (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none"
      stroke={color} strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
      <path d="M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2z"/>
      <path d="M12 7v5l3 3"/>
      <path d="M7.5 10.5Q9 8 12 8t4.5 2.5"/>
    </svg>
  ),
};

/* ─── layer metadata ──────────────────────────────────────────────────── */
const LAYER_META = {
  primary:     { label: 'Full Model',   desc: 'Complete reconstructed volume', hu: null         },
  bone:        { label: 'Bone',         desc: 'Hard tissue',                   hu: '200–3000 HU' },
  soft_tissue: { label: 'Soft Tissue',  desc: 'Muscle & organs',               hu: '−100–200 HU' },
  air:         { label: 'Air / Lung',   desc: 'Low-density regions',           hu: '< −500 HU'   },
  vessel:      { label: 'Vessels',      desc: 'Vascular structures',           hu: '200–600 HU'  },
};

/* ─── pill toggle switch ──────────────────────────────────────────────── */
function Toggle({ checked, onChange, disabled, accentColor }) {
  const bg = checked ? accentColor : T.border;
  return (
    <button
      role="switch"
      aria-checked={checked}
      onClick={() => !disabled && onChange()}
      disabled={disabled}
      style={{
        width:        36,
        height:       20,
        borderRadius: 99,
        background:   bg,
        border:       'none',
        padding:       0,
        cursor:        disabled ? 'not-allowed' : 'pointer',
        flexShrink:    0,
        position:     'relative',
        transition:   'background 0.2s ease',
        opacity:       disabled ? 0.45 : 1,
      }}
    >
      <span style={{
        position:   'absolute',
        top:         2,
        left:        checked ? 18 : 2,
        width:       16,
        height:      16,
        borderRadius:'50%',
        background:  '#FFFFFF',
        boxShadow:   '0 1px 3px rgba(0,0,0,0.22)',
        transition:  'left 0.18s ease',
      }} />
    </button>
  );
}

/* ─── single layer row ────────────────────────────────────────────────── */
function LayerRow({ name, config, hasUrl, onToggle, onOpacityChange }) {
  const [hov, setHov] = useState(false);
  const meta    = LAYER_META[name] || { label: name, desc: '', hu: null };
  const Icon    = TissueIcon[name] || TissueIcon.primary;
  const enabled = hasUrl && config.visible;
  const pct     = Math.round(config.opacity * 100);

  /* slider gradient tracks the thumb */
  const sliderBg = enabled
    ? `linear-gradient(to right, ${config.color} 0%, ${config.color} ${pct}%, ${T.border} ${pct}%, ${T.border} 100%)`
    : T.border;

  return (
    <div
      onMouseEnter={() => setHov(true)}
      onMouseLeave={() => setHov(false)}
      style={{
        display:      'flex',
        flexDirection:'column',
        gap:           6,
        padding:      '10px 12px',
        borderRadius:  T.radiusSm,
        border:       `1px solid ${hov && hasUrl ? config.color + '55' : T.border}`,
        background:    hov && hasUrl ? T.card : T.bg,
        opacity:       hasUrl ? 1 : 0.42,
        transition:   'border-color 0.18s ease, background 0.18s ease',
        animation:    '_lc-in 0.2s ease',
      }}
    >
      {/* top row: icon + label + toggle */}
      <div style={{
        display:    'flex',
        alignItems: 'center',
        gap:         8,
      }}>
        {/* color swatch + icon */}
        <div style={{
          width:          30,
          height:         30,
          borderRadius:    7,
          background:     config.color + '18',
          border:         `1.5px solid ${config.color}44`,
          display:        'flex',
          alignItems:     'center',
          justifyContent: 'center',
          flexShrink:      0,
        }}>
          <Icon color={config.color} size={15} />
        </div>

        {/* label + HU */}
        <div style={{ flex: 1, minWidth: 0 }}>
          <div style={{
            fontSize:   12,
            fontWeight:  600,
            color:       hasUrl ? T.textPrimary : T.textMuted,
            lineHeight:  1.2,
            fontFamily:  T.sans,
          }}>
            {meta.label}
          </div>
          <div style={{
            display:    'flex',
            alignItems: 'center',
            gap:         5,
            marginTop:   2,
          }}>
            <span style={{
              fontSize:   10,
              color:      T.textMuted,
              fontFamily: T.sans,
            }}>
              {meta.desc}
            </span>
            {meta.hu && (
              <>
                <span style={{ color: T.border }}>·</span>
                <span style={{
                  fontFamily:    T.mono,
                  fontSize:       9,
                  color:          config.color,
                  background:     config.color + '14',
                  borderRadius:   3,
                  padding:       '1px 4px',
                  letterSpacing: '0.03em',
                }}>
                  {meta.hu}
                </span>
              </>
            )}
          </div>
        </div>

        {/* toggle */}
        <Toggle
          checked={config.visible}
          onChange={() => onToggle(name)}
          disabled={!hasUrl}
          accentColor={config.color}
        />
      </div>

      {/* opacity row — only when visible & has url */}
      <div style={{
        display:    'flex',
        alignItems: 'center',
        gap:         8,
        paddingLeft: 38,        /* align under label, past the swatch */
        opacity:     enabled ? 1 : 0.35,
        transition: 'opacity 0.18s ease',
      }}>
        {/* opacity icon */}
        <svg width={11} height={11} viewBox="0 0 24 24" fill="none"
          stroke={T.textMuted} strokeWidth="2" strokeLinecap="round">
          <circle cx="12" cy="12" r="10"/>
          <path d="M12 2a10 10 0 0 1 0 20"/>
        </svg>

        <input
          type="range"
          className="lc-slider"
          min={0} max={1} step={0.05}
          value={config.opacity}
          onChange={e => onOpacityChange(name, parseFloat(e.target.value))}
          disabled={!enabled}
          style={{
            flex: 1,
            background: sliderBg,
            '--lc-thumb': config.color,
          }}
          aria-label={`${meta.label} opacity`}
        />

        <span style={{
          fontFamily:  T.mono,
          fontSize:     9,
          fontWeight:   500,
          color:        enabled ? config.color : T.textMuted,
          minWidth:     26,
          textAlign:   'right',
        }}>
          {pct}%
        </span>
      </div>
    </div>
  );
}

/* ═══════════════════════════════════════════════════════════════════════ */
/*  Main export                                                             */
/* ═══════════════════════════════════════════════════════════════════════ */

export default function LayerControls({ layers, layerUrls, onToggle, onOpacityChange }) {
  injectKf();

  const visibleCount = Object.values(layers).filter(l => l.visible).length;

  return (
    <section style={{ fontFamily: T.sans }}>

      {/* ── section label ── */}
      <div style={{
        display:      'flex',
        alignItems:   'center',
        gap:           6,
        marginBottom:  10,
      }}>
        <span style={{
          fontSize:      11,
          fontWeight:    600,
          letterSpacing: '0.08em',
          textTransform: 'uppercase',
          color:         T.textMuted,
        }}>
          Layers
        </span>

        {/* visible count badge */}
        <span style={{
          fontFamily:    T.mono,
          fontSize:       9,
          fontWeight:     500,
          color:          T.accent,
          background:    T.accentLight,
          border:        `1px solid ${T.accentMid}`,
          borderRadius:   99,
          padding:       '1px 6px',
          letterSpacing: '0.04em',
        }}>
          {visibleCount} on
        </span>

        <div style={{ flex: 1, height: 1, background: T.border }} />
      </div>

      {/* ── layer rows ── */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: 5 }}>
        {Object.entries(layers).map(([name, config]) => {
          const hasUrl = name === 'primary' || !!layerUrls?.[name];
          return (
            <LayerRow
              key={name}
              name={name}
              config={config}
              hasUrl={hasUrl}
              onToggle={onToggle}
              onOpacityChange={onOpacityChange}
            />
          );
        })}
      </div>

      {/* ── tip card ── */}
      <div style={{
        marginTop:  10,
        padding:   '9px 12px',
        background:  T.bg,
        border:     `1px solid ${T.border}`,
        borderRadius: T.radiusSm,
        display:    'flex',
        gap:         8,
        alignItems: 'flex-start',
      }}>
        {/* info icon */}
        <svg width={13} height={13} viewBox="0 0 24 24" fill="none" style={{ marginTop: 1, flexShrink: 0 }}
          stroke={T.textMuted} strokeWidth="2" strokeLinecap="round">
          <circle cx="12" cy="12" r="10"/>
          <line x1="12" y1="16" x2="12" y2="12"/>
          <line x1="12" y1="8" x2="12.01" y2="8"/>
        </svg>
        <p style={{
          margin:     0,
          fontSize:   11,
          color:      T.textSecond,
          lineHeight: 1.5,
        }}>
          Toggle layers to dissect the model. Use opacity to see through tissue. 
          The clip slider on the viewer cuts a cross-section through the volume.
        </p>
      </div>
    </section>
  );
}