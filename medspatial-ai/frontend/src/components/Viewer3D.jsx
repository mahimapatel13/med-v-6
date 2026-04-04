/**
 * MedSpatial AI — Viewer3D (Redesigned)
 * Clinical light theme · Three.js volumetric renderer via React Three Fiber.
 * Renders GLB meshes with orbit controls, clipping planes, and layer toggle.
 */

import React, { useRef, useState, useEffect, Suspense, useMemo, useCallback } from 'react';
import { Canvas, useFrame, useLoader, useThree } from '@react-three/fiber';
import { OrbitControls, GizmoHelper, GizmoViewport, Grid, Html } from '@react-three/drei';
import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';

/* ─── design tokens (mirror UploadPanel) ──────────────────────────────── */
const T = {
  canvasBg:    '#EAF1F8',       // clinical pale blue — the "lightbox" feel
  canvasBg2:   '#F0F6FA',
  card:        '#FFFFFF',
  border:      '#DDE4ED',
  accent:      '#3B82F6',
  accentLight: '#EFF6FF',
  textPrimary: '#111827',
  textSecond:  '#6B7280',
  textMuted:   '#9CA3AF',
  green:       '#10B981',
  amber:       '#F59E0B',
  orange:      '#F97316',
  red:         '#EF4444',
  redDark:     '#DC2626',
  gridCell:    '#C4D4E3',
  gridSection: '#A0B8CE',
  shadow:      '0 2px 8px rgba(0,0,0,0.08), 0 1px 2px rgba(0,0,0,0.04)',
  shadowLg:    '0 8px 24px rgba(0,0,0,0.10), 0 2px 6px rgba(0,0,0,0.06)',
  radius:      '10px',
  radiusSm:    '6px',
  mono:        "'JetBrains Mono', 'Fira Code', monospace",
  sans:        "'Outfit', 'DM Sans', system-ui, sans-serif",
};

/* ─── keyframes injected once ─────────────────────────────────────────── */
const KF = `
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

@keyframes _v3-spin    { to { transform: rotate(360deg); } }
@keyframes _v3-pulse   { 0%,100% { opacity:1 } 50% { opacity:.45 } }
@keyframes _v3-fadein  { from { opacity:0; transform:translateY(6px) } to { opacity:1; transform:none } }
@keyframes _v3-scalein { from { opacity:0; transform:scale(0.95) } to { opacity:1; transform:scale(1) } }

/* Vertical range — webkit */
input[type=range].clip-slider {
  -webkit-appearance: none;
  appearance: none;
  writing-mode: vertical-lr;
  direction: rtl;
  width: 4px;
  height: 140px;
  background: transparent;
  cursor: pointer;
  outline: none;
}
input[type=range].clip-slider::-webkit-slider-runnable-track {
  width: 4px;
  background: ${T.border};
  border-radius: 99px;
}
input[type=range].clip-slider::-webkit-slider-thumb {
  -webkit-appearance: none;
  appearance: none;
  width: 14px;
  height: 14px;
  border-radius: 50%;
  background: ${T.accent};
  border: 2.5px solid ${T.card};
  box-shadow: 0 1px 4px rgba(59,130,246,0.35);
  margin-left: -5px;
  transition: transform 0.15s ease;
}
input[type=range].clip-slider:hover::-webkit-slider-thumb {
  transform: scale(1.2);
}
input[type=range].clip-slider::-moz-range-track {
  width: 4px;
  background: ${T.border};
  border-radius: 99px;
}
input[type=range].clip-slider::-moz-range-thumb {
  width: 14px;
  height: 14px;
  border-radius: 50%;
  background: ${T.accent};
  border: 2.5px solid ${T.card};
  box-shadow: 0 1px 4px rgba(59,130,246,0.35);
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

/* ─── severity palette helper ─────────────────────────────────────────── */
const severityColor = {
  normal:   T.green,
  mild:     T.amber,
  moderate: T.orange,
  severe:   T.red,
  critical: T.redDark,
};

/* ═══════════════════════════════════════════════════════════════════════ */
/*  Three.js Scene Components                                              */
/* ═══════════════════════════════════════════════════════════════════════ */

/* ── Layer Mesh ───────────────────────────────────────────────────────── */
function LayerMesh({ url, visible, opacity, color, clippingPlanes }) {
  const gltf     = useLoader(GLTFLoader, url);
  const meshRef  = useRef();

  const material = useMemo(() => new THREE.MeshPhysicalMaterial({
    color:          new THREE.Color(color),
    transparent:    true,
    opacity,
    roughness:      0.55,
    metalness:      0.05,
    side:           THREE.DoubleSide,
    depthWrite:     opacity > 0.5,
    clippingPlanes: clippingPlanes || [],
    clipShadows:    true,
  }), [color, opacity, clippingPlanes]);

  useEffect(() => {
    meshRef.current?.traverse((child) => {
      if (child.isMesh) {
        child.material     = material;
        child.castShadow   = true;
        child.receiveShadow = true;
      }
    });
  }, [material]);

  if (!visible) return null;

  return <primitive ref={meshRef} object={gltf.scene.clone()} scale={0.01} />;
}

/* ── Animated scan-line shell ─────────────────────────────────────────── */
function ScanEffect() {
  const meshRef = useRef();

  useFrame(({ clock }) => {
    if (meshRef.current)
      meshRef.current.material.uniforms.time.value = clock.elapsedTime;
  });

  const mat = useMemo(() => new THREE.ShaderMaterial({
    transparent: true,
    depthWrite:  false,
    uniforms: {
      time:  { value: 0 },
      color: { value: new THREE.Color('#1D6FA8') },  // deep clinical blue
    },
    vertexShader: `
      varying vec3 vPosition;
      void main() {
        vPosition   = position;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: `
      uniform float time;
      uniform vec3  color;
      varying vec3  vPosition;
      void main() {
        float scan  = sin(vPosition.y * 22.0 - time * 2.5) * 0.5 + 0.5;
        scan        = smoothstep(0.42, 0.58, scan);
        float alpha = scan * 0.07;
        gl_FragColor = vec4(color, alpha);
      }
    `,
    side: THREE.DoubleSide,
  }), []);

  return (
    <mesh material={mat} ref={meshRef}>
      <boxGeometry args={[3, 3, 3]} />
    </mesh>
  );
}

/* ── Finding Markers ──────────────────────────────────────────────────── */
function FindingMarker({ finding, index }) {
  const meshRef  = useRef();
  const [hov, setHov] = useState(false);

  useFrame(({ clock }) => {
    if (meshRef.current)
      meshRef.current.scale.setScalar(1 + Math.sin(clock.elapsedTime * 2.8 + index) * 0.14);
  });

  if (!finding.location) return null;

  const pos   = [
    (finding.location.x / 100 - 0.5) * 2,
    (finding.location.z / 100 - 0.5) * 2,
    (finding.location.y / 100 - 0.5) * 2,
  ];
  const col   = severityColor[finding.severity] || T.amber;
  const pct   = ((finding.confidence ?? 0) * 100).toFixed(0);

  return (
    <group position={pos}>
      <mesh ref={meshRef}
        onPointerOver={() => setHov(true)}
        onPointerOut={() => setHov(false)}>
        <sphereGeometry args={[0.05, 16, 16]} />
        <meshBasicMaterial color={col} transparent opacity={0.85} />
      </mesh>

      {/* outer ring */}
      <mesh>
        <ringGeometry args={[0.065, 0.085, 32]} />
        <meshBasicMaterial color={col} transparent opacity={0.35} side={THREE.DoubleSide} />
      </mesh>

      {hov && (
        <Html distanceFactor={5} position={[0, 0.18, 0]}>
          <div style={{
            fontFamily:    T.sans,
            background:    T.card,
            border:        `1px solid ${col}`,
            borderRadius:  T.radiusSm,
            boxShadow:     T.shadowLg,
            padding:       '8px 11px',
            width:         190,
            pointerEvents: 'none',
            animation:     '_v3-fadein 0.15s ease',
          }}>
            {/* severity badge */}
            <div style={{
              display:    'inline-flex',
              alignItems: 'center',
              gap:         5,
              marginBottom: 5,
            }}>
              <span style={{
                display:      'inline-block',
                width:         7,
                height:        7,
                borderRadius: '50%',
                background:    col,
                flexShrink:    0,
              }} />
              <span style={{
                fontSize:      11,
                fontWeight:    600,
                color:         col,
                letterSpacing: '0.06em',
                textTransform: 'uppercase',
              }}>
                {finding.severity}
              </span>
              <span style={{
                fontFamily: T.mono,
                fontSize:   10,
                color:      T.textMuted,
                marginLeft: 2,
              }}>
                {pct}%
              </span>
            </div>

            <div style={{ fontSize: 12, color: T.textPrimary, fontWeight: 500 }}>
              {finding.region}
            </div>
            {finding.description && (
              <div style={{ fontSize: 11, color: T.textSecond, marginTop: 3, lineHeight: 1.45 }}>
                {finding.description}
              </div>
            )}
          </div>
        </Html>
      )}
    </group>
  );
}

/* ── Scene setup (clipping, tone mapping) ─────────────────────────────── */
function SceneSetup() {
  const { gl } = useThree();
  useEffect(() => {
    gl.localClippingEnabled = true;
    gl.toneMapping          = THREE.ACESFilmicToneMapping;
    gl.toneMappingExposure  = 1.15;
  }, [gl]);
  return null;
}

/* ── Loading fallback ─────────────────────────────────────────────────── */
function LoadingFallback() {
  return (
    <Html center>
      <div style={{
        fontFamily:     T.sans,
        display:        'flex',
        flexDirection:  'column',
        alignItems:     'center',
        gap:            10,
        background:     T.card,
        border:         `1px solid ${T.border}`,
        borderRadius:   T.radius,
        padding:        '20px 28px',
        boxShadow:      T.shadowLg,
        animation:      '_v3-scalein 0.2s ease',
      }}>
        <svg width={24} height={24} viewBox="0 0 24 24" fill="none"
          stroke={T.accent} strokeWidth="2.5" strokeLinecap="round"
          style={{ animation: '_v3-spin 0.75s linear infinite' }}>
          <circle cx="12" cy="12" r="10" strokeOpacity="0.2" />
          <path d="M12 2a10 10 0 0 1 10 10" />
        </svg>
        <span style={{ fontSize: 12, color: T.textSecond, fontWeight: 500 }}>
          Loading 3D model…
        </span>
      </div>
    </Html>
  );
}

/* ═══════════════════════════════════════════════════════════════════════ */
/*  Overlay UI Components                                                  */
/* ═══════════════════════════════════════════════════════════════════════ */

/* ── Clip slider panel ────────────────────────────────────────────────── */
function ClipSlider({ clipY, onChange }) {
  return (
    <div style={{
      position:       'absolute',
      right:          12,
      top:            '50%',
      transform:      'translateY(-50%)',
      display:        'flex',
      flexDirection:  'column',
      alignItems:     'center',
      gap:            8,
      background:     T.card,
      border:         `1px solid ${T.border}`,
      borderRadius:   T.radius,
      padding:        '10px 8px',
      boxShadow:      T.shadow,
      zIndex:         10,
      userSelect:     'none',
    }}>
      {/* label */}
      <span style={{
        fontFamily:    T.sans,
        fontSize:      9,
        fontWeight:    600,
        letterSpacing: '0.1em',
        textTransform: 'uppercase',
        color:         T.textMuted,
        writingMode:   'vertical-rl',
      }}>
        Clip
      </span>

      {/* slider */}
      <input
        type="range"
        className="clip-slider"
        min={-2}
        max={5}
        step={0.05}
        value={clipY}
        onChange={e => onChange(parseFloat(e.target.value))}
        aria-label="Clipping plane height"
      />

      {/* current value */}
      <span style={{
        fontFamily: T.mono,
        fontSize:   9,
        color:      T.accent,
        fontWeight: 500,
      }}>
        {clipY.toFixed(1)}
      </span>

      {/* reset button */}
      <button
        onClick={() => onChange(5)}
        title="Reset clip"
        style={{
          width:         24,
          height:        24,
          borderRadius:  6,
          border:        `1px solid ${T.border}`,
          background:    T.card,
          cursor:        'pointer',
          display:       'flex',
          alignItems:    'center',
          justifyContent:'center',
          padding:       0,
          transition:    'background 0.15s ease',
        }}
        onMouseEnter={e => e.currentTarget.style.background = T.accentLight}
        onMouseLeave={e => e.currentTarget.style.background = T.card}
      >
        <svg width={12} height={12} viewBox="0 0 24 24" fill="none"
          stroke={T.textMuted} strokeWidth="2" strokeLinecap="round">
          <path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8" />
          <path d="M3 3v5h5" />
        </svg>
      </button>
    </div>
  );
}

/* ── Bottom status bar ────────────────────────────────────────────────── */
function StatusBar({ findingCount, showHeatmap }) {
  return (
    <div style={{
      position:       'absolute',
      bottom:         10,
      left:           10,
      display:        'flex',
      alignItems:     'center',
      gap:            6,
      zIndex:         10,
      pointerEvents:  'none',
      animation:      '_v3-fadein 0.3s ease',
    }}>
      {/* Orbit hint */}
      <Pill icon="🖱" label="Orbit · Scroll to zoom" />

      {/* Findings badge — only when heatmap on */}
      {showHeatmap && findingCount > 0 && (
        <Pill
          icon={<span style={{ width: 6, height: 6, borderRadius: '50%', background: T.red, display:'inline-block' }} />}
          label={`${findingCount} finding${findingCount !== 1 ? 's' : ''}`}
          accent
        />
      )}
    </div>
  );
}

function Pill({ icon, label, accent }) {
  return (
    <div style={{
      fontFamily:  T.sans,
      display:     'flex',
      alignItems:  'center',
      gap:         5,
      background:  accent ? T.accentLight : 'rgba(255,255,255,0.88)',
      border:      `1px solid ${accent ? T.accent : T.border}`,
      borderRadius: 99,
      padding:     '3px 9px',
      fontSize:    10,
      fontWeight:  500,
      color:       accent ? T.accent : T.textSecond,
      backdropFilter: 'blur(4px)',
      boxShadow:   T.shadow,
    }}>
      {typeof icon === 'string'
        ? <span style={{ fontSize: 11 }}>{icon}</span>
        : icon}
      {label}
    </div>
  );
}

/* ── Axis corner badge ────────────────────────────────────────────────── */
function AxisBadge({ label, color, style }) {
  return (
    <div style={{
      fontFamily:    T.mono,
      fontSize:      9,
      fontWeight:    500,
      color,
      letterSpacing: '0.05em',
      background:    'rgba(255,255,255,0.82)',
      border:        `1px solid ${T.border}`,
      borderRadius:  4,
      padding:       '1px 5px',
      ...style,
    }}>
      {label}
    </div>
  );
}

/* ═══════════════════════════════════════════════════════════════════════ */
/*  Main Export                                                             */
/* ═══════════════════════════════════════════════════════════════════════ */

export default function Viewer3D({ meshUrl, layerUrls = {}, layers = {}, showHeatmap, findings = [] }) {
  injectKf();

  const [clipY, setClipY] = useState(5);

  const clippingPlanes = useMemo(() => {
    if (clipY >= 4.9) return [];
    return [new THREE.Plane(new THREE.Vector3(0, -1, 0), clipY)];
  }, [clipY]);

  const findingCount = findings.length;

  return (
    <div style={{
      position:     'relative',
      width:        '100%',
      height:       '100%',
      minHeight:    340,
      borderRadius: T.radius,
      overflow:     'hidden',
      border:       `1px solid ${T.border}`,
      boxShadow:    T.shadow,
      background:   T.canvasBg,
    }}>
      {/* ── Three.js Canvas ── */}
      <Canvas
        camera={{ position: [2.5, 2, 2.5], fov: 50, near: 0.01, far: 100 }}
        shadows
        gl={{ antialias: true, alpha: false }}
        style={{
          width:  '100%',
          height: '100%',
          background: `linear-gradient(160deg, ${T.canvasBg} 0%, ${T.canvasBg2} 100%)`,
        }}
      >
        <SceneSetup />

        {/* ── Lighting — calibrated for light scene ── */}
        <ambientLight intensity={0.75} color="#F0F6FF" />
        <directionalLight
          position={[5, 8, 5]} intensity={1.0}
          castShadow shadow-mapSize={1024}
          color="#FFFFFF"
        />
        <directionalLight
          position={[-4, 3, -3]} intensity={0.35}
          color="#B8D4F0"
        />
        <pointLight position={[0, 3, 0]} intensity={0.2} color="#90CAF9" />

        {/* ── Ground grid ── */}
        <Grid
          args={[12, 12]}
          position={[0, -1.5, 0]}
          cellSize={0.5}
          cellThickness={0.5}
          cellColor={T.gridCell}
          sectionSize={2}
          sectionThickness={0.8}
          sectionColor={T.gridSection}
          fadeDistance={9}
          fadeStrength={1.2}
          infiniteGrid
        />

        {/* ── Scan shell effect ── */}
        <ScanEffect />

        {/* ── Meshes ── */}
        <Suspense fallback={<LoadingFallback />}>
          {meshUrl && layers.primary?.visible && (
            <LayerMesh
              url={meshUrl}
              visible
              opacity={layers.primary.opacity}
              color={layers.primary.color}
              clippingPlanes={clippingPlanes}
            />
          )}

          {Object.entries(layerUrls).map(([name, url]) => {
            const cfg = layers[name];
            if (!cfg || !url) return null;
            return (
              <LayerMesh
                key={name}
                url={url}
                visible={cfg.visible}
                opacity={cfg.opacity}
                color={cfg.color}
                clippingPlanes={clippingPlanes}
              />
            );
          })}

          {showHeatmap && findings.map((finding, i) => (
            <FindingMarker key={i} finding={finding} index={i} />
          ))}
        </Suspense>

        {/* ── Orbit controls ── */}
        <OrbitControls
          makeDefault
          enableDamping
          dampingFactor={0.07}
          minDistance={0.5}
          maxDistance={10}
          enablePan
        />

        {/* ── Gizmo — bottom left ── */}
        <GizmoHelper alignment="bottom-left" margin={[56, 56]}>
          <GizmoViewport
            axisColors={['#EF4444', '#10B981', '#3B82F6']}
            labelColor={T.textPrimary}
          />
        </GizmoHelper>
      </Canvas>

      {/* ── Axis corner labels ── */}
      <AxisBadge label="X" color="#EF4444" style={{ position:'absolute', top:10, left:10 }} />
      <AxisBadge label="Y" color="#10B981" style={{ position:'absolute', top:10, left:30 }} />
      <AxisBadge label="Z" color="#3B82F6" style={{ position:'absolute', top:10, left:50 }} />

      {/* ── Clip slider ── */}
      <ClipSlider clipY={clipY} onChange={setClipY} />

      {/* ── Bottom status pills ── */}
      <StatusBar findingCount={findingCount} showHeatmap={showHeatmap} />
    </div>
  );
}