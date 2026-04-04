import React, { useState, useEffect, useCallback } from 'react';
import { getSlice } from '../services/api';

const T = {
    bg: '#080E18',
    panel: '#0C121D',
    accent: '#A78BFA',
    text: '#E0E0E0',
    muted: '#6B7280',
    border: '#1A212E',
    radius: '16px'
};

const AXES = [
    { key: 'axial', label: 'Axial', short: 'AX' },
    { key: 'coronal', label: 'Coronal', short: 'CO' },
    { key: 'sagittal', label: 'Sagittal', short: 'SA' }
];

export default function SliceViewer({ scanId, volumeDimensions }) {
    const [axis, setAxis] = useState('axial');
    const [index, setIndex] = useState(50);
    const [sliceUrl, setSliceUrl] = useState(null);
    const [total, setTotal] = useState(100);
    const [loading, setLoading] = useState(false);
    const [showAnomaly, setShowAnomaly] = useState(false);

    const fetchSlice = useCallback(async () => {
        if (!scanId) return;
        setLoading(true);
        try {
            const data = await getSlice(scanId, axis, index, true, showAnomaly);
            setSliceUrl(`data:image/png;base64,${data.image_data}`);
            setTotal(data.total_slices);
        } catch (e) {
            console.error('Fetch slice failed:', e);
        }
        setLoading(false);
    }, [scanId, axis, index, showAnomaly]);

    useEffect(() => { fetchSlice(); }, [fetchSlice]);

    // Handle index reset on axis change
    useEffect(() => { setIndex(50); }, [axis]);

    if (!scanId) {
        return (
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', height: '100%', color: T.muted, fontSize: '12px' }}>
                Waiting for scan identification...
            </div>
        );
    }

    return (
        <div style={{ display: 'flex', flexDirection: 'column', height: '100%', backgroundColor: T.bg }}>
            {/* Header / Axis Tabs */}
            <div style={{ display: 'flex', gap: '4px', padding: '12px', borderBottom: `1px solid ${T.border}` }}>
                {AXES.map(ax => (
                    <button 
                        key={ax.key} 
                        onClick={() => setAxis(ax.key)}
                        style={{
                            flex: 1, padding: '6px', borderRadius: '8px', border: 'none',
                            backgroundColor: axis === ax.key ? 'rgba(167, 139, 250, 0.15)' : 'transparent',
                            color: axis === ax.key ? T.accent : T.muted,
                            fontSize: '11px', fontWeight: 600, cursor: 'pointer', transition: '0.2s'
                        }}
                    >
                        {ax.label}
                    </button>
                ))}
            </div>

            {/* Viewer Canvas */}
            <div style={{ flex: 1, position: 'relative', overflow: 'hidden', display: 'flex', alignItems: 'center', justifyContent: 'center', backgroundColor: '#000' }}>
                {sliceUrl ? (
                    <img 
                        src={sliceUrl} 
                        style={{ maxWidth: '100%', maxHeight: '100%', objectFit: 'contain' }} 
                        alt="2D Slice"
                    />
                ) : (
                    <div className="pulse"></div>
                )}
                
                {/* HUD Overlays */}
                <div style={{ position: 'absolute', top: 12, left: 12, backgroundColor: 'rgba(0,0,0,0.5)', padding: '4px 8px', borderRadius: '4px' }}>
                   <span style={{ fontSize: '10px', color: T.accent, fontWeight: 700 }}>{axis.toUpperCase()}</span>
                </div>
                <div style={{ position: 'absolute', bottom: 12, right: 12, backgroundColor: 'rgba(0,0,0,0.5)', padding: '4px 8px', borderRadius: '4px' }}>
                   <span style={{ fontSize: '10px', color: '#FFF' }}>S: {index} / {total}</span>
                </div>
            </div>

            {/* Controls */}
            <div style={{ padding: '16px', borderTop: `1px solid ${T.border}`, display: 'flex', flexDirection: 'column', gap: '12px' }}>
                <input 
                    type="range" min={0} max={total - 1} value={index} 
                    onChange={(e) => setIndex(parseInt(e.target.value))}
                    style={{ width: '100%', cursor: 'pointer', accentColor: T.accent }}
                />
                
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                    <div style={{ display: 'flex', gap: '8px' }}>
                        <button onClick={() => setIndex(i => Math.max(0, i-1))} style={btnStyle}>Prev</button>
                        <button onClick={() => setIndex(i => Math.min(total-1, i+1))} style={btnStyle}>Next</button>
                        <button 
                            onClick={() => setShowAnomaly(!showAnomaly)}
                            style={{
                                ...btnStyle,
                                backgroundColor: showAnomaly ? '#FF3B30' : '#1A212E',
                                borderColor: showAnomaly ? '#FF3B30' : '#2D3748',
                                color: '#FFF',
                                fontWeight: 700
                            }}
                        >
                            {showAnomaly ? '🔥 HEATMAP ON' : '🔍 REVEAL ANOMALIES'}
                        </button>
                    </div>
                    <span style={{ fontSize: '11px', color: T.muted }}>Interactive Intelligence Overlay Enabled</span>
                </div>
            </div>

            <style>{`
                .pulse { width: 20px; height: 20px; background: ${T.accent}; border-radius: 50%; opacity: 0.5; animation: p 1.5s infinite; }
                @keyframes p { 0% { transform: scale(1); opacity: 0.5; } 50% { transform: scale(1.5); opacity: 0.2; } 100% { transform: scale(1); opacity: 0.5; } }
            `}</style>
        </div>
    );
}

const btnStyle = {
    backgroundColor: '#1A212E', border: '1px solid #2D3748', color: '#E2E8F0',
    padding: '4px 12px', borderRadius: '6px', fontSize: '11px', cursor: 'pointer'
};