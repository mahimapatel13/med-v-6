import React, { useState, useEffect, useCallback } from 'react';
import Header from './components/Header';
import UploadPanel from './components/UploadPanel';
import Viewer3D from './components/Viewer3D';
import SliceViewer from './components/SliceViewer';
import ChatPanel from './components/ChatPanel';
import LayerControls from './components/LayerControls';
import { getReconstructionStatus, startReconstruction } from './services/api';

const App = () => {
    const [scanId, setScanId] = useState(null);
    const [status, setStatus] = useState('idle'); // idle, processing, error, ready
    const [results, setResults] = useState(null);

    // Layout configuration
    const [activeTab, setActiveTab] = useState('visualize');

    const handleUploadSuccess = (data) => {
        setScanId(data.scan_id || data.scanId);
        setStatus('processing');
        triggerRecon(data.scan_id || data.scanId);
    };

    const triggerRecon = async (id) => {
      try {
        await startReconstruction(id);
        pollStatus(id);
      } catch (e) {
        console.error('Recon failed:', e);
        setStatus('error');
      }
    };

    const pollStatus = (id) => {
      const poll = setInterval(async () => {
        try {
          const res = await getReconstructionStatus(id);
          if (res.status === 'reconstructed' || res.status === 'analyzed') {
            clearInterval(poll);
            setResults(res);
            setStatus('ready');
          } else if (res.status === 'failed') {
            clearInterval(poll);
            setStatus('error');
          }
        } catch (e) {
          console.error('Poll status failed:', e);
        }
      }, 2000);
    };

    // --- Premium Styles ---
    const styles = {
        container: {
            width: '100vw', height: '100vh', display: 'flex', flexDirection: 'column',
            backgroundColor: '#020408', color: '#E0E0E0', 
            fontFamily: "'Outfit', sans-serif", overflow: 'hidden',
        },
        main: { flex: 1, display: 'flex', overflow: 'hidden' },
        sidebar: {
            width: '340px', backgroundColor: '#090D15', borderRight: '1px solid #1A212E',
            padding: '24px', overflowY: 'auto', display: 'flex', flexDirection: 'column', gap: '24px'
        },
        dashboard: {
            flex: 1, display: 'flex', flexDirection: 'column', padding: '16px', gap: '16px', overflow: 'hidden',
        },
        topRow: { flex: 1, display: 'grid', gridTemplateColumns: '1.2fr 0.8fr', gap: '16px', minHeight: 0 },
        panel: {
            backgroundColor: 'rgba(13, 17, 23, 0.6)', borderRadius: '20px', 
            border: '1px solid #1A212E', display: 'flex', flexDirection: 'column', overflow: 'hidden',
            boxShadow: '0 10px 30px rgba(0,0,0,0.5)', position: 'relative'
        },
        label: {
            fontSize: '11px', fontWeight: 600, color: '#4B5563', letterSpacing: '0.1em', 
            textTransform: 'uppercase', marginBottom: '8px'
        }
    };

    return (
        <div style={styles.container}>
            <Header status={status} />
            
            <div style={styles.main}>
                <aside style={styles.sidebar}>
                    {status === 'idle' ? (
                        <UploadPanel onSuccess={handleUploadSuccess} />
                    ) : (
                        <>
                            <div>
                                <h4 style={styles.label}>Volumetric Controls</h4>
                                <LayerControls scanId={scanId} />
                            </div>
                            <div style={{ flex: 1, minHeight: 0 }}>
                                <h4 style={styles.label}>Medical Oracle Analysis</h4>
                                <ChatPanel scanId={scanId} />
                            </div>
                        </>
                    )}
                </aside>

                <div style={styles.dashboard}>
                    <div style={styles.topRow}>
                        {/* 3D Volumetric Viewport */}
                        <div style={styles.panel}>
                            <div style={{ padding: '12px 16px', borderBottom: '1px solid #1A212E', display: 'flex', justifyContent: 'space-between' }}>
                                <span style={{ fontSize: '13px', fontWeight: 500, color: '#00D1FF' }}>3D Volumetric Scene</span>
                                <span style={{ fontSize: '11px', color: '#4B5563' }}>High-Fidelity Raycasting</span>
                            </div>
                            <div style={{ flex: 1, position: 'relative' }}>
                                <Viewer3D scanId={scanId} results={results} />
                                {status === 'processing' && (
                                    <div style={{ position: 'absolute', top: 0, left: 0, right: 0, bottom: 0, display: 'flex', alignItems: 'center', justifyContent: 'center', backgroundColor: 'rgba(5, 7, 10, 0.8)', zIndex: 10 }}>
                                        <div style={{ textAlign: 'center' }}>
                                            <div className="loader"></div>
                                            <p style={{ marginTop: '20px', fontSize: '12px', color: '#00D1FF', letterSpacing: '0.2em' }}>RECONSTRUCTING VOLUME</p>
                                        </div>
                                    </div>
                                )}
                            </div>
                        </div>

                        {/* 2D Independent Slice Intelligence */}
                        <div style={styles.panel}>
                            <div style={{ padding: '12px 16px', borderBottom: '1px solid #1A212E' }}>
                                <span style={{ fontSize: '13px', fontWeight: 500, color: '#A78BFA' }}>Independent 2D Slice Analysis</span>
                            </div>
                            <div style={{ flex: 1, overflow: 'hidden' }}>
                                <SliceViewer scanId={scanId} volumeDimensions={results?.dimensions} />
                            </div>
                        </div>
                    </div>
                </div>
            </div>

            <style>{`
                .loader {
                    border: 3px solid rgba(0, 209, 255, 0.1);
                    border-top: 3px solid #00D1FF;
                    border-radius: 50%;
                    width: 40px;
                    height: 40px;
                    animation: spin 1s cubic-bezier(0.4, 0, 0.2, 1) infinite;
                    box-shadow: 0 0 20px rgba(0, 209, 255, 0.2);
                }
                @keyframes spin { 0% { transform: rotate(0deg); } 100% { transform: rotate(360deg); } }
                ::-webkit-scrollbar { width: 6px; }
                ::-webkit-scrollbar-thumb { background: #1A212E; border-radius: 10px; }
            `}</style>
        </div>
    );
};

export default App;
