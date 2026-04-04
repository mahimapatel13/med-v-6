import React, { useRef, useState, useEffect, useCallback } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls';
import { VolumeRenderer } from '../three/VolumeRenderer';
import { loadNpy } from '../utils/npyLoader';
import { getVolumeUrl } from '../services/api';

const T = {
    bg: '#020408',
    accent: '#00D1FF',
    muted: '#4B5563',
    card: '#090D15',
    border: '#1A212E'
};

export default function Viewer3D({ scanId, results }) {
    const containerRef = useRef();
    const rendererRef = useRef();
    const sceneRef = useRef();
    const cameraRef = useRef();
    const volRendererRef = useRef();
    const controlsRef = useRef();
    const requestRef = useRef();

    const [dissection, setDissection] = useState(1.0);
    const [loading, setLoading] = useState(false);

    // --- Initialize Scene ---
    useEffect(() => {
        const container = containerRef.current;
        if (!container) return;

        const scene = new THREE.Scene();
        sceneRef.current = scene;

        const camera = new THREE.PerspectiveCamera(45, container.clientWidth / container.clientHeight, 0.1, 1000);
        camera.position.set(2, 2, 2);
        cameraRef.current = camera;

        const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
        renderer.setPixelRatio(window.devicePixelRatio);
        renderer.setSize(container.clientWidth, container.clientHeight);
        renderer.localClippingEnabled = true;
        container.appendChild(renderer.domElement);
        rendererRef.current = renderer;

        const controls = new OrbitControls(camera, renderer.domElement);
        controls.enableDamping = true;
        controls.dampingFactor = 0.05;
        controlsRef.current = controls;

        const volRenderer = new VolumeRenderer(scene, renderer);
        volRendererRef.current = volRenderer;

        // Ambient glow
        const ambient = new THREE.AmbientLight(0xffffff, 0.4);
        scene.add(ambient);

        const animate = () => {
            requestRef.current = requestAnimationFrame(animate);
            controls.update();
            volRenderer.update();
            renderer.render(scene, camera);
        };
        animate();

        const handleResize = () => {
            camera.aspect = container.clientWidth / container.clientHeight;
            camera.updateProjectionMatrix();
            renderer.setSize(container.clientWidth, container.clientHeight);
        };
        window.addEventListener('resize', handleResize);

        return () => {
            window.removeEventListener('resize', handleResize);
            cancelAnimationFrame(requestRef.current);
            renderer.dispose();
            volRenderer.dispose();
            container.removeChild(renderer.domElement);
        };
    }, []);

    // --- Load Data When Scan Changes ---
    useEffect(() => {
        const loadData = async () => {
            if (!scanId || !volRendererRef.current) return;
            setLoading(true);
            try {
                const densityUrl = getVolumeUrl(scanId, 'density');
                const labelsUrl = getVolumeUrl(scanId, 'labels');

                const densityData = await loadNpy(densityUrl);
                const labelsData = await loadNpy(labelsUrl);

                const [D, H, W] = densityData.shape;
                volRendererRef.current.loadVolume(densityData.data, D, H, W);
                volRendererRef.current.loadSegmentation(labelsData.data, D, H, W);
                
                // Centering camera
                cameraRef.current.position.set(1.5, 1.5, 1.5);
                controlsRef.current.target.set(0, 0, 0);
            } catch (e) {
                console.error('Failed to load volumetric data:', e);
            }
            setLoading(false);
        };

        loadData();
    }, [scanId]);

    // --- Update Dissection ---
    useEffect(() => {
        if (volRendererRef.current) {
            volRendererRef.current.setDissectionDepth(dissection);
        }
    }, [dissection]);

    return (
        <div style={{ width: '100%', height: '100%', position: 'relative', overflow: 'hidden' }}>
            <div ref={containerRef} style={{ width: '100%', height: '100%' }} />
            
            {/* Control HUD */}
            <div style={{
                position: 'absolute', bottom: '24px', left: '50%', transform: 'translateX(-50%)',
                backgroundColor: 'rgba(9, 13, 21, 0.8)', backdropFilter: 'blur(12px)',
                borderRadius: '12px', padding: '16px 24px', border: '1px solid #1A212E',
                display: 'flex', flexDirection: 'column', gap: '8px', minWidth: '300px',
                boxShadow: '0 8px 32px rgba(0,0,0,0.5)', zIndex: 5
            }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                    <span style={{ fontSize: '11px', fontWeight: 600, color: T.accent, letterSpacing: '0.05em' }}>LAYER DISSECTION</span>
                    <span style={{ fontSize: '11px', fontFamily: 'monospace', color: T.muted }}>{Math.round(dissection * 100)}%</span>
                </div>
                <input 
                    type="range" min={0} max={1} step={0.01} value={dissection}
                    onChange={(e) => setDissection(parseFloat(e.target.value))}
                    style={{ width: '100%', cursor: 'pointer', accentColor: T.accent }}
                />
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '9px', color: T.muted }}>
                    <span>SURFACE</span>
                    <span>INNER CORE</span>
                </div>
            </div>

            {loading && (
                <div style={{ 
                    position: 'absolute', top: 0, left: 0, right: 0, bottom: 0, 
                    display: 'flex', alignItems: 'center', justifyContent: 'center',
                    backgroundColor: 'rgba(2, 4, 8, 0.6)', backdropFilter: 'blur(4px)', zIndex: 10 
                }}>
                    <div style={{ textAlign: 'center' }}>
                        <div className="vpulse"></div>
                        <p style={{ marginTop: '16px', fontSize: '11px', color: T.accent, letterSpacing: '0.1em' }}>STREAMING VOXELS</p>
                    </div>
                </div>
            )}

            <style>{`
                .vpulse { width: 30px; height: 30px; background: ${T.accent}; border-radius: 50%; opacity: 0.8; box-shadow: 0 0 20px ${T.accent}; animation: vp 2s infinite; }
                @keyframes vp { 0% { opacity: 0.4; transform: scale(0.8); } 50% { opacity: 1; transform: scale(1); } 100% { opacity: 0.4; transform: scale(0.8); } }
            `}</style>
        </div>
    );
}