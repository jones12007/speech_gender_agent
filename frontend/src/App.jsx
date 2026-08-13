import React, { useState, useEffect, useRef } from 'react';
import './App.css';

function App() {
  // Connection and API States
  const [backendStatus, setBackendStatus] = useState('disconnected'); // disconnected, connecting, connected
  const [micStatus, setMicStatus] = useState('ready'); // ready, listening, stopped, denied
  const [error, setError] = useState(null);

  // Prediction Results
  const [prediction, setPrediction] = useState(null);
  const [confidence, setConfidence] = useState(null);
  const [probabilities, setProbabilities] = useState(null);
  const [modelName, setModelName] = useState(null);

  // Stats
  const [packetsSent, setPacketsSent] = useState(0);
  const [sampleRate, setSampleRate] = useState(null);
  const [recentPredictions, setRecentPredictions] = useState([]);

  // Audio & WebSocket Refs
  const wsRef = useRef(null);
  const audioContextRef = useRef(null);
  const processorRef = useRef(null);
  const streamRef = useRef(null);
  const visualizerTimerRef = useRef(null);

  // Audio level visualizer state
  const [audioLevel, setAudioLevel] = useState(0);

  // Clean up resources on unmount
  useEffect(() => {
    return () => {
      stopListening();
      if (visualizerTimerRef.current) {
        clearInterval(visualizerTimerRef.current);
      }
    };
  }, []);

  const stopListeningStateOnly = () => {
    setMicStatus('stopped');
    setAudioLevel(0);
    if (visualizerTimerRef.current) {
      clearInterval(visualizerTimerRef.current);
      visualizerTimerRef.current = null;
    }
    
    if (processorRef.current) {
      try {
        processorRef.current.disconnect();
      } catch (e) {
        console.error("Error disconnecting processor:", e);
      }
      processorRef.current = null;
    }
    
    if (audioContextRef.current) {
      try {
        audioContextRef.current.close();
      } catch (e) {
        console.error("Error closing AudioContext:", e);
      }
      audioContextRef.current = null;
    }
    
    if (streamRef.current) {
      try {
        streamRef.current.getTracks().forEach((track) => track.stop());
      } catch (e) {
        console.error("Error stopping media tracks:", e);
      }
      streamRef.current = null;
    }
  };

  const stopListening = () => {
    if (wsRef.current) {
      try {
        wsRef.current.close();
      } catch (e) {
        console.error("Error closing WebSocket:", e);
      }
      wsRef.current = null;
    }
    stopListeningStateOnly();
  };

  const startListening = async () => {
    setError(null);
    setPacketsSent(0);
    setPrediction("Starting...");
    setConfidence(null);
    setProbabilities(null);
    
    // 1. Request Microphone Permission
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      streamRef.current = stream;
      setMicStatus('listening');
    } catch (err) {
      setMicStatus('denied');
      setError('Microphone permission denied or device unavailable. Please ensure permissions are granted.');
      setPrediction(null);
      return;
    }

    // 2. Initialize AudioContext and WebSocket
    try {
      const audioContext = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 16000 });
      audioContextRef.current = audioContext;
      setSampleRate(audioContext.sampleRate);

      setBackendStatus('connecting');
      const wsUrl = `ws://localhost:8000/ws/audio?sampleRate=${audioContext.sampleRate}`;
      const ws = new WebSocket(wsUrl);
      wsRef.current = ws;

      ws.onopen = () => {
        setBackendStatus('connected');
        
        // 3. Connect Microphone Source to Audio Processor Node
        const source = audioContext.createMediaStreamSource(streamRef.current);
        
        // 4096 buffer size, 1 input channel, 1 output channel
        const processor = audioContext.createScriptProcessor(4096, 1, 1);
        processorRef.current = processor;

        processor.onaudioprocess = (e) => {
          const inputData = e.inputBuffer.getChannelData(0); // Float32Array
          
          // Send raw binary float32 PCM over WebSocket
          if (ws.readyState === WebSocket.OPEN) {
            ws.send(inputData.buffer);
            setPacketsSent((p) => p + 1);
            
            // Calculate a simple RMS volume level for visual feedback
            let sum = 0;
            for (let i = 0; i < inputData.length; i++) {
              sum += inputData[i] * inputData[i];
            }
            const rms = Math.sqrt(sum / inputData.length);
            // Normalize level slightly for UI rendering
            setAudioLevel(Math.min(100, Math.round(rms * 300)));
          }
        };

        source.connect(processor);
        processor.connect(audioContext.destination);
      };

      ws.onmessage = (event) => {
        const data = JSON.parse(event.data);
        if (data.status === 'success') {
          setPrediction(data.prediction);
          setConfidence(data.confidence);
          setProbabilities(data.probabilities);
          setModelName(data.model_name);
          
          setRecentPredictions((prev) => [
            {
              prediction: data.prediction,
              confidence: data.confidence,
              probabilities: data.probabilities,
              timestamp: new Date().toLocaleTimeString()
            },
            ...prev.slice(0, 19)
          ]);
        } else if (data.status === 'accumulating' || data.status === 'insufficient_speech') {
          setPrediction(data.prediction);
          setConfidence(null);
          setProbabilities(null);
        } else if (data.status === 'error') {
          setError(data.error);
        }
      };

      ws.onclose = () => {
        setBackendStatus('disconnected');
        stopListeningStateOnly();
      };

      ws.onerror = (err) => {
        console.error("WebSocket error:", err);
        setError('Connection to backend failed. Please ensure the backend server is running.');
        setBackendStatus('disconnected');
        stopListeningStateOnly();
      };

    } catch (err) {
      console.error("Initialization error:", err);
      setError(`Failed to start recording: ${err.message}`);
      stopListeningStateOnly();
    }
  };

  const clearHistory = () => {
    setRecentPredictions([]);
  };

  return (
    <div className="app-container">
      {/* Header Area */}
      <header className="app-header">
        <div className="header-content">
          <div className="logo-badge">🎙️ Real-Time</div>
          <h1>Speech Classification Agent</h1>
          <p className="subtitle">
            An advanced voice characteristics analyzer. Stream continuous audio from your microphone to classify voice patterns in real time using your pre-trained models.
          </p>
        </div>
      </header>

      {/* Main Dashboard Layout */}
      <main className="dashboard-grid">
        
        {/* Connection & Control Panel */}
        <section className="dashboard-card glassmorphic">
          <h2 className="card-title">📡 Controls & Connection</h2>
          
          <div className="status-group">
            <div className="status-item">
              <span className="status-label">Backend API:</span>
              <span className={`status-indicator ${backendStatus}`}>
                <span className="dot"></span>
                {backendStatus === 'connected' ? 'Connected' : backendStatus === 'connecting' ? 'Connecting...' : 'Disconnected'}
              </span>
            </div>
            
            <div className="status-item">
              <span className="status-label">Microphone:</span>
              <span className={`status-indicator ${micStatus}`}>
                <span className="dot"></span>
                {micStatus === 'listening' ? 'Active' : micStatus === 'stopped' ? 'Stopped' : micStatus === 'denied' ? 'Permission Denied' : 'Ready'}
              </span>
            </div>
          </div>

          <div className="button-group">
            {micStatus !== 'listening' ? (
              <button 
                onClick={startListening} 
                className="btn btn-primary btn-glow"
                disabled={backendStatus === 'connecting'}
              >
                🎙️ Start Listening
              </button>
            ) : (
              <button onClick={stopListening} className="btn btn-danger">
                🛑 Stop Listening
              </button>
            )}
          </div>

          <div className="diagnostics-panel">
            <h3>Diagnostic Stats</h3>
            <div className="diag-row">
              <span>Sample Rate:</span>
              <strong>{sampleRate ? `${sampleRate} Hz` : 'N/A'}</strong>
            </div>
            <div className="diag-row">
              <span>Packets Transmitted:</span>
              <strong>{packetsSent}</strong>
            </div>
            <div className="diag-row">
              <span>Classifier Engine:</span>
              <strong>{modelName ? `${modelName.toUpperCase()}` : 'N/A'}</strong>
            </div>
          </div>
        </section>

        {/* Live Predictor Card */}
        <section className="dashboard-card glassmorphic main-prediction">
          <h2 className="card-title text-center">🎯 Real-Time Voice Class</h2>
          
          <div className="prediction-display">
            <div className="audio-visualizer-container">
              <div 
                className={`audio-pulse-circle ${micStatus === 'listening' ? 'active' : ''}`}
                style={{ 
                  transform: `scale(${1 + (audioLevel / 120)})`,
                  opacity: micStatus === 'listening' ? 0.3 + (audioLevel / 150) : 0.15
                }}
              ></div>
              <div className="visualizer-overlay-text">🎙️</div>
            </div>

            <div className="prediction-result-wrapper">
              <p className="prediction-label-hint">Predicted Voice Class</p>
              <h3 className={`prediction-value ${prediction === 'female' ? 'female-text' : prediction === 'male' ? 'male-text' : ''}`}>
                {prediction || 'Inactive'}
              </h3>
              
              {confidence !== null && (
                <div className="confidence-badge">
                  {Math.round(confidence * 100)}% Confidence
                </div>
              )}
            </div>
          </div>

          {probabilities && (
            <div className="probability-container">
              <h3>Probability Distribution</h3>
              {Object.entries(probabilities).map(([cls, prob]) => (
                <div key={cls} className="probability-row">
                  <span className="prob-label">{cls.toUpperCase()}</span>
                  <div className="prob-bar-bg">
                    <div 
                      className={`prob-bar-fill ${cls}`} 
                      style={{ width: `${prob * 100}%` }}
                    ></div>
                  </div>
                  <span className="prob-value">{Math.round(prob * 100)}%</span>
                </div>
              ))}
            </div>
          )}

          {micStatus === 'listening' && (
            <div className="listening-bar-container">
              <div className="listening-bar" style={{ width: `${Math.min(100, audioLevel)}%` }}></div>
              <span className="listening-hint">Mic signal active</span>
            </div>
          )}
        </section>

        {/* Diagnostics & Reference */}
        <section className="dashboard-card glassmorphic">
          <h2 className="card-title">📖 Reference Guidelines</h2>
          <div className="info-block">
            <p>
              This agent analyses speech acoustically across 20 frequency components (like fundamental frequency <code>meanfun</code>, pitch range, and spectral entropy).
            </p>
            <div className="alert alert-info">
              <strong>Interpretation Rule:</strong> The classification is a statistical pattern match based on physical properties of voice recordings, and does not determine or confirm an individual's personal identity or gender.
            </div>
            <div className="alert alert-warning">
              <strong>Acoustic Stability:</strong> Speak clearly. Real-time predictions use rolling smoothing. Minimum 1.0 second of voice is needed to start producing predictions.
            </div>
          </div>
        </section>

      </main>

      {/* Error Alert Display */}
      {error && (
        <div className="error-alert-banner">
          <div className="error-alert-content">
            <span className="error-icon">⚠️</span>
            <div className="error-message">
              <strong>System Error:</strong> {error}
            </div>
            <button onClick={() => setError(null)} className="error-close">✕</button>
          </div>
        </div>
      )}

      {/* Recent Predictions Timeline */}
      <section className="history-section glassmorphic">
        <div className="history-header">
          <h2>🕰️ Rolling Inference Timeline</h2>
          {recentPredictions.length > 0 && (
            <button onClick={clearHistory} className="btn-clear-history">
              🗑️ Clear History
            </button>
          )}
        </div>

        {recentPredictions.length === 0 ? (
          <p className="no-history-text">No prediction records logged in this session yet. Click "Start Listening" to begin.</p>
        ) : (
          <div className="history-timeline-container">
            <table className="history-table">
              <thead>
                <tr>
                  <th>Timestamp</th>
                  <th>Predicted Voice Class</th>
                  <th>Confidence</th>
                  <th>Distribution Details</th>
                </tr>
              </thead>
              <tbody>
                {recentPredictions.map((record, index) => (
                  <tr key={index} className="fade-in-row">
                    <td>{record.timestamp}</td>
                    <td>
                      <span className={`badge-class ${record.prediction}`}>
                        {record.prediction.toUpperCase()}
                      </span>
                    </td>
                    <td>
                      {record.confidence !== null ? `${Math.round(record.confidence * 100)}%` : 'N/A'}
                    </td>
                    <td className="table-probabilities">
                      {record.probabilities ? (
                        Object.entries(record.probabilities)
                          .map(([k, v]) => `${k}: ${Math.round(v * 100)}%`)
                          .join(" | ")
                      ) : 'N/A'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}

export default App;
