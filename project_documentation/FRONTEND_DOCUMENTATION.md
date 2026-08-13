# Frontend Documentation

The frontend is a single-page application built on React and Vite.

## Web Audio API Integration
We record audio continuously via the browser microphone:
- We request access using `navigator.mediaDevices.getUserMedia`.
- We open an `AudioContext` at a sample rate of 16000 Hz.
- A `ScriptProcessorNode` intercepts audio packets in blocks of 4096 samples.
- The `onaudioprocess` handler extracts the Float32 channel data and writes its raw binary `ArrayBuffer` directly over the WebSocket.

## UI Design System
Styling is managed entirely via `App.css` implementing a custom dark glassmorphic interface:
- Radiant glowing panels.
- Sound levels visualizer mapped to the live RMS of the captured Float32 array.
- Dynamic color styling based on classes (`female` = pink, `male` = cyan).
