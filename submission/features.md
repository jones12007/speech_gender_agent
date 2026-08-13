# Key Features

1. **Continuous Capture**: No file uploads. The browser captures audio on the fly.
2. **Lightweight Streaming**: Raw float PCM binary frames sent over WebSockets for minimal overhead.
3. **No Retraining Required**: Uses the exact pre-trained ML models on disk.
4. **Prediction Stability**: Probability averaging over the last 5 frames eliminates jumpy predictions.
5. **Interactive UI**: Elegant glassmorphic dark interface with live RMS-based audio signal visualization.
6. **Robust Fallbacks**: Graceful error handling for missing permissions and silent input.
