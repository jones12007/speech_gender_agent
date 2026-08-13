# Innovation

- **Direct PCM Binary Streaming**: Streaming raw float arrays instead of compressed webm avoids server-side dependencies like `ffmpeg`, making the backend highly portable.
- **Dynamic Session-Isolated Buffers**: Multiple client connections receive isolated, memory-efficient numpy rolling queues.
- **Probability-Based Smoothing**: Multi-class voting is replaced by class probability averaging, which is statistically more stable.
