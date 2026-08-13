# System Architecture Diagram

```
[React Web UI] <--- (JSON Predictions) --- [FastAPI WebSocket]
      |                                           |
(Web Audio Mic)                             [AudioProcessor]
      |                                     (Rolling Buffer)
      + --- (Binary PCM Float32 Chunks) --------> +
                                                  |
                                            (Temp WAV File)
                                                  |
                                            [Feature Extraction]
                                            (20 Acoustic Features)
                                                  |
                                            [MLP Pipeline]
                                            (Scaling & Predict)
```
