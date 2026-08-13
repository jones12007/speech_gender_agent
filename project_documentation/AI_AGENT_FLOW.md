# AI Agent Flow

The application behaves as a deterministic, statistical voice analysis agent:

1. **User Activation**: User clicks "Start Listening" and grants microphone permission.
2. **Audio Streaming**: Browser streams raw binary audio data.
3. **Buffering**: Backend aggregates audio until 1.0 second is collected.
4. **Evaluation**: Feature extraction is performed. If the audio is silent or too short, the agent yields `Insufficient speech`.
5. **Prediction**: The MLP pipeline classifies the speech.
6. **Smoothing**: Prediction is averaged over a rolling history.
7. **Reporting**: Predictions are returned to the client and logged to `data/agent_logs.db`.
