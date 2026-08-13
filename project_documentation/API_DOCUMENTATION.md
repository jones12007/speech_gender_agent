# API Documentation

## GET `/health`
Returns server operational status.
- **Response Format**: `application/json`
- **Example Response**:
  ```json
  {
    "status": "healthy",
    "service": "speech-gender-recognition-agent-backend",
    "message": "API backend is fully operational"
  }
  ```

## WebSocket `/ws/audio`
Interactive route for streaming audio chunks.
- **Query Parameter**: `sampleRate` (integer, e.g. `16000`, optional). Specifies the sample rate of incoming binary PCM streams.
- **Incoming Messages**: Binary float32 buffer blocks representing PCM audio.
- **Outgoing Messages**: JSON serialization of predictions.
