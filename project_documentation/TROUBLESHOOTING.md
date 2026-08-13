# Troubleshooting Guide

## Microphone Permission Denied
- **Symptoms**: UI displays `Microphone: Permission Denied` and an error message.
- **Fix**: Open your browser permissions settings, allow microphone access for the application's domain, and reload the web app.

## WebSocket Connection Failure
- **Symptoms**: UI stays on `Backend API: Connecting...` and then switches to `Disconnected`.
- **Fix**: Check if the FastAPI backend is running on `http://localhost:8000`. Verify firewall rules or look at the Uvicorn terminal for python tracebacks.

## Insufficient Speech Error
- **Symptoms**: Display shows `Insufficient speech`.
- **Fix**: The voice detector trims silence using a threshold of 30dB. If you are speaking too softly or are too far from the microphone, it may classify the audio as background noise. Speak louder or get closer to the microphone.
