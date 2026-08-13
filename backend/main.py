"""
main.py
-------
FastAPI application entrypoint for the Speech Gender Recognition Agent API.
Provides CORS middleware configuration, a /health endpoint, and the
WebSocket route for real-time audio analysis.
"""

import sys
import os
from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware

# Ensure the root directory is in the path to import src/backend modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.websocket_handler import handle_audio_stream

app = FastAPI(
    title="Speech Gender Recognition Agent API",
    description="FastAPI WebSocket server for real-time acoustic speech classification.",
    version="1.0.0"
)

# Enable CORS for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
def health_check():
    """
    Health check endpoint for verification.
    """
    return {
        "status": "healthy",
        "service": "speech-gender-recognition-agent-backend",
        "message": "API backend is fully operational"
    }

@app.websocket("/ws/audio")
async def websocket_endpoint(websocket: WebSocket, sampleRate: int = 16000):
    """
    WebSocket endpoint for streaming raw audio.
    Accepts query parameter `sampleRate` (defaults to 16000 Hz).
    """
    await handle_audio_stream(websocket, sampleRate)
