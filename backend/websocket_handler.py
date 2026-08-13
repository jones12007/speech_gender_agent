"""
websocket_handler.py
--------------------
Handles WebSocket connections from the frontend, receiving raw Float32 PCM
binary audio chunks, and sending back prediction results (prediction label,
confidence scores, probabilities, etc.) in JSON format.
"""

import os
import sys
from datetime import datetime
import numpy as np
from fastapi import WebSocket, WebSocketDisconnect

# Ensure the root directory is in the path to import src/backend modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.audio_processor import AudioProcessor
from backend.model_service import ModelService

async def handle_audio_stream(websocket: WebSocket, sample_rate: int):
    """
    Accepts WebSocket connection, processes incoming PCM float32 chunks,
    runs the ML pipeline using a rolling audio buffer, and returns smoothed
    predictions to the frontend.
    """
    await websocket.accept()
    
    audio_processor = AudioProcessor(max_seconds=3.0)  # 3-second rolling window
    model_service = ModelService(smoothing_window=5)   # Smooth over last 5 predictions
    
    try:
        while True:
            # Receive binary chunk from client
            data = await websocket.receive_bytes()
            
            # Convert bytes to float32 numpy array
            chunk = np.frombuffer(data, dtype=np.float32)
            
            # Append chunk to rolling buffer
            audio_processor.append_chunk(chunk)
            
            # Check if we have at least 1.0 second of audio to perform feature extraction
            if audio_processor.has_minimum_audio(sample_rate, min_seconds=1.0):
                # Save the rolling buffer to a temporary WAV file
                temp_wav = audio_processor.save_to_temp_wav(sample_rate)
                
                try:
                    # Run inference on the temp WAV file
                    result = model_service.predict(temp_wav)
                    
                    # Prepare successful response
                    response = {
                        "status": "success",
                        "prediction": result["prediction"],
                        "confidence": result["confidence"],
                        "probabilities": result["probabilities"],
                        "model_name": result["model_name"],
                        "timestamp": datetime.now().isoformat()
                    }
                    await websocket.send_json(response)
                    
                except ValueError as e:
                    # Capture specific audio length/silence validation errors
                    err_msg = str(e)
                    if "too short" in err_msg or "silence" in err_msg or "empty" in err_msg:
                        await websocket.send_json({
                            "status": "insufficient_speech",
                            "prediction": "Insufficient speech",
                            "confidence": None,
                            "timestamp": datetime.now().isoformat(),
                            "details": err_msg
                        })
                    else:
                        await websocket.send_json({
                            "status": "error",
                            "error": f"Invalid audio: {err_msg}",
                            "timestamp": datetime.now().isoformat()
                        })
                except Exception as e:
                    await websocket.send_json({
                        "status": "error",
                        "error": f"Prediction error: {str(e)}",
                        "timestamp": datetime.now().isoformat()
                    })
                finally:
                    # Cleanup the temporary file
                    if os.path.exists(temp_wav):
                        try:
                            os.remove(temp_wav)
                        except Exception:
                            pass
            else:
                # Accumulating buffer
                await websocket.send_json({
                    "status": "accumulating",
                    "prediction": "Accumulating audio...",
                    "confidence": None,
                    "timestamp": datetime.now().isoformat()
                })
                
    except WebSocketDisconnect:
        # Client disconnected normally
        pass
    except Exception as e:
        # Log other errors
        print(f"[WebSocket] Handler exception: {e}")
    finally:
        audio_processor.clear()
        model_service.clear_history()
