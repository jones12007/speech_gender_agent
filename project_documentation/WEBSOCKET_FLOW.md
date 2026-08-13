# WebSocket Flow

```
Client (Vite React)                                    Server (FastAPI)
         |                                                    |
         | -------- Connection open (sampleRate query) ------> |
         | <------- Handshake completed --------------------- |
         |                                                    |
         | -- [Binary chunk: Float32 PCM (4096 frames)] ----> |
         |                                                    |
         | -- [Binary chunk: Float32 PCM (4096 frames)] ----> |
         |                                                    |
         |                                          [Buffer >= 1.0 sec]
         |                                          [Extract features]
         |                                          [Run MLP Pipeline]
         | <--- JSON { status: "success", prediction... } --- |
         |                                                    |
         | -- [Binary chunk: Float32 PCM (4096 frames)] ----> |
         |                                          [Slide 3.0s window]
         |                                          [Run MLP Pipeline]
         | <--- JSON { status: "success", prediction... } --- |
         |                                                    |
         | -------- Connection close request ----------------> |
         | <------- Connection closed ----------------------- |
```
