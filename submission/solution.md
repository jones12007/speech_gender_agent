# Solution

We built an end-to-end continuous real-time voice analysis system.

By capturing audio chunks via browser Web Audio APIs, streaming raw Float32 PCM arrays over WebSockets, buffering them in a rolling 3.0-second window on a FastAPI server, and applying the pre-trained scikit-learn MLP pipeline, we deliver real-time classifications.

To ensure prediction labels don't jitter, we average predictions over a sliding probability history window.
