# Project Overview

## Context
The Speech Gender Recognition Agent is an academic and practical AI application that processes human voice recordings to classify them into acoustic categories ('male' or 'female') using classical machine learning models trained on tabular voice statistics.

## Problem Statement
The original system allowed only static file uploads via a Streamlit interface. This created high friction, making it impossible to perform continuous, real-time analysis of active speech. Real-world applications require instant, responsive feedback as the user speaks.

## Solution
We upgraded the system to a continuous, real-time application using:
- A **React Frontend** that captures microphone streams using browser Web Audio APIs.
- A **FastAPI Backend** receiving binary Float32 PCM chunks via a **WebSocket** connection.
- An **Audio Processor** that maintains a rolling 3-second buffer to run feature extraction on the fly.
- A **Prediction Smoother** that stabilizes results by averaging class probabilities over a window of 5 inference cycles.
