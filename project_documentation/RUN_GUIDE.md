# Run Guide

## Starting the Backend
From the project root directory, run the FastAPI server using Uvicorn:
```bash
venv/Scripts/python -m uvicorn backend.main:app --reload --port 8000
```
Verify the health check is active at: [http://localhost:8000/health](http://localhost:8000/health)

## Starting the Frontend
From the `frontend/` directory, start the Vite development server:
```bash
npm run dev
```
Open your browser and navigate to the printed URL (typically [http://localhost:5173/](http://localhost:5173/)).

## Running the Fallback Streamlit App
If you wish to run the original upload-based UI:
```bash
venv/Scripts/python -m streamlit run app.py
```
