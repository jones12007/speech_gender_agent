"""
app.py
------
Streamlit entry point for the Speech-Based Gender Recognition Agent.

This file is intentionally "thin" -- it only handles UI layout and wiring.
All real logic lives in src/: feature extraction, prediction, reporting,
and logging. This separation means the ML/agent logic can be tested and
reused independently of Streamlit (see tests/).
"""

import os
import tempfile

import pandas as pd
import streamlit as st

from src.predictor import predict_from_wav, ModelNotFoundError, FeatureMismatchError
from src.report_generator import generate_report
from src.database import log_prediction, get_all_logs, clear_logs

st.set_page_config(page_title="Speech-Based Gender Recognition Agent", page_icon="🎙️", layout="wide")


def sidebar_nav():
    st.sidebar.title("🎙️ Voice Analysis Agent")
    return st.sidebar.radio("Navigate", ["Home", "Voice Analysis", "History"])


def page_home():
    st.title("Speech-Based Gender Recognition Agent")
    st.write(
        "An academic AI agent that classifies a speech recording using a "
        "machine-learning model trained on acoustic features (pitch, "
        "spectral shape, frequency statistics)."
    )

    st.subheader("How it works")
    st.markdown("""
1. You upload a `.wav` recording.
2. The agent extracts 20 acoustic features from the audio (Librosa).
3. The same features are fed into a trained ML pipeline (scaler + classifier).
4. The model outputs a predicted class and, when available, a confidence score.
5. A plain-language analysis report is generated and logged.
""")

    st.subheader("Important limitations")
    st.warning(
        "This is a machine-learning classification based on acoustic "
        "characteristics and dataset labels. It is probabilistic and may "
        "be incorrect. It should not be interpreted as determining a "
        "person's biological sex or gender identity with certainty. "
        "Feature extraction from raw audio is an approximation of the "
        "original R-based feature set the model was trained on."
    )

    try:
        comparison = pd.read_csv("reports/model_comparison.csv")
        st.subheader("Model performance (test set)")
        st.dataframe(comparison, use_container_width=True)
    except FileNotFoundError:
        st.info("Model comparison table not found yet — run `python src/train_models.py` first.")


def page_voice_analysis():
    st.title("Voice Analysis")
    st.write("Upload a WAV recording to analyze.")

    uploaded_file = st.file_uploader("Choose a WAV file", type=["wav"])

    if uploaded_file is None:
        st.info("Upload a .wav file to get started.")
        return

    st.audio(uploaded_file, format="audio/wav")

    if not uploaded_file.name.lower().endswith(".wav"):
        st.error("Invalid file type. Please upload a .wav file.")
        return

    if st.button("Run Analysis", type="primary"):
        with st.spinner("Extracting features and running prediction..."):
            try:
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                    tmp.write(uploaded_file.getvalue())
                    tmp_path = tmp.name

                if os.path.getsize(tmp_path) == 0:
                    st.error("The uploaded audio file is empty.")
                    return

                result = predict_from_wav(tmp_path)

            except ModelNotFoundError:
                st.error(
                    "The trained model could not be found. Please run "
                    "`python src/train_models.py` to train and save the models first."
                )
                return
            except FeatureMismatchError as e:
                st.error(f"Feature mismatch between training and inference: {e}")
                return
            except ValueError as e:
                st.error(f"Could not process this audio file: {e}")
                return
            except Exception as e:
                st.error(f"An unexpected error occurred while analyzing this file: {e}")
                return
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

        col1, col2 = st.columns(2)
        with col1:
            st.metric("Predicted Class", result.predicted_class)
        with col2:
            conf_display = f"{result.confidence * 100:.1f}%" if result.confidence is not None else "N/A"
            st.metric("Confidence", conf_display)

        if result.probabilities:
            st.subheader("Class Probabilities")
            proba_df = pd.DataFrame(
                {"class": list(result.probabilities.keys()), "probability": list(result.probabilities.values())}
            )
            st.bar_chart(proba_df.set_index("class"))

        st.subheader("Extracted Acoustic Features")
        feat_df = pd.DataFrame(
            {"feature": list(result.features.keys()), "value": list(result.features.values())}
        )
        st.dataframe(feat_df, use_container_width=True)

        st.subheader("Analysis Report")
        report_md = generate_report(result, uploaded_file.name)
        st.markdown(report_md)

        try:
            log_prediction(
                filename=uploaded_file.name,
                model_name=result.model_name,
                predicted_class=result.predicted_class,
                confidence=result.confidence,
                audio_duration=result.audio_metadata["duration_seconds"],
            )
        except Exception as e:
            st.warning(f"Prediction succeeded but could not be logged: {e}")


def page_history():
    st.title("Prediction History")

    try:
        logs = get_all_logs()
    except Exception as e:
        st.error(f"Could not load history: {e}")
        return

    if not logs:
        st.info("No predictions logged yet.")
        return

    df = pd.DataFrame(logs)[["timestamp", "filename", "model_name", "predicted_class", "confidence", "audio_duration"]]
    st.dataframe(df, use_container_width=True)

    if st.button("Clear Logs", type="secondary"):
        clear_logs()
        st.success("Logs cleared.")
        st.rerun()


def main():
    page = sidebar_nav()
    if page == "Home":
        page_home()
    elif page == "Voice Analysis":
        page_voice_analysis()
    elif page == "History":
        page_history()


if __name__ == "__main__":
    main()
