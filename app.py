
import os
import sys
import tempfile

import streamlit as st
import pandas as pd
import librosa
import librosa.display
import matplotlib.pyplot as plt

# Import project modules
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from predict_emotion import predict_emotion, EMOTIONS
from database import save_prediction, get_prediction_history


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="VOXSENSE | Voice Intelligence",
    page_icon="🎙️",
    layout="wide"
)


# =====================================================
# PREMIUM CSS DESIGN
# =====================================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #080d18, #111a2b, #080d18);
    color: #f5f5f5;
}

header {
    background: transparent !important;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

h1, h2, h3 {
    color: #f5d58a !important;
}

p, label {
    color: #d5d9e2;
}

.hero {
    text-align: center;
    padding: 35px 20px;
    border: 1px solid rgba(218, 180, 100, 0.35);
    border-radius: 20px;
    background: linear-gradient(120deg, #131e30, #1c2940);
    margin-bottom: 30px;
}

.hero-title {
    color: #f2d18b;
    font-size: 42px;
    font-weight: 800;
    letter-spacing: 3px;
}

.hero-subtitle {
    color: #b8c0ce;
    font-size: 16px;
    margin-top: 10px;
}

.gold-line {
    width: 90px;
    height: 3px;
    background: #d9b56d;
    margin: 15px auto;
    border-radius: 5px;
}

.panel {
    background: rgba(25, 37, 56, 0.9);
    border: 1px solid rgba(218, 180, 100, 0.25);
    border-radius: 16px;
    padding: 22px;
    margin-bottom: 20px;
}

.result-card {
    background: linear-gradient(135deg, #1b2a40, #263a50);
    border: 1px solid #d9b56d;
    border-radius: 18px;
    padding: 28px;
    text-align: center;
    margin: 20px 0;
}

.result-label {
    color: #c6ceda;
    font-size: 15px;
    letter-spacing: 2px;
}

.result-emotion {
    color: #f2d18b;
    font-size: 42px;
    font-weight: bold;
    margin-top: 10px;
}

div.stButton > button {
    background: linear-gradient(90deg, #b58a43, #f0d18b);
    color: #101827;
    border: none;
    border-radius: 10px;
    padding: 12px 25px;
    font-weight: bold;
    width: 100%;
}

div.stButton > button:hover {
    background: #ffe2a0;
    color: #080d18;
    border: none;
}

div[data-testid="stFileUploader"] {
    background: #172338;
    border: 1px dashed #c9a65e;
    border-radius: 12px;
    padding: 15px;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# HEADER
# =====================================================

st.markdown("""
<div class="hero">
    <div class="hero-title">VOXSENSE</div>
    <div class="gold-line"></div>
    <div class="hero-subtitle">
        INTELLIGENT SPEECH EMOTION RECOGNITION
    </div>
    <p>Discover the emotions hidden inside your voice.</p>
</div>
""", unsafe_allow_html=True)


# =====================================================
# SIDEBAR
# =====================================================

st.sidebar.title("🎙️ VOXSENSE")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    ["Emotion Detection", "Prediction History", "About Project"]
)


# =====================================================
# EMOTION DETECTION PAGE
# =====================================================

if page == "Emotion Detection":

    left, right = st.columns(2, gap="large")

    with left:

        st.markdown("### 🎙️ Voice Studio")

        st.markdown("""
        <div class="panel">
            <h3>Audio Input</h3>
            <p>Upload a recording or use your microphone.</p>
        </div>
        """, unsafe_allow_html=True)

        uploaded = st.file_uploader(
            "Upload voice recording",
            type=["wav", "mp3", "flac", "ogg", "m4a"]
        )

        recorded = st.audio_input("Record your voice")

        audio_file = recorded if recorded is not None else uploaded

        if audio_file is not None:
            st.audio(audio_file)

    with right:

        st.markdown("### ✨ Emotion Intelligence")

        st.markdown("""
        <div class="panel">
            <h3>Eight Emotion Categories</h3>
            <p>Angry · Calm · Disgust · Fearful</p>
            <p>Happy · Neutral · Sad · Surprised</p>
            <hr>
            <p>Powered by a trained SVM classifier
            using MFCC, Delta and Delta-Delta features.</p>
            <p>Prediction records are stored in an online database.</p>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    if audio_file is not None:

        if st.button("✦ ANALYZE MY VOICE", type="primary"):

            temp_path = None

            try:

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".wav"
                ) as temp_file:

                    temp_file.write(audio_file.getvalue())
                    temp_path = temp_file.name

                # Run emotion prediction
                with st.spinner("Analyzing vocal patterns..."):

                    result = predict_emotion(temp_path)

                # Save prediction to Supabase
                with st.spinner("Saving prediction to online database..."):

                    try:
                        save_prediction(
                            emotion=result["emotion"],
                            confidence=result["confidence"],
                            audio_filename=getattr(
                                audio_file,
                                "name",
                                "microphone_recording.wav"
                            )
                        )

                        database_saved = True

                    except Exception as db_error:

                        database_saved = False
                        st.error(
                            f"Prediction completed, but database saving failed: {db_error}"
                        )

                # Display prediction
                st.markdown("""
                <h2 style="text-align:center;">
                    Emotion Analysis Report
                </h2>
                """, unsafe_allow_html=True)

                st.markdown(f"""
                <div class="result-card">
                    <div class="result-label">DETECTED EMOTION</div>
                    <div class="result-emotion">
                        {result['emotion'].upper()}
                    </div>
                    <p>Voice analysis completed successfully</p>
                </div>
                """, unsafe_allow_html=True)

                if database_saved:
                    st.success("Prediction successfully saved to Supabase!")

                col1, col2 = st.columns(2)

                with col1:
                    st.metric(
                        "Approximate Score",
                        f"{result['confidence']}%"
                    )

                with col2:
                    st.metric(
                        "Emotion Categories",
                        "8"
                    )

                st.caption(
                    "The displayed score is derived from normalized "
                    "SVM decision scores. It is not a calibrated probability."
                )

                # Emotion chart
                st.markdown("### 📊 Emotion Score Analysis")

                scores_df = pd.DataFrame({
                    "Emotion": EMOTIONS,
                    "Score": result["scores"]
                })

                st.bar_chart(
                    scores_df.set_index("Emotion")
                )

                # Audio waveform
                st.markdown("### 🌊 Voice Waveform")

                audio, sr = librosa.load(
                    temp_path,
                    sr=22050
                )

                fig, ax = plt.subplots(figsize=(12, 3))

                fig.patch.set_facecolor("#172338")
                ax.set_facecolor("#172338")

                librosa.display.waveshow(
                    audio,
                    sr=sr,
                    ax=ax,
                    color="#e6c47e"
                )

                ax.set_title(
                    "Audio Signal",
                    color="#f2d18b"
                )

                ax.tick_params(colors="white")
                ax.set_xlabel("Time (seconds)", color="white")
                ax.set_ylabel("Amplitude", color="white")

                st.pyplot(fig)
                plt.close(fig)

            except Exception as error:

                st.error(f"Analysis failed: {error}")

            finally:

                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)

    else:

        st.info(
            "Upload an audio recording or record your voice to begin."
        )


# =====================================================
# PREDICTION HISTORY PAGE
# =====================================================

elif page == "Prediction History":

    st.markdown("## 📊 Online Prediction History")

    st.write(
        "View emotion predictions saved in your Supabase database."
    )

    if st.button("🔄 Refresh History"):

        st.rerun()

    try:

        history = get_prediction_history()

        if history:

            df = pd.DataFrame(history)

            # Format date
            if "created_at" in df.columns:

                df["created_at"] = pd.to_datetime(
                    df["created_at"],
                    errors="coerce"
                )

            # Statistics
            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric("Total Predictions", len(df))

            with col2:
                st.metric(
                    "Most Common Emotion",
                    df["emotion"].mode().iloc[0]
                )

            with col3:
                st.metric(
                    "Average Score",
                    f"{df['confidence'].mean():.2f}%"
                )

            st.divider()

            st.markdown("### Prediction Records")

            display_columns = [
                col for col in [
                    "id",
                    "created_at",
                    "emotion",
                    "confidence",
                    "audio_filename",
                    "model_version"
                ]
                if col in df.columns
            ]

            st.dataframe(
                df[display_columns],
                use_container_width=True,
                hide_index=True
            )

            st.markdown("### Emotion Distribution")

            emotion_counts = df["emotion"].value_counts()

            st.bar_chart(emotion_counts)

        else:

            st.info(
                "No prediction records found. Analyze your first voice recording!"
            )

    except Exception as error:

        st.error(f"Unable to load prediction history: {error}")


# =====================================================
# ABOUT PAGE
# =====================================================

elif page == "About Project":

    st.markdown("## About VOXSENSE")

    st.markdown("""
    <div class="panel">
        <h3>Speech-Based Human Emotion Recognition</h3>

        <p>
        VOXSENSE is an artificial intelligence application
        that analyzes speech audio and predicts the emotion
        expressed in the voice.
        </p>

        <h3>Technologies</h3>

        <p>Python | TensorFlow | Keras | Librosa</p>
        <p>Scikit-learn | Streamlit | Supabase | PostgreSQL</p>

        <h3>Emotion Categories</h3>

        <p>
        Angry, Calm, Disgust, Fearful,
        Happy, Neutral, Sad and Surprised.
        </p>

        <h3>Database</h3>

        <p>
        Prediction metadata is stored in an online
        PostgreSQL database using Supabase.
        </p>
    </div>
    """, unsafe_allow_html=True)


# =====================================================
# FOOTER
# =====================================================

st.markdown("""
<br>
<div style="
    text-align:center;
    padding:25px;
    color:#aab3c2;
    border-top:1px solid rgba(218,180,100,0.3);
">
    <span style="color:#e5c47d;font-weight:bold;">
        VOXSENSE
    </span>
    <br>
    Speech-Based Human Emotion Recognition
    <br>
    Deep Learning University Project
</div>
""", unsafe_allow_html=True)
