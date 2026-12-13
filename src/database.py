
import streamlit as st
from supabase import create_client

# Read private credentials
SUPABASE_URL = st.secrets["SUPABASE_URL"]
SUPABASE_KEY = st.secrets["SUPABASE_KEY"]

# Create database connection
supabase = create_client(
    SUPABASE_URL,
    SUPABASE_KEY
)


def save_prediction(emotion, confidence, audio_filename):

    data = {
        "emotion": emotion,
        "confidence": confidence,
        "audio_filename": audio_filename,
        "model_version": "SVM-v1"
    }

    response = (
        supabase
        .table("prediction_history")
        .insert(data)
        .execute()
    )

    return response.data


def get_prediction_history():

    response = (
        supabase
        .table("prediction_history")
        .select("*")
        .order("created_at", desc=True)
        .execute()
    )

    return response.data
