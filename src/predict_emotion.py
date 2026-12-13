
import numpy as np
import librosa
import joblib

# Model configuration
MODEL_PATH = "models/best_svm_emotion.pkl"
SAMPLE_RATE = 22050
N_MFCC = 40
MAX_PAD_LEN = 174

EMOTIONS = [
    "Angry",
    "Calm",
    "Disgust",
    "Fearful",
    "Happy",
    "Neutral",
    "Sad",
    "Surprised"
]

# Load trained SVM model
model = joblib.load(MODEL_PATH)


def extract_audio_features(audio_path):

    # Load audio
    audio, sr = librosa.load(
        audio_path,
        sr=SAMPLE_RATE,
        duration=3.0
    )

    # Extract MFCC
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=N_MFCC
    )

    # Extract Delta and Delta-Delta
    delta = librosa.feature.delta(mfcc, order=1)
    delta2 = librosa.feature.delta(mfcc, order=2)

    # Combine all features
    combined = np.concatenate(
        [mfcc, delta, delta2],
        axis=0
    ).T

    # Pad or truncate
    if combined.shape[0] < MAX_PAD_LEN:
        pad_width = MAX_PAD_LEN - combined.shape[0]

        combined = np.pad(
            combined,
            ((0, pad_width), (0, 0)),
            mode="constant"
        )
    else:
        combined = combined[:MAX_PAD_LEN, :]

    # Extract statistical features
    mean = np.mean(combined, axis=0)
    std = np.std(combined, axis=0)
    maximum = np.max(combined, axis=0)
    minimum = np.min(combined, axis=0)

    features = np.concatenate(
        [mean, std, maximum, minimum]
    )

    return features.reshape(1, -1)


def predict_emotion(audio_path):

    features = extract_audio_features(audio_path)

    # Predict emotion
    prediction = model.predict(features)[0]

    # SVM decision scores
    scores = model.decision_function(features)[0]

    # Convert decision scores to a normalized display score
    shifted = scores - np.max(scores)
    probabilities = np.exp(shifted) / np.sum(np.exp(shifted))

    confidence = float(probabilities[prediction]) * 100

    return {
        "emotion": EMOTIONS[prediction],
        "confidence": round(confidence, 2),
        "scores": probabilities
    }


if __name__ == "__main__":

    print("Emotion prediction engine loaded successfully!")
    print("Available emotions:", EMOTIONS)
