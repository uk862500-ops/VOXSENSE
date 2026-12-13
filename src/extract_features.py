
import os
import numpy as np
import pandas as pd
import librosa

# Paths
CSV_PATH = "dataset_labels.csv"
OUTPUT_PATH = "dataset_features.npz"

# MFCC settings
SAMPLE_RATE = 22050
N_MFCC = 40
MAX_PAD_LEN = 174

# Load dataset information
df = pd.read_csv(CSV_PATH)

features = []
labels = []

print("Starting MFCC feature extraction...")

for index, row in df.iterrows():

    file_path = row["path"]
    emotion = row["emotion"]

    # Load audio
    audio, sr = librosa.load(
        file_path,
        sr=SAMPLE_RATE,
        duration=3.0
    )

    # Extract MFCC features
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=N_MFCC
    )

    # Pad or truncate features
    if mfcc.shape[1] < MAX_PAD_LEN:
        pad_width = MAX_PAD_LEN - mfcc.shape[1]
        mfcc = np.pad(
            mfcc,
            pad_width=((0, 0), (0, pad_width)),
            mode="constant"
        )
    else:
        mfcc = mfcc[:, :MAX_PAD_LEN]

    features.append(mfcc)
    labels.append(emotion)

    if (index + 1) % 100 == 0:
        print(f"Processed {index + 1}/{len(df)} audio files")

# Convert lists into arrays
X = np.array(features)
y = np.array(labels)

# Save extracted features
np.savez_compressed(
    OUTPUT_PATH,
    X=X,
    y=y
)

print("\nFeature extraction completed!")
print("Feature shape:", X.shape)
print("Labels shape:", y.shape)
print("Saved file:", OUTPUT_PATH)
