
import numpy as np
import pandas as pd
import librosa

# =================================
# 1. SETTINGS
# =================================

CSV_PATH = "dataset_labels.csv"
OUTPUT_PATH = "dataset_features_v2.npz"

SAMPLE_RATE = 22050
N_MFCC = 40
MAX_PAD_LEN = 174

# =================================
# 2. LOAD DATASET
# =================================

df = pd.read_csv(CSV_PATH)

features = []
labels = []

print("Starting improved feature extraction...")

# =================================
# 3. EXTRACT AUDIO FEATURES
# =================================

for index, row in df.iterrows():

    file_path = row["path"]
    emotion = row["emotion"]

    # Load audio
    audio, sr = librosa.load(
        file_path,
        sr=SAMPLE_RATE,
        duration=3.0
    )

    # Extract MFCC
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=N_MFCC
    )

    # Extract Delta MFCC
    delta = librosa.feature.delta(
        mfcc,
        order=1
    )

    # Extract Delta-Delta MFCC
    delta2 = librosa.feature.delta(
        mfcc,
        order=2
    )

    # Combine all three features
    combined = np.concatenate(
        [mfcc, delta, delta2],
        axis=0
    )

    # Convert to time-major format
    combined = combined.T

    # Pad or truncate to fixed length
    if combined.shape[0] < MAX_PAD_LEN:

        pad_width = MAX_PAD_LEN - combined.shape[0]

        combined = np.pad(
            combined,
            ((0, pad_width), (0, 0)),
            mode="constant"
        )

    else:

        combined = combined[:MAX_PAD_LEN, :]

    features.append(combined)
    labels.append(emotion)

    # Progress message
    if (index + 1) % 100 == 0:

        print(
            f"Processed {index + 1}/{len(df)} files"
        )

# =================================
# 4. CONVERT TO NUMPY ARRAYS
# =================================

X = np.array(features)
y = np.array(labels)

# =================================
# 5. SAVE FEATURES
# =================================

np.savez_compressed(
    OUTPUT_PATH,
    X=X,
    y=y
)

print("\nFeature extraction completed!")

print("Feature shape:", X.shape)
print("Labels shape:", y.shape)

print("Saved:", OUTPUT_PATH)
