
import os
import pandas as pd

# Dataset location
DATASET_PATH = "dataset"

# Emotion labels
emotion_labels = {
    "01": "Neutral",
    "02": "Calm",
    "03": "Happy",
    "04": "Sad",
    "05": "Angry",
    "06": "Fearful",
    "07": "Disgust",
    "08": "Surprised"
}

data = []

# Read all actor folders
for actor_folder in os.listdir(DATASET_PATH):

    actor_path = os.path.join(DATASET_PATH, actor_folder)

    if os.path.isdir(actor_path):

        for filename in os.listdir(actor_path):

            if filename.endswith(".wav"):

                parts = filename.split("-")

                emotion_code = parts[2]

                emotion = emotion_labels[emotion_code]

                file_path = os.path.join(actor_path, filename)

                data.append({
                    "filename": filename,
                    "path": file_path,
                    "emotion": emotion,
                    "actor": actor_folder
                })

# Create DataFrame
df = pd.DataFrame(data)

# Save dataset information
df.to_csv("dataset_labels.csv", index=False)

print("Dataset preparation completed!")
print("Total audio files:", len(df))
print("\nEmotion distribution:")
print(df["emotion"].value_counts())
