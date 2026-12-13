
import numpy as np
import pandas as pd

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import GroupShuffleSplit

# Load extracted features
data = np.load("dataset_features.npz")

X = data["X"]
y = data["y"]

# Load actor information
df = pd.read_csv("dataset_labels.csv")
groups = df["actor"].values

# Convert emotion names into numbers
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

print("Emotion classes:")
for index, emotion in enumerate(encoder.classes_):
    print(index, "=", emotion)

# First split: training + validation and testing
split1 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_val_idx, test_idx = next(
    split1.split(X, y_encoded, groups)
)

# Second split: training and validation
split2 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.1875,
    random_state=42
)

train_idx, val_idx = next(
    split2.split(
        X[train_val_idx],
        y_encoded[train_val_idx],
        groups[train_val_idx]
    )
)

# Prepare the datasets
X_train = X[train_val_idx][train_idx].transpose(0, 2, 1)
X_val = X[train_val_idx][val_idx].transpose(0, 2, 1)
X_test = X[test_idx].transpose(0, 2, 1)

y_train = y_encoded[train_val_idx][train_idx]
y_val = y_encoded[train_val_idx][val_idx]
y_test = y_encoded[test_idx]

# Save prepared data
np.savez_compressed(
    "prepared_data.npz",
    X_train=X_train,
    X_val=X_val,
    X_test=X_test,
    y_train=y_train,
    y_val=y_val,
    y_test=y_test,
    classes=encoder.classes_
)

print("\nData preparation completed!")
print("Training:", X_train.shape, y_train.shape)
print("Validation:", X_val.shape, y_val.shape)
print("Testing:", X_test.shape, y_test.shape)

print("\nUnique actors:")
print("Training:", len(set(groups[train_val_idx][train_idx])))
print("Validation:", len(set(groups[train_val_idx][val_idx])))
print("Testing:", len(set(groups[test_idx])))

print("\nSaved: prepared_data.npz")
