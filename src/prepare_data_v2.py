
import numpy as np
import pandas as pd
import os
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import LabelEncoder

# Load improved features and labels
data = np.load("dataset_features_v2.npz")
X = data["X"]
y = data["y"]

# Load dataset information
df = pd.read_csv("dataset_labels.csv")

# Get actor IDs from RAVDESS filenames
groups = df["path"].apply(
    lambda path: os.path.basename(path).split("-")[-1].replace(".wav", "")
).values

# Convert emotion names into numeric labels
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

# First split: training + validation, and testing
split1 = GroupShuffleSplit(
    n_splits=1, test_size=0.20, random_state=42
)
train_val_idx, test_idx = next(
    split1.split(X, y_encoded, groups)
)

# Second split: training and validation
split2 = GroupShuffleSplit(
    n_splits=1, test_size=0.20, random_state=42
)
train_idx, val_idx = next(
    split2.split(
        X[train_val_idx],
        y_encoded[train_val_idx],
        groups[train_val_idx]
    )
)

# Create datasets

# Convert relative indexes into original dataset indexes
train_idx = train_val_idx[train_idx]
val_idx = train_val_idx[val_idx]

# Create datasets
X_train, y_train = X[train_idx], y_encoded[train_idx]
X_val, y_val = X[val_idx], y_encoded[val_idx]
X_test, y_test = X[test_idx], y_encoded[test_idx]

# Verify that actors do not overlap
train_actors = set(groups[train_idx])
val_actors = set(groups[val_idx])
test_actors = set(groups[test_idx])

assert train_actors.isdisjoint(val_actors)
assert train_actors.isdisjoint(test_actors)
assert val_actors.isdisjoint(test_actors)

# Save prepared data
np.savez_compressed(
    "prepared_data_v2.npz",
    X_train=X_train,
    y_train=y_train,
    X_val=X_val,
    y_val=y_val,
    X_test=X_test,
    y_test=y_test,
    classes=encoder.classes_
)

print("Improved data preparation completed!")
print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)
print("Emotion classes:", encoder.classes_)
print("Training actors:", sorted(train_actors))
print("Validation actors:", sorted(val_actors))
print("Testing actors:", sorted(test_actors))
print("Saved: prepared_data_v2.npz")
