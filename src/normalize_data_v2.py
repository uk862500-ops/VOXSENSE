
import numpy as np

# Load prepared data
data = np.load("prepared_data_v2.npz")

X_train = data["X_train"]
X_val = data["X_val"]
X_test = data["X_test"]

y_train = data["y_train"]
y_val = data["y_val"]
y_test = data["y_test"]
classes = data["classes"]

# Calculate statistics using training data only
mean = np.mean(X_train, axis=(0, 1), keepdims=True)
std = np.std(X_train, axis=(0, 1), keepdims=True)

# Avoid division by zero
std = np.where(std == 0, 1, std)

# Normalize all datasets using training statistics
X_train = (X_train - mean) / std
X_val = (X_val - mean) / std
X_test = (X_test - mean) / std

# Save normalized data
np.savez_compressed(
    "normalized_data_v2.npz",
    X_train=X_train,
    y_train=y_train,
    X_val=X_val,
    y_val=y_val,
    X_test=X_test,
    y_test=y_test,
    classes=classes,
    mean=mean,
    std=std
)

print("Normalization completed!")
print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)
print("Testing shape:", X_test.shape)
print("Saved: normalized_data_v2.npz")
