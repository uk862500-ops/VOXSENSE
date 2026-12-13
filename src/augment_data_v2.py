
import numpy as np

# Reproducible random generator
rng = np.random.default_rng(42)

# Load normalized datasets
data = np.load("normalized_data_v2.npz")

X_train = data["X_train"].astype(np.float32)
y_train = data["y_train"]

X_val = data["X_val"]
y_val = data["y_val"]

X_test = data["X_test"]
y_test = data["y_test"]

classes = data["classes"]

def augment_sample(sample):
    # Make a copy of the original sample
    augmented = sample.copy()

    # 1. Add small Gaussian noise
    noise = rng.normal(
        loc=0.0,
        scale=0.03,
        size=augmented.shape
    ).astype(np.float32)

    augmented = augmented + noise

    # 2. Time masking: hide a few consecutive frames
    time_width = rng.integers(1, 13)
    time_start = rng.integers(
        0, augmented.shape[0] - time_width + 1
    )

    augmented[
        time_start:time_start + time_width, :
    ] = 0

    # 3. Feature masking: hide a few feature channels
    feature_width = rng.integers(1, 13)
    feature_start = rng.integers(
        0, augmented.shape[1] - feature_width + 1
    )

    augmented[
        :, feature_start:feature_start + feature_width
    ] = 0

    return augmented


print("Starting training data augmentation...")

# Create one augmented copy of each training sample
X_augmented = np.array(
    [augment_sample(sample) for sample in X_train],
    dtype=np.float32
)

# Combine original and augmented training samples
X_train_new = np.concatenate(
    [X_train, X_augmented],
    axis=0
)

y_train_new = np.concatenate(
    [y_train, y_train],
    axis=0
)

# Shuffle training data
indices = rng.permutation(len(X_train_new))
X_train_new = X_train_new[indices]
y_train_new = y_train_new[indices]

# Save augmented dataset
np.savez_compressed(
    "augmented_data_v2.npz",
    X_train=X_train_new,
    y_train=y_train_new,
    X_val=X_val,
    y_val=y_val,
    X_test=X_test,
    y_test=y_test,
    classes=classes
)

print("\nAugmentation completed!")
print("Original training samples:", len(X_train))
print("New training samples:", len(X_train_new))
print("Validation samples:", len(X_val))
print("Testing samples:", len(X_test))
print("Training shape:", X_train_new.shape)
print("Saved: augmented_data_v2.npz")
