
import numpy as np
import tensorflow as tf
import os

from sklearn.utils.class_weight import compute_class_weight

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input,
    Conv1D,
    MaxPooling1D,
    BatchNormalization,
    LSTM,
    Dropout,
    Dense
)
from tensorflow.keras.regularizers import l2


# ==========================================
# 1. LOAD NORMALIZED DATASET
# ==========================================

data = np.load("normalized_data.npz")

X_train = data["X_train"]
y_train = data["y_train"]

X_val = data["X_val"]
y_val = data["y_val"]

print("Training data:", X_train.shape)
print("Validation data:", X_val.shape)


# ==========================================
# 2. CALCULATE CLASS WEIGHTS
# ==========================================

classes = np.unique(y_train)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

class_weights = {
    int(class_id): float(weight)
    for class_id, weight in zip(classes, weights)
}

print("\nClass weights:")
print(class_weights)


# ==========================================
# 3. BUILD CNN-LSTM MODEL
# ==========================================

model = Sequential([

    Input(shape=(174, 40)),

    Conv1D(
        64,
        kernel_size=3,
        activation="relu",
        kernel_regularizer=l2(0.001)
    ),

    BatchNormalization(),

    MaxPooling1D(pool_size=2),

    Dropout(0.3),

    Conv1D(
        128,
        kernel_size=3,
        activation="relu",
        kernel_regularizer=l2(0.001)
    ),

    BatchNormalization(),

    MaxPooling1D(pool_size=2),

    Dropout(0.3),

    LSTM(64, dropout=0.3),

    Dense(
        64,
        activation="relu",
        kernel_regularizer=l2(0.001)
    ),

    Dropout(0.4),

    Dense(8, activation="softmax")
])


# ==========================================
# 4. COMPILE MODEL
# ==========================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0005
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nMODEL ARCHITECTURE:")
model.summary()


# ==========================================
# 5. CREATE MODELS FOLDER
# ==========================================

os.makedirs("models", exist_ok=True)


# ==========================================
# 6. TRAINING CALLBACKS
# ==========================================

early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True
)

checkpoint = tf.keras.callbacks.ModelCheckpoint(
    "models/best_emotion_model_v3.keras",
    monitor="val_loss",
    save_best_only=True
)


# ==========================================
# 7. TRAIN MODEL
# ==========================================

print("\nStarting Version 3 training...\n")

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=60,
    batch_size=32,
    callbacks=[early_stop, checkpoint],
    class_weight=class_weights
)


# ==========================================
# 8. SAVE FINAL MODEL
# ==========================================

model.save("models/emotion_model_v3.keras")

print("\nVersion 3 training completed!")

print(
    "Best validation accuracy:",
    round(max(history.history["val_accuracy"]) * 100, 2),
    "%"
)

print("Best model saved in models folder.")
