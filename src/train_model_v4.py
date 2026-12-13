
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Conv1D, MaxPooling1D, BatchNormalization,
    Bidirectional, LSTM, Dense, Dropout,
    GlobalAveragePooling1D, GlobalMaxPooling1D,
    Concatenate
)
from tensorflow.keras.regularizers import l2
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
)
from tensorflow.keras.optimizers import Adam
import os

# Reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# Load normalized data
data = np.load("normalized_data_v2.npz")

X_train = data["X_train"]
y_train = data["y_train"]
X_val = data["X_val"]
y_val = data["y_val"]

print("Training data:", X_train.shape)
print("Validation data:", X_val.shape)

# Build CNN-BiLSTM model
inputs = Input(shape=(174, 120))

# First convolution block
x = Conv1D(
    64, kernel_size=5, padding="same",
    activation="relu", kernel_regularizer=l2(0.001)
)(inputs)
x = BatchNormalization()(x)
x = MaxPooling1D(pool_size=2)(x)
x = Dropout(0.3)(x)

# Second convolution block
x = Conv1D(
    128, kernel_size=3, padding="same",
    activation="relu", kernel_regularizer=l2(0.001)
)(x)
x = BatchNormalization()(x)
x = MaxPooling1D(pool_size=2)(x)
x = Dropout(0.3)(x)

# Bidirectional LSTM
x = Bidirectional(
    LSTM(64, return_sequences=True, dropout=0.3)
)(x)

# Combine average and maximum pooling
avg_pool = GlobalAveragePooling1D()(x)
max_pool = GlobalMaxPooling1D()(x)
x = Concatenate()([avg_pool, max_pool])

# Classification layers
x = Dense(128, activation="relu", kernel_regularizer=l2(0.001))(x)
x = Dropout(0.5)(x)

outputs = Dense(8, activation="softmax")(x)

model = Model(inputs=inputs, outputs=outputs)

# Compile
model.compile(
    optimizer=Adam(learning_rate=0.0005),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# Create models folder if needed
os.makedirs("models", exist_ok=True)

# Training callbacks
callbacks = [
    ModelCheckpoint(
        "models/best_emotion_model_v4.keras",
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    ),
    EarlyStopping(
        monitor="val_loss",
        patience=12,
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=4,
        min_lr=0.00001,
        verbose=1
    )
]

# Train
history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=60,
    batch_size=32,
    callbacks=callbacks,
    verbose=1
)

# Save final model
model.save("models/emotion_model_v4.keras")

print("\nVersion 4 training completed!")
print("Best validation accuracy:",
      round(max(history.history["val_accuracy"]) * 100, 2), "%")
print("Best model: models/best_emotion_model_v4.keras")
print("Final model: models/emotion_model_v4.keras")
