
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix

# Load normalized test data
data = np.load("normalized_data_v2.npz")

X_test = data["X_test"]
y_test = data["y_test"]
classes = data["classes"]

# Load best Version 4 model
model = tf.keras.models.load_model(
    "models/best_emotion_model_v4.keras"
)

# Predict emotions
predictions = model.predict(X_test)
y_pred = np.argmax(predictions, axis=1)

# Calculate accuracy
accuracy = np.mean(y_pred == y_test) * 100

print("\nVERSION 4 TEST ACCURACY:")
print(f"{accuracy:.2f}%")

# Classification report
print("\nCLASSIFICATION REPORT:\n")
print(classification_report(
    y_test,
    y_pred,
    labels=np.arange(len(classes)),
    target_names=classes,
    zero_division=0
))

# Confusion matrix
cm = confusion_matrix(
    y_test,
    y_pred,
    labels=np.arange(len(classes))
)

plt.figure(figsize=(10, 8))
plt.imshow(cm, interpolation="nearest", cmap="Blues")
plt.title("Version 4 Confusion Matrix")
plt.colorbar()

plt.xticks(
    np.arange(len(classes)),
    classes,
    rotation=45
)
plt.yticks(np.arange(len(classes)), classes)

plt.xlabel("Predicted Emotion")
plt.ylabel("Actual Emotion")
plt.tight_layout()

plt.savefig("models/confusion_matrix_v4.png")
plt.show()

print("\nVersion 4 evaluation completed!")
print("Confusion matrix saved in models folder.")
