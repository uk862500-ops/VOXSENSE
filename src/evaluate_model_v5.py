
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

# Load original, untouched test data
data = np.load("normalized_data_v2.npz")

X_test = data["X_test"]
y_test = data["y_test"]
classes = data["classes"]

# Load best Version 5 model
model = tf.keras.models.load_model(
    "models/best_emotion_model_v5.keras"
)

# Predictions
predictions = model.predict(X_test)
y_pred = np.argmax(predictions, axis=1)

# Accuracy
accuracy = np.mean(y_pred == y_test) * 100

print("\nVERSION 5 TEST ACCURACY:")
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
plt.imshow(cm, cmap="Blues")
plt.title("Version 5 Confusion Matrix")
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

plt.savefig("models/confusion_matrix_v5.png")
plt.show()

print("\nVersion 5 evaluation completed!")
