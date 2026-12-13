
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# 1. Load normalized test data
data = np.load("normalized_data.npz")

X_test = data["X_test"]
y_test = data["y_test"]
classes = data["classes"]

# 2. Load Version 3 best model
model = load_model(
    "models/best_emotion_model_v3.keras"
)

# 3. Predict emotions
predictions = model.predict(X_test)

y_pred = np.argmax(predictions, axis=1)

# 4. Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nVERSION 3 TEST ACCURACY:")
print(round(accuracy * 100, 2), "%")

# 5. Classification report
print("\nCLASSIFICATION REPORT:\n")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=classes,
        zero_division=0
    )
)

# 6. Confusion matrix
cm = confusion_matrix(y_test, y_pred)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=classes
)

display.plot(
    cmap="Blues",
    xticks_rotation=45
)

plt.title("Voice Emotion Recognition - Version 3")
plt.tight_layout()

plt.savefig("models/confusion_matrix_v3.png")

plt.show()

print("\nVersion 3 evaluation completed!")
