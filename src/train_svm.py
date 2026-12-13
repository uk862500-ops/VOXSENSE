
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import GridSearchCV

# Load original prepared data
data = np.load("prepared_data_v2.npz")

X_train = data["X_train"]
y_train = data["y_train"]
X_val = data["X_val"]
y_val = data["y_val"]
X_test = data["X_test"]
y_test = data["y_test"]
classes = data["classes"]

# Convert each audio sequence into statistical features
def extract_statistics(X):
    mean = np.mean(X, axis=1)
    std = np.std(X, axis=1)
    maximum = np.max(X, axis=1)
    minimum = np.min(X, axis=1)

    return np.concatenate(
        [mean, std, maximum, minimum], axis=1
    )

X_train_features = extract_statistics(X_train)
X_val_features = extract_statistics(X_val)
X_test_features = extract_statistics(X_test)

# Combine training and validation for model selection
X_train_all = np.concatenate(
    [X_train_features, X_val_features]
)
y_train_all = np.concatenate([y_train, y_val])

# SVM pipeline
pipeline = make_pipeline(
    StandardScaler(),
    SVC(kernel="rbf", class_weight="balanced")
)

# Tune hyperparameters using training/validation data only
search = GridSearchCV(
    pipeline,
    {
        "svc__C": [1, 10, 100],
        "svc__gamma": ["scale", 0.01, 0.001]
    },
    cv=3,
    scoring="accuracy",
    n_jobs=-1
)

print("Training SVM...")
search.fit(X_train_all, y_train_all)

print("Best parameters:", search.best_params_)

# Final test evaluation
best_model = search.best_estimator_
predictions = best_model.predict(X_test_features)

accuracy = accuracy_score(y_test, predictions) * 100

print("\nSVM TEST ACCURACY:")
print(f"{accuracy:.2f}%")

print("\nCLASSIFICATION REPORT:\n")
print(classification_report(
    y_test,
    predictions,
    labels=np.arange(len(classes)),
    target_names=classes,
    zero_division=0
))

import joblib
joblib.dump(best_model, "models/best_svm_emotion.pkl")

print("SVM model saved!")
