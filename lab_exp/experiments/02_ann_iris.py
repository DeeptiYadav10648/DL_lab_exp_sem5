"""
EXPERIMENT 2: Artificial Neural Network (ANN) using Iris
Aim: Classify Iris flowers into three species and visualize the confusion matrix.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay

OUTPUT = Path("outputs")
OUTPUT.mkdir(exist_ok=True)

# 1. Load the Iris dataset.
iris = load_iris()
X, y = iris.data, iris.target

# 2. Split data while preserving class proportions.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Standardize using training-set statistics only.
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 4. Build and train a feed-forward ANN (two hidden layers).
model = MLPClassifier(
    hidden_layer_sizes=(16, 8), activation="relu",
    solver="adam", max_iter=2000, random_state=42
)
model.fit(X_train, y_train)

# 5. Evaluate the trained network.
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("\nEXPERIMENT 2 — ANN WITH IRIS DATASET")
print("-" * 48)
print(f"Test accuracy: {accuracy * 100:.2f}%")
print("\nClassification report:")
print(classification_report(
    y_test, y_pred, target_names=iris.target_names, zero_division=0
))

# 6. Plot the confusion matrix.
fig, ax = plt.subplots(figsize=(7, 5))
ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, display_labels=iris.target_names,
    cmap="Blues", values_format="d", ax=ax
)
ax.set_title("ANN on Iris — Confusion Matrix")
fig.tight_layout()
fig.savefig(OUTPUT / "02_ann_iris_confusion_matrix.png", dpi=160)
plt.show()

# 7. Predict the species for a sample flower.
sample = np.array([[5.1, 3.5, 1.4, 0.2]])
sample_scaled = scaler.transform(sample)
predicted = iris.target_names[model.predict(sample_scaled)[0]]
print(f"Sample [5.1, 3.5, 1.4, 0.2] predicted species: {predicted}")
print(f"Visual saved to: {OUTPUT / '02_ann_iris_confusion_matrix.png'}")
