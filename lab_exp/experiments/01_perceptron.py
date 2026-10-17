"""
EXPERIMENT 1: Single-Layer Perceptron
Aim: Learn the AND logic gate and visualize its decision boundary.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import Perceptron
from sklearn.metrics import accuracy_score

OUTPUT = Path("outputs")
OUTPUT.mkdir(exist_ok=True)

# 1. Prepare AND-gate input patterns and expected labels.
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
y = np.array([0, 0, 0, 1])

# 2. Create and train the perceptron.
model = Perceptron(max_iter=1000, eta0=0.1, random_state=42, tol=1e-3)
model.fit(X, y)

# 3. Predict the output for each input.
predictions = model.predict(X)
print("\nEXPERIMENT 1 — SINGLE-LAYER PERCEPTRON")
print("-" * 48)
print(f"{'Input':<14}{'Expected':<12}{'Predicted':<12}")
for row, expected, predicted in zip(X.astype(int), y, predictions):
    print(f"{str(row.tolist()):<14}{expected:<12}{predicted:<12}")
print(f"\nAccuracy: {accuracy_score(y, predictions) * 100:.2f}%")

# 4. Visualize the training samples and learned decision regions.
xx, yy = np.meshgrid(np.linspace(-0.25, 1.25, 250),
                     np.linspace(-0.25, 1.25, 250))
grid = np.c_[xx.ravel(), yy.ravel()]
zz = model.predict(grid).reshape(xx.shape)

plt.figure(figsize=(7, 5))
plt.contourf(xx, yy, zz, alpha=0.25, cmap="coolwarm")
plt.scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm",
            edgecolors="black", s=180)
for (x1, x2), label in zip(X, y):
    plt.annotate(f"({int(x1)}, {int(x2)}) → {label}",
                 (x1, x2), xytext=(7, 7), textcoords="offset points")
plt.xlabel("Input x1")
plt.ylabel("Input x2")
plt.title("Single-Layer Perceptron — AND Gate")
plt.xticks([0, 1])
plt.yticks([0, 1])
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig(OUTPUT / "01_perceptron_decision_boundary.png", dpi=160)
plt.show()
print(f"Visual saved to: {OUTPUT / '01_perceptron_decision_boundary.png'}")
