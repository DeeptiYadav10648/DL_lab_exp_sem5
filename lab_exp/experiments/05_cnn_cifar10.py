"""
EXPERIMENT 5: CNN for Image Classification using CIFAR-10
Aim: Classify color images into ten object categories.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

OUTPUT = Path("outputs")
OUTPUT.mkdir(exist_ok=True)
tf.keras.utils.set_random_seed(42)

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

# 1. Load CIFAR-10 (32x32 RGB images).
(X_train, y_train), (X_test, y_test) = tf.keras.datasets.cifar10.load_data()
y_train = y_train.flatten()
y_test = y_test.flatten()

# 2. Normalize RGB pixel values.
X_train = X_train.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0

# 3. Build a CNN with three convolution/pooling stages.
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(32, 32, 3)),
    tf.keras.layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
    tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),
    tf.keras.layers.MaxPooling2D((2, 2)),

    tf.keras.layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
    tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
    tf.keras.layers.MaxPooling2D((2, 2)),

    tf.keras.layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
    tf.keras.layers.MaxPooling2D((2, 2)),

    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.4),
    tf.keras.layers.Dense(10, activation="softmax")
])

# 4. Compile.
model.compile(optimizer="adam",
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])
model.summary()

# 5. Train. Increase epochs for a more accurate model if time allows.
history = model.fit(
    X_train, y_train, epochs=10, batch_size=128,
    validation_split=0.1, verbose=1
)

# 6. Evaluate using the held-out test dataset.
test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
print("\nEXPERIMENT 5 — CNN WITH CIFAR-10")
print("-" * 48)
print(f"Test loss: {test_loss:.4f}")
print(f"Test accuracy: {test_accuracy * 100:.2f}%")

# 7. Plot training and validation metrics.
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(history.history["accuracy"], label="Training")
axes[0].plot(history.history["val_accuracy"], label="Validation")
axes[0].set_title("Accuracy per Epoch")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy")
axes[0].legend()
axes[0].grid(alpha=0.25)
axes[1].plot(history.history["loss"], label="Training")
axes[1].plot(history.history["val_loss"], label="Validation")
axes[1].set_title("Loss per Epoch")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].legend()
axes[1].grid(alpha=0.25)
fig.suptitle("CNN on CIFAR-10 — Training History")
fig.tight_layout()
fig.savefig(OUTPUT / "05_cnn_cifar10_training.png", dpi=160)
plt.show()

# 8. Plot a grid of predictions for ten test images.
indices = np.arange(10)
probabilities = model.predict(X_test[indices], verbose=0)
predictions = np.argmax(probabilities, axis=1)

fig, axes = plt.subplots(2, 5, figsize=(13, 6))
for ax, idx, predicted in zip(axes.flat, indices, predictions):
    actual = int(y_test[idx])
    ax.imshow(X_test[idx])
    ax.set_title(f"Actual: {CLASS_NAMES[actual]}\nPred: {CLASS_NAMES[predicted]}")
    ax.axis("off")
fig.suptitle("CIFAR-10 — Sample Predictions")
fig.tight_layout()
fig.savefig(OUTPUT / "05_cnn_cifar10_predictions.png", dpi=160)
plt.show()

print("Saved visuals: outputs/05_cnn_cifar10_training.png and "
      "outputs/05_cnn_cifar10_predictions.png")
