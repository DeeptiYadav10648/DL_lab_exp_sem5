"""
EXPERIMENT 3: Deep Neural Network (DNN) using MNIST
Aim: Recognize handwritten digits using multiple fully connected layers.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

OUTPUT = Path("outputs")
OUTPUT.mkdir(exist_ok=True)
tf.keras.utils.set_random_seed(42)

# 1. Load the MNIST dataset (28x28 grayscale images).
(X_train, y_train), (X_test, y_test) = tf.keras.datasets.mnist.load_data()

# 2. Normalize pixel values from [0, 255] to [0, 1].
X_train = X_train.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0

# 3. Define the DNN. Flatten converts each image to 784 features.
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(28, 28)),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(256, activation="relu"),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dense(10, activation="softmax")
])

# 4. Configure training.
model.compile(optimizer="adam",
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])
model.summary()

# 5. Train the model.
history = model.fit(
    X_train, y_train, epochs=5, batch_size=128,
    validation_split=0.1, verbose=1
)

# 6. Evaluate on unseen test images.
test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
print("\nEXPERIMENT 3 — DNN WITH MNIST")
print("-" * 48)
print(f"Test loss: {test_loss:.4f}")
print(f"Test accuracy: {test_accuracy * 100:.2f}%")

# 7. Visualize training/validation accuracy and loss.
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
fig.suptitle("DNN on MNIST — Training History")
fig.tight_layout()
fig.savefig(OUTPUT / "03_dnn_mnist_training.png", dpi=160)
plt.show()

# 8. Predict and display a test image.
index = 0
probabilities = model.predict(X_test[index:index + 1], verbose=0)[0]
predicted_digit = int(np.argmax(probabilities))
plt.figure(figsize=(4, 4))
plt.imshow(X_test[index], cmap="gray")
plt.title(f"Actual: {y_test[index]} | Predicted: {predicted_digit}")
plt.axis("off")
plt.tight_layout()
plt.savefig(OUTPUT / "03_dnn_mnist_prediction.png", dpi=160)
plt.show()

print("Saved visuals: outputs/03_dnn_mnist_training.png and "
      "outputs/03_dnn_mnist_prediction.png")
