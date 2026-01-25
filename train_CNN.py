import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import os

data = np.load("data/dataset.npz", allow_pickle=True)
X_train, X_val = data["X_train"], data["X_val"]
y_train, y_val = data["y_train"], data["y_val"]
num_classes = len(data["classes"])

model = tf.keras.Sequential([
    tf.keras.layers.Conv2D(32, (3,3), activation="relu", input_shape=(21,3,1)),
    tf.keras.layers.MaxPooling2D((2,1)),
    tf.keras.layers.Conv2D(64, (3,1), activation="relu"),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(num_classes, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=60,
    batch_size=32
)

os.makedirs("models", exist_ok=True)
model.save("models/gesture_model.h5")

os.makedirs("results", exist_ok=True)
plt.plot(history.history["accuracy"], label="train")
plt.plot(history.history["val_accuracy"], label="val")
plt.legend()
plt.savefig("results/accuracy_plot.png")
plt.show()
