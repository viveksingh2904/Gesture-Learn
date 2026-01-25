import numpy as np
import tensorflow as tf
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt

data = np.load("data/dataset.npz", allow_pickle=True)
X_val, y_val = data["X_val"], data["y_val"]
classes = data["classes"]

model = tf.keras.models.load_model("models/gesture_model.h5")
y_pred = model.predict(X_val)
y_pred = y_pred.argmax(axis=1)

cm = confusion_matrix(y_val, y_pred)
sns.heatmap(cm, xticklabels=classes, yticklabels=classes, cmap="Blues")
plt.savefig("results/confusion_matrix.png")
plt.show()

report = classification_report(y_val, y_pred, target_names=classes)
with open("results/class_report.txt", "w") as f:
    f.write(report)

print(report)
