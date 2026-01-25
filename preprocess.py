import pandas as pd
import numpy as np
import glob
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

files = glob.glob("data/raw/*.csv")
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)

X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values

X = X.reshape(-1, 21, 3, 1)   # CNN format

le = LabelEncoder()
y = le.fit_transform(y)

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.4, random_state=42, stratify=y
)

np.savez("data/dataset.npz",
         X_train=X_train, X_val=X_val,
         y_train=y_train, y_val=y_val,
         classes=le.classes_)

print("Dataset prepared with 60/40 split")
