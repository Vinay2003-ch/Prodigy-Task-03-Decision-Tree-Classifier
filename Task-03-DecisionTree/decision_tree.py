# Task-03: Decision Tree Classifier
# Predict whether a customer will purchase or not

import os
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Load Dataset (try a few likely locations)
possible_paths = ["bank.csv", os.path.join("bank.csv", "bank.csv")]
csv_path = None
for p in possible_paths:
    if os.path.isfile(p):
        csv_path = p
        break
if csv_path is None:
    matches = [m for m in glob.glob("**/*.csv", recursive=True) if os.path.isfile(m)]
    csv_path = matches[0] if matches else None
if csv_path is None:
    raise FileNotFoundError("Could not find bank CSV. Looked for: {}".format(possible_paths))

def _read_csv_flexible(path):
    # Try pandas delimiter inference first, fall back to common separators
    try:
        return pd.read_csv(path, sep=None, engine='python')
    except Exception:
        for sep in [';', ',', '\t']:
            try:
                return pd.read_csv(path, sep=sep)
            except Exception:
                continue
    # Last resort: plain read (will raise the original error)
    return pd.read_csv(path)

data = _read_csv_flexible(csv_path)

print("Dataset Loaded Successfully! (from {})".format(csv_path))
print("Shape of dataset:", data.shape)

# 2. Encode Categorical Columns
target_col = 'y'
# Encode categorical feature columns (leave target for separate handling)
feature_object_cols = [c for c in data.select_dtypes(include='object').columns if c != target_col]
for col in feature_object_cols:
    data[col] = LabelEncoder().fit_transform(data[col])

# Encode target if necessary
if target_col not in data.columns:
    raise ValueError("Expected target column 'y' not found in dataset")
if data[target_col].dtype == 'object':
    data[target_col] = LabelEncoder().fit_transform(data[target_col])

# 3. Define Features & Target
X = data.drop('y', axis=1)
y = data['y']

# 4. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. Train Decision Tree Model
model = DecisionTreeClassifier(
    criterion='gini',
    max_depth=5,
    random_state=42
)

model.fit(X_train, y_train)

# 6. Make Predictions
y_pred = model.predict(X_test)

# 7. Evaluate Model
print("\nModel Accuracy:", accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 8. Visualize Decision Tree
plt.figure(figsize=(20,10))
plot_tree(
    model,
    feature_names=X.columns,
    class_names=[str(c) for c in model.classes_],
    filled=True
)

plt.title("Decision Tree Visualization")
plt.show()