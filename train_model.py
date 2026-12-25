
import pandas as pd
import joblib
import os

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Load Dataset
data = pd.read_csv("data/Crop_recommendation.csv")

print("Dataset Loaded Successfully!")
print("Dataset Shape:", data.shape)

# Input Features
X = data[
    ["N", "P", "K", "temperature",
     "humidity", "ph", "rainfall"]
]

# Target
y = data["label"]

# Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Train Model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Test Model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("Model Training Completed!")
print("Accuracy:", round(accuracy * 100, 2), "%")

# Save Model
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/crop_model.pkl")

print("Model Saved Successfully!")

