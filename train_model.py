
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from preprocessing import clean_text
from feature_extraction import URLFeatureExtractor


# Load dataset
data = pd.read_csv("dataset/emails.csv")

# Check dataset columns
data = data.dropna(subset=["email_text", "label"])

# Clean email text
data["email_text"] = data["email_text"].apply(clean_text)

# Separate input and output
X = data["email_text"]
y = data["label"].astype(int)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Create feature extraction pipeline
features = FeatureUnion([
    (
        "text_features",
        TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2)
        )
    ),
    (
        "url_features",
        URLFeatureExtractor()
    )
])

# Create machine learning pipeline
model = Pipeline([
    ("features", features),
    (
        "classifier",
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        )
    )
])

# Train model
print("Training the model...")

model.fit(X_train, y_train)

# Test model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nModel training completed!")
print("Accuracy:", round(accuracy * 100, 2), "%")

# Save model
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/phishing_model.pkl")

print("Model saved successfully!")
