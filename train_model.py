import pandas as pd
import hashlib
import re
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import os
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    roc_curve
)

# Load only required columns
fake = pd.read_csv(
    "dataset/Fake.csv",
    usecols=["title", "text"],
    dtype=object
)

real = pd.read_csv(
    "dataset/True.csv",
    usecols=["title", "text"],
    dtype=object
)

# Display dataset dimensions
print("Fake News Dataset:", fake.shape)
print("Real News Dataset:", real.shape)

# Assign labels
fake["label"] = 0
real["label"] = 1

# Combine datasets
df = pd.concat([fake, real], ignore_index=True)

# Free unnecessary memory
del fake, real

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Remove missing values
df = df.dropna()

# Remove empty articles
df = df[df["text"].str.strip() != ""]

# Generate hashes for duplicate detection
df["text_hash"] = df["text"].apply(
    lambda text: hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()
)

# Remove duplicate articles
df = df.drop_duplicates(subset=["text_hash"])

# Remove temporary hash column
df = df.drop(columns=["text_hash"])

# Shuffle the dataset
df = df.sample(
    frac=1, random_state=42
).reset_index(drop=True)

# Display cleaned dataset
print("\nCleaned Dataset Shape:", df.shape)

print("\nFirst 5 Records:")
print(df.head())

print("\nClass Distribution:")
print(df["label"].value_counts())

print("\nData cleaning completed successfully!")

# Text preprocessing function
def clean_text(text):
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"\breuters\b", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


# Combine headline and article text
df["content"] = df["title"] + " " + df["text"]

# Apply text preprocessing
df["content"] = df["content"].apply(clean_text)

# Remove empty processed articles
df = df[df["content"] != ""]

# Release unnecessary columns
df = df[["content", "label"]]

# Display preprocessed data
print("\nPreprocessed Dataset:")
print(df.head())

print("\nSample Cleaned Article:")
print(df["content"].iloc[0][:500])

print("\nFinal Dataset Shape:", df.shape)

print("\nText preprocessing completed successfully!")

# Separate features and labels
X = df["content"]
y = df["label"]

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))

# Initialize TF-IDF vectorizer
vectorizer = TfidfVectorizer(
    max_features=5000,
    stop_words="english",
    min_df=5,
    dtype=np.float32
)

# Convert text into numerical features
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Display feature dimensions
print("\nTraining Features:", X_train_tfidf.shape)
print("Testing Features:", X_test_tfidf.shape)

print("\nTF-IDF vectorization completed successfully!")

# Initialize Logistic Regression model
model = LogisticRegression(
    max_iter=1000,
    random_state=42,
    solver="lbfgs"
)

# Train the model
print("\nTraining Logistic Regression Model...")

model.fit(X_train_tfidf, y_train)

print("Model training completed successfully!")

# Make predictions on testing data
y_pred = model.predict(X_test_tfidf)

# Display sample predictions
print("\nFirst 10 Predictions:")
print(y_pred[:10])

print("\nFirst 10 Actual Labels:")
print(y_test.iloc[:10].values)

print("\nPrediction completed successfully!")

# Model evaluation
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

# Prediction probabilities
y_prob = model.predict_proba(X_test_tfidf)[:, 1]

# ROC-AUC score
roc_auc = roc_auc_score(y_test, y_prob)

# Display evaluation metrics
print("\n========== MODEL PERFORMANCE ==========")

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1-Score  : {f1:.4f}")
print(f"ROC-AUC   : {roc_auc:.4f}")

# Classification report
print("\nClassification Report:")

print(classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=["Fake News", "Real News"]
))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

print("\nConfusion Matrix:")
print(cm)

# Create results folder
os.makedirs("results", exist_ok=True)

# Confusion matrix visualization
plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Fake News", "Real News"],
    yticklabels=["Fake News", "Real News"]
)

plt.title("Fake News Detection - Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.tight_layout()

plt.savefig(
    "results/confusion_matrix.png",
    dpi=150
)

plt.close()

# ROC curve
fpr, tpr, thresholds = roc_curve(y_test, y_prob)

plt.figure(figsize=(7, 5))

plt.plot(
    fpr,
    tpr,
    color="blue",
    label=f"Logistic Regression (AUC = {roc_auc:.4f})"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="gray"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Fake News Detection")
plt.legend(loc="lower right")
plt.tight_layout()

plt.savefig("results/roc_curve.png", dpi=150)

plt.close()

print("\nEvaluation graphs saved successfully!")
print("Model evaluation completed successfully!")

# Create model folder
os.makedirs("model", exist_ok=True)

# Save trained Logistic Regression model
joblib.dump(
    model,
    "model/fake_news_model.pkl"
)

# Save trained TF-IDF vectorizer
joblib.dump(
    vectorizer,
    "model/tfidf_vectorizer.pkl"
)

print("\n========== MODEL SAVING ==========")

print("Trained model saved successfully!")
print("TF-IDF vectorizer saved successfully!")

print("\nModel Path: model/fake_news_model.pkl")
print("Vectorizer Path: model/tfidf_vectorizer.pkl")

print("\nTraining pipeline completed successfully!")