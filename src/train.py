import os
import json
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report, 
    confusion_matrix, 
    accuracy_score,
    roc_curve,
    auc
)
from sklearn.preprocessing import label_binarize

# Import local preprocessing module
from preprocess import clean_text

DATA_URL = "https://raw.githubusercontent.com/kirenz/datasets/master/sentiment.csv"

def download_dataset(dest_path):
    """Downloads the dataset if it doesn't already exist locally."""
    if os.path.exists(dest_path):
        print(f"Dataset already exists at {dest_path}")
        return
    
    print(f"Downloading dataset from {DATA_URL}...")
    response = requests.get(DATA_URL)
    response.raise_for_status()
    
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    with open(dest_path, "wb") as f:
        f.write(response.content)
    print("Download completed successfully.")

def train():
    # Setup paths
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    data_path = os.path.join(base_dir, "data", "sentiment.csv")
    models_dir = os.path.join(base_dir, "models")
    images_dir = os.path.join(base_dir, "static", "images")
    
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(images_dir, exist_ok=True)
    
    # 1. Download and load data
    download_dataset(data_path)
    print("Loading data...")
    df = pd.read_csv(data_path)
    
    # Filter rows with valid text and sentiment
    df = df.dropna(subset=["text", "sentiment"])
    df = df[df["sentiment"].isin(["Positive", "Negative", "Neutral"])]
    
    print(f"Total samples: {len(df)}")
    print(df["sentiment"].value_counts())
    
    # 2. Preprocessing
    print("Preprocessing text...")
    df["cleaned_text"] = df["text"].apply(clean_text)
    
    # Remove empty rows after preprocessing
    df = df[df["cleaned_text"] != ""]
    print(f"Samples remaining after preprocessing: {len(df)}")
    
    X = df["cleaned_text"]
    y = df["sentiment"]
    
    # 3. Train-test split (80/20, stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"Training set size: {len(X_train)}")
    print(f"Test set size: {len(X_test)}")
    
    # 4. Define Pipeline
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(token_pattern=r'\b\w+\b')),
        ("clf", LogisticRegression(max_iter=1000, random_state=42))
    ])
    
    # 5. Grid Search for Hyperparameter Tuning
    param_grid = {
        "tfidf__ngram_range": [(1, 1), (1, 2)],
        "tfidf__max_df": [0.9, 0.95, 1.0],
        "tfidf__min_df": [2, 5],
        "clf__C": [0.1, 1.0, 10.0],
        "clf__class_weight": ["balanced", None]
    }
    
    print("Starting Grid Search...")
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring="f1_macro", n_jobs=-1, verbose=1
    )
    grid_search.fit(X_train, y_train)
    
    print(f"Best parameters found: {grid_search.best_params_}")
    best_model = grid_search.best_estimator_
    
    # 6. Evaluate on Test Set
    y_pred = best_model.predict(X_test)
    y_pred_proba = best_model.predict_proba(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nTest Accuracy: {accuracy:.4f}")
    
    report = classification_report(y_test, y_pred, output_dict=True)
    report_str = classification_report(y_test, y_pred)
    print("\nClassification Report:")
    print(report_str)
    
    # 7. Save Model
    model_save_path = os.path.join(models_dir, "sentiment_model.joblib")
    print(f"Saving model to {model_save_path}...")
    joblib.dump(best_model, model_save_path)
    
    # Save Metrics to JSON
    metrics = {
        "best_params": grid_search.best_params_,
        "accuracy": accuracy,
        "classification_report": report,
        "class_distribution": {
            "Negative": int(df["sentiment"].value_counts().get("Negative", 0)),
            "Neutral": int(df["sentiment"].value_counts().get("Neutral", 0)),
            "Positive": int(df["sentiment"].value_counts().get("Positive", 0))
        }
    }
    metrics_save_path = os.path.join(models_dir, "metrics.json")
    with open(metrics_save_path, "w") as f:
        json.dump(metrics, f, indent=4)
        
    # 8. Plots
    print("Generating and saving evaluation plots...")
    classes = ["Negative", "Neutral", "Positive"]
    
    # Plot 1: Sleek Confusion Matrix
    cm = confusion_matrix(y_test, y_pred, labels=classes)
    
    plt.figure(figsize=(7, 6))
    # Custom aesthetic colors: clean blue/indigo gradient
    im = plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Purples)
    plt.title('Confusion Matrix', fontsize=14, fontweight='bold', pad=15)
    plt.colorbar(im)
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, fontsize=11)
    plt.yticks(tick_marks, classes, fontsize=11)
    
    # Draw numbers
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                     horizontalalignment="center",
                     color="white" if cm[i, j] > thresh else "black",
                     fontsize=12, fontweight='bold')
                     
    plt.ylabel('True Sentiment', fontsize=12, labelpad=10)
    plt.xlabel('Predicted Sentiment', fontsize=12, labelpad=10)
    plt.tight_layout()
    plt.savefig(os.path.join(images_dir, "confusion_matrix.png"), dpi=150, transparent=True)
    plt.close()
    
    # Plot 2: Multiclass ROC Curve
    # Binarize labels
    y_test_bin = label_binarize(y_test, classes=classes)
    n_classes = len(classes)
    
    plt.figure(figsize=(7, 6))
    
    colors = ['#ff4d4d', '#ffbf00', '#2ecc71'] # Sleek negative (red), neutral (yellow), positive (green)
    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_pred_proba[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, color=colors[i], lw=2.5,
                 label=f'{classes[i]} (AUC = {roc_auc:.2f})')
                 
    plt.plot([0, 1], [0, 1], 'k--', lw=1.5, color='#a0a0a0')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12, labelpad=10)
    plt.ylabel('True Positive Rate', fontsize=12, labelpad=10)
    plt.title('Receiver Operating Characteristic (ROC)', fontsize=14, fontweight='bold', pad=15)
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(images_dir, "roc_curve.png"), dpi=150, transparent=True)
    plt.close()
    
    print("Training process finished.")

if __name__ == "__main__":
    train()
