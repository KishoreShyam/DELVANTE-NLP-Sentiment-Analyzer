# DELVANTE - NLP Sentiment Analyzer

A modern, high-performance NLP sentiment classifier that reads text reviews or social media comments and classifies them as **Positive**, **Negative**, or **Neutral**.

This project contains a complete machine learning pipeline: text cleaning and normalization, hyperparameter-tuned TF-IDF Vectorization, a Logistic Regression classifier, an automated validation test suite, a REST API built with FastAPI, and a premium glassmorphic single-page web dashboard.

---

## Project Structure

```text
nlp_sentiment_analyzer/
├── data/
│   └── sentiment.csv             # Labeled Twitter sentiment dataset (GOP Debate)
├── models/
│   ├── sentiment_model.joblib    # Trained and tuned sklearn Pipeline (model + vectorizer)
│   └── metrics.json              # Classification report and training metrics
├── src/
│   ├── __init__.py
│   ├── preprocess.py             # Text cleaning utilities
│   ├── train.py                  # Downloads dataset, performs Grid Search, generates plots & saves model
│   ├── predict.py                # Inference script and interactive CLI tool
│   └── app.py                    # FastAPI web server and API endpoints
├── static/
│   ├── css/
│   │   └── style.css             # Glassmorphic dashboard styles
│   ├── js/
│   │   └── script.js             # API integration and UI interactions
│   └── images/
│       ├── confusion_matrix.png  # Saved evaluation Confusion Matrix plot
│       └── roc_curve.png         # Saved evaluation ROC curves plot
├── templates/
│   └── index.html                # Web dashboard single-page HTML template
├── .gitignore
├── requirements.txt              # Project dependencies
├── test_model.py                 # Automated unit tests
└── README.md                     # Documentation
```

---

## Model & Performance

The classifier is trained on the **GOP Debate Twitter Sentiment** dataset (13,871 labeled samples). 
We use a **GridSearchCV** pipeline to optimize both representation and classification parameters.

### Tuning Parameters
- **TfidfVectorizer**: N-gram ranges up to bigrams, word tokenization, min/max document frequency thresholds.
- **LogisticRegression**: Regularization strength (`C` values), balanced class weighting to handle label skew.

### Results
- **Test Accuracy**: **65.2%**
- **Weighted Average F1-score**: **0.66**
- **Macro Average F1-score**: **0.59**

#### Classification Report:
| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Negative** | 0.80 | 0.73 | 0.76 | 1,699 |
| **Neutral** | 0.44 | 0.50 | 0.47 | 629 |
| **Positive** | 0.49 | 0.58 | 0.53 | 447 |

*Note: For a noisy, highly imbalanced 3-class Twitter dataset, a 65%+ test accuracy represents a strong, robust baseline.*

---

## Setup & Running Guide

### 1. Installation
Install the required packages:
```bash
pip install -r requirements.txt
```

### 2. Run Automated Verification Tests
Validate text cleaning and model inference correctness:
```bash
python test_model.py
```

### 3. Run the Interactive CLI
Test the sentiment analyzer directly from your terminal:
```bash
python src/predict.py
```

### 4. Start the Web Dashboard
Launch the FastAPI development server:
```bash
uvicorn src.app:app --reload
```
Once running, open your web browser and navigate to:
**[http://127.0.0.1:8000](http://127.0.0.1:8000)**

---

## Features of the Web App
1. **Interactive Review Form**: Real-time character counter, easy click examples.
2. **Dynamic Confidence Gauges**: Interactive, smooth bar animations representing probability distributions.
3. **NLP Text Preview**: Displays the exact text post-preprocessing (lowercasing, punctuation, mentions, and HTML stripping).
4. **Interactive Dashboard Tabs**:
   - **Classification Report**: View exact precision, recall, and F1 values.
   - **Confusion Matrix**: Visualizes correct vs confused predictions.
   - **ROC Curves**: Visualizes TPR vs FPR showing classification trade-offs.
