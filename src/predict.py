import os
import sys
import joblib

# Import local preprocessing module
from preprocess import clean_text

def get_predictor():
    """Loads and returns the trained sentiment model pipeline."""
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    model_path = os.path.join(base_dir, "models", "sentiment_model.joblib")
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. "
            "Please run 'python src/train.py' first to train the model."
        )
    
    print(f"Loading model from {model_path}...")
    model = joblib.load(model_path)
    return model

def predict_sentiment(text, model=None):
    """
    Predicts the sentiment of a given input text.
    Returns:
        dict: containing the predicted label and confidence scores for each class.
    """
    if model is None:
        model = get_predictor()
        
    cleaned = clean_text(text)
    if not cleaned:
        return {
            "prediction": "Neutral",
            "probabilities": {
                "Negative": 0.33,
                "Neutral": 0.34,
                "Positive": 0.33
            },
            "warning": "Input text was empty or contained no words."
        }
        
    # Get predictions
    probabilities = model.predict_proba([cleaned])[0]
    classes = model.classes_
    
    pred_idx = probabilities.argmax()
    prediction = classes[pred_idx]
    
    # Map class probabilities
    prob_dict = {str(cls): float(prob) for cls, prob in zip(classes, probabilities)}
    
    return {
        "text": text,
        "cleaned_text": cleaned,
        "prediction": prediction,
        "probabilities": prob_dict
    }

def main():
    try:
        model = get_predictor()
    except FileNotFoundError as e:
        print(e)
        sys.exit(1)
        
    print("\nModel loaded successfully! Enter text to analyze sentiment (or 'q' to quit):\n")
    while True:
        try:
            user_input = input("Text: ")
            if user_input.strip().lower() == 'q':
                break
            if not user_input.strip():
                continue
                
            res = predict_sentiment(user_input, model)
            print("-" * 50)
            print(f"Predicted Sentiment: {res['prediction']}")
            print("Confidence Scores:")
            for cls, prob in res['probabilities'].items():
                print(f"  - {cls}: {prob:.2%}")
            print("-" * 50 + "\n")
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            break

if __name__ == "__main__":
    main()
