import os
import unittest
import numpy as np

# Adjust path to import from src
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from preprocess import clean_text
from predict import predict_sentiment, get_predictor

class TestSentimentModel(unittest.TestCase):
    
    def test_clean_text_basic(self):
        """Test basic text cleaning features."""
        # Lowercasing and special characters
        self.assertEqual(clean_text("Hello WORLD!!!"), "hello world")
        
        # HTML removal
        self.assertEqual(clean_text("Review <br /> text &amp; symbols"), "review text symbols")
        
        # URL removal
        self.assertEqual(clean_text("Check out https://google.com for more info"), "check out for more info")
        
        # Mentions removal
        self.assertEqual(clean_text("Hey @JohnDoe what is up?"), "hey what is up")
        
        # Hashtag symbol removal but keep word
        self.assertEqual(clean_text("I am so #excited today!"), "i am so excited today")
        
        # Numbers removal
        self.assertEqual(clean_text("Class of 2026 was great"), "class of was great")

    def test_clean_text_edge_cases(self):
        """Test edge cases for text cleaner."""
        self.assertEqual(clean_text("   "), "")
        self.assertEqual(clean_text(None), "")
        self.assertEqual(clean_text(12345), "")

    def test_model_predictions(self):
        """Test model predictions if the model file exists."""
        base_dir = os.path.dirname(__file__)
        model_path = os.path.join(base_dir, "models", "sentiment_model.joblib")
        
        if not os.path.exists(model_path):
            self.skipTest("Trained model file not found. Skipping prediction tests.")
            
        model = get_predictor()
        
        # Run test predictions
        sample_positive = "The debate was spectacular! I loved the clear ideas and presentation."
        res_pos = predict_sentiment(sample_positive, model)
        
        self.assertIn("prediction", res_pos)
        self.assertIn("probabilities", res_pos)
        self.assertEqual(res_pos["prediction"], "Positive")
        
        # Check probabilities sum to approx 1.0
        probs = res_pos["probabilities"]
        self.assertIn("Positive", probs)
        self.assertIn("Neutral", probs)
        self.assertIn("Negative", probs)
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=4)
        
        sample_negative = "That performance was complete trash. Disastrous and very disappointing."
        res_neg = predict_sentiment(sample_negative, model)
        self.assertEqual(res_neg["prediction"], "Negative")
        
        # Empty input edge case
        res_empty = predict_sentiment("   ", model)
        self.assertEqual(res_empty["prediction"], "Neutral")

if __name__ == "__main__":
    unittest.main()
