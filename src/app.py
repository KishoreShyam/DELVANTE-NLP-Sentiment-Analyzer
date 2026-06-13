import os
import json
from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

import sys
# Add current directory to path so imports work correctly when run via uvicorn
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import local predictor
from predict import predict_sentiment, get_predictor

app = FastAPI(
    title="NLP Sentiment Analyzer API",
    description="API for predicting sentiment (Positive, Negative, Neutral) of text reviews/tweets.",
    version="1.0.0"
)

# Setup paths
base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
static_dir = os.path.join(base_dir, "static")
templates_dir = os.path.join(base_dir, "templates")
metrics_path = os.path.join(base_dir, "models", "metrics.json")

# Ensure static directories exist
os.makedirs(os.path.join(static_dir, "css"), exist_ok=True)
os.makedirs(os.path.join(static_dir, "js"), exist_ok=True)
os.makedirs(os.path.join(static_dir, "images"), exist_ok=True)

# Mount static files
app.mount("/static", StaticFiles(directory=static_dir), name="static")

# Templates setup
templates = Jinja2Templates(directory=templates_dir)

# Load the model at startup
model = None
try:
    model = get_predictor()
except Exception as e:
    print(f"Warning: Model not loaded yet. Run training script first. Details: {e}")

class SentimentRequest(BaseModel):
    text: str

class SentimentResponse(BaseModel):
    text: str
    cleaned_text: str
    prediction: str
    probabilities: dict

@app.get("/")
async def home(request: Request):
    """Renders the single page application interface."""
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/predict", response_model=SentimentResponse)
async def predict(request: SentimentRequest):
    """
    Predicts the sentiment of the input text.
    """
    global model
    if model is None:
        try:
            model = get_predictor()
        except Exception:
            raise HTTPException(
                status_code=503, 
                detail="Model is not trained or loaded yet. Please wait or train the model."
            )
            
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Input text cannot be empty.")
        
    try:
        result = predict_sentiment(request.text, model)
        return SentimentResponse(
            text=result["text"],
            cleaned_text=result["cleaned_text"],
            prediction=result["prediction"],
            probabilities=result["probabilities"]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/metrics")
async def get_metrics():
    """
    Retrieves the training metrics (accuracy, F1-score, etc.) if available.
    """
    if not os.path.exists(metrics_path):
        raise HTTPException(
            status_code=404, 
            detail="Model metrics are not available. Please train the model first."
        )
        
    try:
        with open(metrics_path, "r") as f:
            metrics = json.load(f)
        return metrics
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to read metrics: {str(e)}")
