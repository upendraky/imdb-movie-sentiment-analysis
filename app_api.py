import joblib
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from src.preprocess import clean_text

ml_artifacts = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load model and vectorizer into memory on startup
    try:
        ml_artifacts["vectorizer"] = joblib.load("models/tfidf_vectorizer.pkl")
        ml_artifacts["model"] = joblib.load("models/sentiment_lr_model.pkl")
    except Exception as e:
        raise RuntimeError(f"Failed to load model artifacts: {e}")
    yield
    # Clean up resources on shutdown
    ml_artifacts.clear()

app = FastAPI(
    title="IMDb Review Sentiment Analysis API",
    version="1.0.0",
    lifespan=lifespan
)

class SentimentRequest(BaseModel):
    review: str = Field(..., min_length=3, example="The film was breathtaking and brilliantly acted.")

class SentimentResponse(BaseModel):
    sentiment: str
    confidence: float
    probability_positive: float

@app.get("/health")
def health_check():
    return {"status": "healthy", "model_loaded": "model" in ml_artifacts}

@app.post("/predict", response_model=SentimentResponse)
def predict(request: SentimentRequest):
    if not request.review.strip():
        raise HTTPException(status_code=400, detail="Review text cannot be empty.")

    cleaned = clean_text(request.review)
    vec = ml_artifacts["vectorizer"].transform([cleaned])
    
    pred = int(ml_artifacts["model"].predict(vec)[0])
    probs = ml_artifacts["model"].predict_proba(vec)[0]
    
    label = "Positive" if pred == 1 else "Negative"
    confidence = float(probs[pred])
    prob_pos = float(probs[1])

    return SentimentResponse(
        sentiment=label,
        confidence=round(confidence, 4),
        probability_positive=round(prob_pos, 4)
    )