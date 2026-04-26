from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from contextlib import asynccontextmanager
from app.model import load_model, predict
import time

# ── Startup & Shutdown ──────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Runs at startup - load model once
    load_model()
    yield
    # Runs at shutdown - cleanup if needed
    print("Shutting down API.")

# ── App Definition ───────────────────────────────────
app = FastAPI(
    title="Government Company Classifier API",
    description="Classifies whether a company is government-owned or private using a fine-tuned DistilBERT model.",
    version="1.0.0",
    lifespan=lifespan
)

# ── Request & Response Models ────────────────────────
class PredictRequest(BaseModel):
    company_description: str

    class Config:
        json_schema_extra = {
            "example": {
                "company_description": "ONGC is a public sector oil company owned by Government of India"
            }
        }

class PredictResponse(BaseModel):
    company_description: str
    label: str
    confidence: float
    all_scores: dict
    model_version: str

# ── Endpoints ────────────────────────────────────────
@app.get("/")
def root():
    """Root endpoint - API info."""
    return {
        "name": "Government Company Classifier API",
        "version": "1.0.0",
        "model": "Dhruvukawala/govt-company-classifier",
        "endpoints": {
            "health": "GET /health",
            "predict": "POST /predict",
            "docs": "GET /docs"
        }
    }

@app.get("/health")
def health():
    """Health check - used by Docker and cloud platforms."""
    return {"status": "healthy", "timestamp": time.time()}

@app.post("/predict", response_model=PredictResponse)
def predict_company(request: PredictRequest):
    """
    Classify a company as Government or Private.

    Send a company description and get back:
    - label: Government or Private
    - confidence: probability score 0-1
    - all_scores: scores for both classes
    """
    if not request.company_description.strip():
        raise HTTPException(
            status_code=400,
            detail="company_description cannot be empty"
        )

    if len(request.company_description) > 1000:
        raise HTTPException(
            status_code=400,
            detail="company_description must be under 1000 characters"
        )

    result = predict(request.company_description)

    return PredictResponse(
        company_description=request.company_description,
        label=result["label"],
        confidence=result["confidence"],
        all_scores=result["all_scores"],
        model_version="1.0.0"
    )