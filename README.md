# Government Company Classifier API

A production-ready REST API serving a fine-tuned DistilBERT model 
that classifies companies as government-owned or private.

## Architecture

POST /predict → FastAPI → DistilBERT (HuggingFace) → JSON Response


## Stack
- FastAPI + Uvicorn
- HuggingFace Transformers (DistilBERT)
- Docker
- Python 3.11

## Model
Fine-tuned model on HuggingFace:
[Dhruvukawala/govt-company-classifier](https://huggingface.co/Dhruvukawala/govt-company-classifier)

## Run Locally
pip install -r requirements.txt
uvicorn app.main:app --reload

## Run with Docker
docker build -t govt-classifier-api .
docker run -p 8000:8000 govt-classifier-api

## API Endpoints
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | / | API info |
| GET | /health | Health check |
| POST | /predict | Classify company |

## Example Request
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"company_description": "ONGC is a public sector oil company owned by Government of India"}'

## Example Response
{
  "company_description": "ONGC is a public sector oil company",
  "label": "Government",
  "confidence": 0.9987,
  "all_scores": {"Government": 0.9987, "Private": 0.0013},
  "model_version": "1.0.0"
}

## Author
Dhruv Ukawala | Applied AI Engineer
[GitHub](https://github.com/DhruvUkawala-design) | 
[HuggingFace](https://huggingface.co/Dhruvukawala)