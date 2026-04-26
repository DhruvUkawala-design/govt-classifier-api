from transformers import pipeline, DistilBertForSequenceClassification, DistilBertTokenizerFast
import time

classifier = None

def load_model():
    """Load model from HuggingFace Hub at startup."""
    global classifier
    print("Loading model from HuggingFace Hub...")
    start = time.time()

    # Load tokenizer and model explicitly
    # This avoids token_type_ids being passed automatically
    tokenizer = DistilBertTokenizerFast.from_pretrained(
        "Dhruvukawala/govt-company-classifier"
    )
    model = DistilBertForSequenceClassification.from_pretrained(
        "Dhruvukawala/govt-company-classifier"
    )

    classifier = pipeline(
        "text-classification",
        model=model,
        tokenizer=tokenizer,
        top_k=None
    )

    elapsed = time.time() - start
    print(f"Model loaded in {elapsed:.2f} seconds.")


def predict(company_description: str) -> dict:
    """Run prediction on company description."""
    if classifier is None:
        raise RuntimeError("Model not loaded. Call load_model() first.")

    raw_output = classifier(company_description)
    print(f"Raw model output: {raw_output}")

    # Unwrap nested list if needed
    if isinstance(raw_output[0], list):
        results = raw_output[0]
    else:
        results = raw_output

    top = max(results, key=lambda x: x["score"])

    return {
        "label": top["label"],
        "confidence": round(top["score"], 4),
        "all_scores": {r["label"]: round(r["score"], 4) for r in results}
    }