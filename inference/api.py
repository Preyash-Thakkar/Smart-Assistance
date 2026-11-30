"""FastAPI inference service for the hearing-aid Config Assist model.

Request::

    POST /predict
    {"text": "soft sounds are too quiet", "device_id": 6}

The classifier predicts an ``intent_code``; the service then finds the DSP
payload for that intent and device.  P0 adds deterministic device-aware
selection so a generic record cannot shadow a device-specific record.
"""

from __future__ import annotations

import json
import os

from fastapi import FastAPI
from pydantic import BaseModel, field_validator
from setfit import SetFitModel

try:  # imported as ``inference.api`` (uvicorn / tests)
    from inference.guards import clean_text, decide_route
except ImportError:  # run as ``python inference/api.py``
    from guards import clean_text, decide_route

MODEL_PATH = os.environ.get("CONFIG_ASSIST_MODEL", os.path.join("models", "intent_classifier"))
DB_PATH = os.environ.get("CONFIG_ASSIST_DB", os.path.join("data", "processed", "complains_cleaned.json"))
CONFIDENCE_THRESHOLD = float(os.environ.get("CONFIG_ASSIST_THRESHOLD", "0.65"))
# "not too loud, but muffled" is auto-applied without this guard.
NEGATION_GUARD = os.environ.get("CONFIG_ASSIST_NEGATION_GUARD", "1") != "0"
# Decline prompts with no hearing-aid vocabulary instead of guessing an intent.
DOMAIN_GUARD = os.environ.get("CONFIG_ASSIST_DOMAIN_GUARD", "1") != "0"

MESSAGES = {
    "ok": None,
    "needs_clarification": (
        "I'm not sure I understood that. Could you describe the sound problem "
        "in a few more words?"
    ),
    "out_of_scope": (
        "Sorry, I can only help with hearing-aid sound problems - for example "
        "loudness, background noise, muffled or distorted sound, speech "
        "clarity, your own voice, or whistling. Could you describe what you "
        "are hearing?"
    ),
}

app = FastAPI(title="WeHear Config Assist AI")

print(f"Loading model from {MODEL_PATH} ...")
model = SetFitModel.from_pretrained(MODEL_PATH)

print(f"Loading DSP database from {DB_PATH} ...")
with open(DB_PATH, "r", encoding="utf-8") as handle:
    database = json.load(handle)


class ComplaintRequest(BaseModel):
    text: str
    device_id: int

    @field_validator("text")
    @classmethod
    def _require_text(cls, value: str) -> str:
        return clean_text(value)


def select_solution(intent: str, device_id: int) -> tuple[list | None, str, int]:
    """Pick the most specific DSP record for an intent/device pair."""

    candidates = [doc for doc in database if doc.get("intent_code") == intent]
    exact = [doc for doc in candidates if device_id in (doc.get("devices") or [])]
    generic = [doc for doc in candidates if not doc.get("devices")]

    if exact:
        record = exact[0]
        return record.get("complaint_solution", []), "exact_device_match", len(candidates)
    if generic:
        record = generic[0]
        return record.get("complaint_solution", []), "generic_record", len(candidates)
    return None, "no_match", len(candidates)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "model": MODEL_PATH,
        "database": DB_PATH,
        "records": len(database),
        "labels": len(getattr(model, "labels", [])),
    }


@app.post("/predict")
def predict_intent(request: ComplaintRequest) -> dict:
    prediction = str(model.predict([request.text])[0])
    probabilities = model.predict_proba([request.text])[0]
    confidence = float(max(probabilities))

    status, reason = decide_route(
        request.text,
        confidence,
        threshold=CONFIDENCE_THRESHOLD,
        domain_guard=DOMAIN_GUARD,
        negation_guard=NEGATION_GUARD,
    )

    if status == "ok":
        solution, selection, candidate_count = select_solution(prediction, request.device_id)
        dsp_actions = solution if solution is not None else "No hardware mapping found for this device."
    else:
        # Never return an applicable payload when we are not answering.
        solution, selection, candidate_count = None, "not_applied", 0
        dsp_actions = None

    return {
        "user_input": request.text,
        "device_id": request.device_id,
        "status": status,
        "message": MESSAGES[status],
        # Do not expose a guessed intent for a refused prompt; the app should
        # only ever show a clarification or the refusal message.
        "predicted_intent": prediction if status != "out_of_scope" else None,
        "confidence_percent": round(confidence * 100, 2),
        "needs_clarification": status == "needs_clarification",
        "clarification_reason": reason,
        "selection_reason": selection,
        "candidate_records": candidate_count,
        "dsp_actions": dsp_actions,
    }


if __name__ == "__main__":
    import uvicorn

    print("\n--- Config Assist API ---")
    print("Open http://localhost:8000/docs to test.")
    uvicorn.run(app, host="0.0.0.0", port=8000)
